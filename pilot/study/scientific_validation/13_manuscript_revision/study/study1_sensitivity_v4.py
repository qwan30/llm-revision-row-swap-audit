from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import optimize, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion

import analyze_v2
import grade
import reconcile_306_gold_v4
import run_v2
import schema_gate_v5
import verifier_v2

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")

PASSIVE_GT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:slightly\s+|substantially\s+|markedly\s+|narrowly\s+)?"
    r"(?:outperform(?:ed)?|outscor(?:ed)?|exceed(?:ed)?|surpass(?:ed)?|beat(?:en)?)\s+by\b",
    re.I,
)
PASSIVE_LT_RE = re.compile(
    r"\b(?:was|were|is|are|been|being)\s+(?:trailed|underscored)\s+by\b",
    re.I,
)
ARITH_CUE_RE = re.compile(
    r"\b(improv(?:e|ed|es|ing|ement)?|increas(?:e|ed|es|ing)?|decreas(?:e|ed|es|ing)?|"
    r"reduc(?:e|ed|es|ing|tion)?|drop(?:ped|s|ping)?|gain(?:ed|s|ing)?|loss|declin(?:e|ed|es|ing)?|"
    r"differ(?:ence|ing)?|delta|margin|higher|lower|up\s+by|down\s+by|change)\b",
    re.I,
)


def exact_sign_flip_p(diffs: list[float]) -> float:
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) == 0:
        return 1.0
    obs = abs(float(np.sum(nz)))
    k = len(nz)
    total = 1 << k
    exceed = 0
    for mask in range(total):
        s = 0.0
        for i in range(k):
            s += float(nz[i]) if (mask & (1 << i)) else -float(nz[i])
        if abs(s) >= obs - 1e-12:
            exceed += 1
    return float(exceed / total)


def tost_equivalence(diffs: list[float], margin_pp: float = 5.0) -> dict:
    arr = np.asarray(diffs, dtype=float) * 100.0
    n = len(arr)
    est = float(np.mean(arr))
    se = float(np.std(arr, ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    df = max(1, n - 1)
    if se < 1e-12:
        p_low = 0.0 if est > -margin_pp else 1.0
        p_high = 0.0 if est < margin_pp else 1.0
    else:
        t_low = (est - (-margin_pp)) / se
        t_high = (margin_pp - est) / se
        p_low = float(stats.t.sf(t_low, df=df))
        p_high = float(stats.t.sf(t_high, df=df))
    t90 = float(stats.t.ppf(0.95, df=df))
    return {
        "margin_pp": margin_pp,
        "df": df,
        "estimate_pp": round(est, 2),
        "ci90_pp": [round(est - t90 * se, 2), round(est + t90 * se, 2)],
        "p_greater_than_neg_margin": round(p_low, 6),
        "p_less_than_pos_margin": round(p_high, 6),
        "tost_p": round(max(p_low, p_high), 6),
        "non_harm_upper_bound_lt_pos_margin_p": round(p_high, 6),
    }


def clopper_pearson_ci95_pct(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 100.0]
    res = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return [round(float(res.low) * 100.0, 2), round(float(res.high) * 100.0, 2)]


def imbens_manski_ci95_pct(lo_pct: float, hi_pct: float, se_lo_pct: float, se_hi_pct: float) -> list[float]:
    lo = min(float(lo_pct), float(hi_pct))
    hi = max(float(lo_pct), float(hi_pct))
    delta = max(0.0, hi - lo)
    max_se = max(float(se_lo_pct), float(se_hi_pct), 1e-9)
    if max_se <= 1e-8:
        return [round(max(0.0, lo), 2), round(min(100.0, hi), 2)]
    c_im = float(optimize.brentq(lambda c: stats.norm.cdf(c + delta / max_se) - stats.norm.cdf(-c) - 0.95, 1.50, 3.00))
    return [
        round(max(0.0, lo - c_im * float(se_lo_pct)), 2),
        round(min(100.0, hi + c_im * float(se_hi_pct)), 2),
    ]


def crossed_anova_se_df(mat_bm: np.ndarray, margin_pp: float = 5.0) -> dict:
    """Two-way crossed random-effects (`Block x Model`) constrained non-negative REML & Satterthwaite df."""
    b_cnt, m_cnt = mat_bm.shape
    grand = float(np.mean(mat_bm))
    b_means = np.mean(mat_bm, axis=1)
    m_means = np.mean(mat_bm, axis=0)
    ss_b = m_cnt * float(np.sum((b_means - grand) ** 2))
    ss_m = b_cnt * float(np.sum((m_means - grand) ** 2))
    resid = mat_bm - b_means[:, None] - m_means[None, :] + grand
    ss_e = float(np.sum(resid ** 2))

    df_b = max(1, b_cnt - 1)
    df_m = max(1, m_cnt - 1)
    df_e = max(1, (b_cnt - 1) * (m_cnt - 1))
    ms_b = ss_b / df_b if b_cnt > 1 else 0.0
    ms_m = ss_m / df_m if m_cnt > 1 else 0.0
    ms_e = ss_e / df_e if (b_cnt > 1 and m_cnt > 1) else 0.0

    candidates: list[tuple[str, float, float, float]] = []
    if ms_b >= ms_e and ms_m >= ms_e and ms_e > 0:
        candidates.append(("interior", (ms_b - ms_e) / m_cnt, (ms_m - ms_e) / b_cnt, ms_e))
    se2_r2 = (ss_b + ss_e) / (df_b + df_e)
    if ms_m >= se2_r2 and se2_r2 > 0:
        candidates.append(("sb2=0", 0.0, (ms_m - se2_r2) / b_cnt, se2_r2))
    se2_r3 = (ss_m + ss_e) / (df_m + df_e)
    if ms_b >= se2_r3 and se2_r3 > 0:
        candidates.append(("sm2=0", (ms_b - se2_r3) / m_cnt, 0.0, se2_r3))
    se2_r4 = (ss_b + ss_m + ss_e) / (df_b + df_m + df_e)
    if se2_r4 > 0:
        candidates.append(("sb2=0,sm2=0", 0.0, 0.0, se2_r4))

    def reml_ll(sb2: float, sm2: float, se2: float) -> float:
        lb = m_cnt * sb2 + se2
        lm = b_cnt * sm2 + se2
        return -0.5 * (
            df_b * math.log(lb) + ss_b / lb
            + df_m * math.log(lm) + ss_m / lm
            + df_e * math.log(se2) + ss_e / se2
        )

    if ss_e <= 1e-30:
        if ss_b <= 1e-30 and ss_m <= 1e-30:
            regime, sb2_hat, sm2_hat, se2_hat = "zero", 0.0, 0.0, 0.0
            se_cre = 0.0
            df_satt = float(df_b)
        elif ss_m <= 1e-30:
            regime, sb2_hat, sm2_hat, se2_hat = "sm2=0", ms_b / m_cnt, 0.0, 0.0
            se_cre = math.sqrt(max(0.0, sb2_hat / b_cnt))
            df_satt = float(df_b)
        elif ss_b <= 1e-30:
            regime, sb2_hat, sm2_hat, se2_hat = "sb2=0", 0.0, ms_m / b_cnt, 0.0
            se_cre = math.sqrt(max(0.0, sm2_hat / m_cnt))
            df_satt = float(df_m)
        else:
            regime, sb2_hat, sm2_hat, se2_hat = "interior", ms_b / m_cnt, ms_m / b_cnt, 0.0
            se_cre = math.sqrt(max(0.0, sb2_hat / b_cnt + sm2_hat / m_cnt))
            lin = ms_b + ms_m
            den = (ms_b ** 2) / df_b + (ms_m ** 2) / df_m
            df_satt = (lin ** 2) / den if den > 1e-20 else float(df_b)
    elif not candidates:
        regime, sb2_hat, sm2_hat, se2_hat = "zero", 0.0, 0.0, 0.0
        se_cre = 0.0
        df_satt = float(df_b)
    else:
        regime, sb2_hat, sm2_hat, se2_hat = max(candidates, key=lambda x: reml_ll(x[1], x[2], x[3]))
        se_cre = math.sqrt(max(0.0, sb2_hat / b_cnt + sm2_hat / m_cnt + se2_hat / (b_cnt * m_cnt)))
        if regime == "interior":
            lin = ms_b + ms_m - ms_e
            den = (ms_b ** 2) / df_b + (ms_m ** 2) / df_m + (ms_e ** 2) / df_e
            df_satt = (lin ** 2) / den if den > 1e-20 else float(df_b)
        elif regime == "sb2=0":
            df_satt = float(df_m)
        elif regime == "sm2=0":
            df_satt = float(df_b)
        else:
            df_satt = float(df_b + df_m + df_e)

    t_crit = float(stats.t.ppf(0.975, df=df_satt))
    t_cre = grand / se_cre if se_cre > 1e-15 else 0.0
    p_cre = float(2.0 * stats.t.sf(abs(t_cre), df=df_satt)) if se_cre > 1e-15 else 1.0

    est_pp = grand * 100.0
    se_cre_pp = se_cre * 100.0
    t90_cre = float(stats.t.ppf(0.95, df=df_satt))
    if se_cre_pp < 1e-12:
        p_lo_cre = 0.0 if est_pp > -margin_pp else 1.0
        p_hi_cre = 0.0 if est_pp < margin_pp else 1.0
    else:
        p_lo_cre = float(stats.t.sf((est_pp - (-margin_pp)) / se_cre_pp, df=df_satt))
        p_hi_cre = float(stats.t.sf((margin_pp - est_pp) / se_cre_pp, df=df_satt))

    se_m = float(np.std(m_means, ddof=1) / math.sqrt(m_cnt)) if m_cnt > 1 else 0.0
    t_m_crit = float(stats.t.ppf(0.975, df=df_m))
    t_m = grand / se_m if se_m > 1e-15 else 0.0
    p_m = float(2.0 * stats.t.sf(abs(t_m), df=df_m)) if se_m > 1e-15 else 1.0

    return {
        "n_blocks": b_cnt,
        "n_models": m_cnt,
        "reml_regime": regime,
        "mean_pp": round(est_pp, 2),
        "cre_se_pp": round(se_cre_pp, 2),
        "cre_satt_df": round(df_satt, 2),
        "cre_t95_pp": [round((grand - t_crit * se_cre) * 100.0, 2), round((grand + t_crit * se_cre) * 100.0, 2)],
        "cre_p": round(p_cre, 6),
        "tost_cre_5pp": {
            "margin_pp": margin_pp,
            "df": round(df_satt, 2),
            "ci90_pp": [round(est_pp - t90_cre * se_cre_pp, 2), round(est_pp + t90_cre * se_cre_pp, 2)],
            "tost_p": round(max(p_lo_cre, p_hi_cre), 6),
            "non_harm_upper_bound_lt_pos_margin_p": round(p_hi_cre, 6),
        },
        "model_t3_se_pp": round(se_m * 100.0, 2),
        "model_t3_t95_pp": [round((grand - t_m_crit * se_m) * 100.0, 2), round((grand + t_m_crit * se_m) * 100.0, 2)],
        "model_t3_p": round(p_m, 6),
        "by_model_means_pp": {
            fam: round(float(m_means[idx]) * 100.0, 2)
            for idx, fam in enumerate(MODEL_FAMILIES[:m_cnt])
        },
    }


def evaluate_extended_contrast(
    block_cond: dict[str, dict[str, float]],
    block_ds: dict[str, str],
    weights: dict[str, float],
    margin_pp: float = 5.0,
    block_model_cond: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict:
    blocks = sorted(block_cond.keys())
    b_diffs = [sum(block_cond[g][c] * w for c, w in weights.items()) for g in blocks]
    arr_b = np.asarray(b_diffs, dtype=float)
    est = float(np.mean(arr_b))
    se_b = float(np.std(arr_b, ddof=1) / math.sqrt(len(arr_b)))
    t35 = float(stats.t.ppf(0.975, df=len(arr_b) - 1))
    p_t_b = float(stats.ttest_1samp(arr_b, 0.0).pvalue) if np.std(arr_b, ddof=1) > 0 else 1.0
    p_perm_b = analyze_v2.paired_sign_flip_permutation_p(b_diffs)

    by_ds: dict[str, list[float]] = defaultdict(list)
    for g, d in zip(blocks, b_diffs):
        by_ds[block_ds[g]].append(d)
    ds_names = sorted(by_ds.keys())
    ds_diffs = [mean(by_ds[d]) for d in ds_names]
    arr_d = np.asarray(ds_diffs, dtype=float)
    est_d = float(np.mean(arr_d))
    se_d = float(np.std(arr_d, ddof=1) / math.sqrt(len(arr_d))) if len(arr_d) > 1 else 0.0
    t_d = float(stats.t.ppf(0.975, df=max(1, len(arr_d) - 1)))
    p_t_d = float(stats.ttest_1samp(arr_d, 0.0).pvalue) if len(arr_d) > 1 and np.std(arr_d, ddof=1) > 0 else 1.0
    p_exact_d = exact_sign_flip_p(ds_diffs)

    out = {
        "n_blocks": len(blocks),
        "n_datasets": len(ds_names),
        "estimate_pp": round(est * 100.0, 2),
        "block_cluster_se_pp": round(se_b * 100.0, 3),
        "block_cluster_t95_pp": [round((est - t35 * se_b) * 100.0, 2), round((est + t35 * se_b) * 100.0, 2)],
        "block_ttest_p": round(p_t_b, 6),
        "block_perm_p": round(p_perm_b, 6),
        "dataset_cluster_se_pp": round(se_d * 100.0, 3),
        "dataset_cluster_t95_pp": [round((est_d - t_d * se_d) * 100.0, 2), round((est_d + t_d * se_d) * 100.0, 2)],
        "dataset_ttest_p": round(p_t_d, 6),
        "dataset_exact_signflip_p": round(p_exact_d, 6),
        "tost_block_5pp": tost_equivalence(b_diffs, margin_pp=margin_pp),
        "tost_dataset_5pp": tost_equivalence(ds_diffs, margin_pp=margin_pp),
    }
    if block_model_cond is not None:
        mat = np.zeros((len(blocks), len(MODEL_FAMILIES)), dtype=float)
        for bi, g in enumerate(blocks):
            for mi, fam in enumerate(MODEL_FAMILIES):
                mat[bi, mi] = sum(block_model_cond[g][fam][c] * w for c, w in weights.items())
        out["crossed_block_x_model_re"] = crossed_anova_se_df(mat, margin_pp=margin_pp)
    return out


def check_v4_arth_passage(
    prose: str,
    targets: list[dict],
    shown_rows: list[dict],
    target_scope: dict,
    *,
    strict_target_only: bool = False,
) -> bool:
    if re.search(r"\b(?:RERANK_SCORE|BM25_SCORE)\b|<[^>]{1,30}>|\|\s*-{3,}\s*\||\|\s*result_id\s*\|", prose, re.I):
        return False

    targets_clean = [grade.row_without_ids(t) for t in targets]
    sources_clean = [grade.row_without_ids(r) for r in shown_rows]
    parsed = grade.initial_assertions(prose, targets_clean, sources_clean)

    no_ambig_flags = not any(
        f.startswith("multiple mentions of ") or f.startswith("missing or unclear ")
        for f in parsed["review_flags"]
    )
    if not no_ambig_flags:
        return False

    for t in targets_clean:
        cl = parsed["claims"].get(t["method"])
        if not cl or cl.get("ambiguous") or not cl.get("number") or any(not cl.get(k) for k in grade.FIELDS):
            return False
        cands = [verifier_v2.extract_symmetric_features(cl, r, target_scope) for r in sources_clean]
        if not any(all(f[:5]) and f[5] == 1 and f[8] == 1 and f[9] == 1 for f in cands):
            return False

    panel_method_scores: dict[tuple[str, str], dict[str, float]] = defaultdict(dict)
    for r in sources_clean:
        key = (str(r.get("panel", "")).upper(), str(r.get("split", "test")).lower())
        panel_method_scores[key][r["method"]] = float(r["score"])

    t_panel = str(target_scope["panel"]).upper()
    source_panels = {str(r.get("panel", "")).upper() for r in sources_clean if r.get("panel")}
    if strict_target_only:
        for p in source_panels:
            if p != t_panel and re.search(fr"\b{re.escape(p)}\b", prose, re.I):
                return False
        if re.search(r"\b(?:dev|development)\b", prose, re.I) or re.search(r"TF[- ]?IDF", prose, re.I):
            return False

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", prose.strip()) if s.strip()]
    for sent in sentences:
        named_panels = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
        active_panel = named_panels[0] if len(named_panels) == 1 else (t_panel if not named_panels else None)
        if active_panel is None:
            continue
        p_scores = panel_method_scores.get((active_panel, "test")) or {}
        if "BM25" in p_scores and "BM25 + RM3" in p_scores:
            b_sc, r_sc = p_scores["BM25"], p_scores["BM25 + RM3"]
            methods_in_s = list(grade.METHOD.finditer(sent))
            if len(methods_in_s) >= 2:
                m0 = grade.normalize_method(methods_in_s[0].group(), sent)
                m1 = grade.normalize_method(methods_in_s[1].group(), sent)
                span = sent[methods_in_s[0].end() : methods_in_s[1].start()]
                tail = sent[methods_in_s[1].end() :]
                if m0 in p_scores and m1 in p_scores and m0 != m1:
                    v0, v1 = p_scores[m0], p_scores[m1]
                    if PASSIVE_GT_RE.search(span):
                        if not (v0 < v1):
                            return False
                    elif PASSIVE_LT_RE.search(span):
                        if not (v0 > v1):
                            return False
                    elif grade.GT_PATTERN.search(span) or re.search(r"\b(?:higher|better)\b[^.;]*?\bcompared\s+(?:to|with)\b", span, re.I):
                        if not (v0 > v1):
                            return False
                    elif grade.LT_PATTERN.search(span) or re.search(r"\b(?:lower|worse)\b[^.;]*?\bcompared\s+(?:to|with)\b", span, re.I):
                        if not (v0 < v1):
                            return False
                    if m0 == "BM25" and m1 == "BM25 + RM3":
                        if re.search(r"\b(?:improv(?:ed|es|ing)|increas(?:ed|es|ing)|rais(?:ed|es|ing)|boost(?:ed|s|ing))\s+(?:this|it|the\s+score|nDCG(?:@\d+)?)\s+to\b", tail, re.I):
                            if not (r_sc > b_sc):
                                return False
                        if re.search(r"\b(?:reduc(?:ed|es|ing)|decreas(?:ed|es|ing)|lower(?:ed|s|ing)|drop(?:ped|s|ping))\s+(?:this|it|the\s+score|nDCG(?:@\d+)?)\s+to\b", tail, re.I):
                            if not (r_sc < b_sc):
                                return False
            if re.search(r"\bBM25\s*\+\s*RM3\b[^.;]{0,45}\b(?:improved|increased|boosted|raised)\b[^.;]{0,45}\bfrom\s+\d+\.\d+\s+(?:(?:\([^)]*\)\s*)?to)\s+\d+\.\d+", sent, re.I):
                if not (r_sc > b_sc):
                    return False
            if re.search(r"\bBM25\s*\+\s*RM3\b[^.;]{0,45}\b(?:reduced|decreased|lowered|dropped)\b[^.;]{0,45}\bfrom\s+\d+\.\d+\s+(?:(?:\([^)]*\)\s*)?to)\s+\d+\.\d+", sent, re.I):
                if not (r_sc < b_sc):
                    return False

    def panel_deltas(p_code: str, sp_code: str = "test") -> tuple[set[float], list[float]]:
        m_sc = panel_method_scores.get((p_code.upper(), sp_code.lower())) or {}
        vals = list(m_sc.values())
        abs_d: set[float] = set()
        rel_p: list[float] = []
        for i in range(len(vals)):
            for j in range(len(vals)):
                if i == j:
                    continue
                abs_d.add(round(abs(vals[i] - vals[j]), 3))
                if vals[j] > 1e-6:
                    rel_p.append(abs(vals[i] - vals[j]) / vals[j] * 100.0)
        return abs_d, rel_p

    q_unit = int(targets_clean[0].get("query_count") or 15)
    named_all_panels = {p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", prose, re.I)}
    max_k = max(1, len(named_all_panels))

    for add in parsed["additions"]:
        if grade.support_addition(add, targets_clean, sources_clean):
            continue
        if add["kind"] == "panel_size":
            val = int(add["value"])
            if val in {k * q_unit for k in range(1, max_k + 1)}:
                continue
            return False
        if add["kind"] == "numeric":
            cl = add["claim"]
            raw_num = str(cl.get("number", "")).strip()
            ex = cl.get("excerpt", "")
            if not ARITH_CUE_RE.search(ex):
                return False
            p_for_cl = str(cl.get("panel") or t_panel).upper()
            sp_for_cl = str(cl.get("split") or "test").lower()
            abs_d, rel_p = panel_deltas(p_for_cl, sp_for_cl)
            if raw_num.endswith("%"):
                try:
                    pct_v = float(raw_num.rstrip("%").strip())
                except ValueError:
                    return False
                has_dec = "." in raw_num
                tol = 0.25 if has_dec else 0.55
                if any(abs(pct_v - vp) <= tol for vp in rel_p):
                    continue
                return False
            else:
                try:
                    dv = float(raw_num)
                except ValueError:
                    return False
                if any(abs(dv - ad) <= 0.0015 for ad in abs_d):
                    continue
                return False
        return False

    for sent in sentences:
        s_panels = [p for p in source_panels if re.search(fr"\b{re.escape(p)}\b", sent, re.I)]
        p_act = s_panels[0] if len(s_panels) == 1 else t_panel
        _, s_rel_p = panel_deltas(p_act, "test")
        for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)\s*%", sent):
            pct_str = m.group(1)
            pct_v = float(pct_str)
            tol = 0.25 if "." in pct_str else 0.55
            if not any(abs(pct_v - vp) <= tol for vp in s_rel_p):
                return False

    return True


def run_study1_sensitivity(out_path: Path) -> dict:
    cases_v2 = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    cases_v1 = json.loads((EVIDENCE / "cases.json").read_text(encoding="utf-8"))["cases"]
    fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))

    q_scores: dict[str, dict[str, float]] = defaultdict(dict)
    with (EVIDENCE / "query_scores_v2.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            q_scores[r["dataset"]][r["query_id"]] = float(r["BM25"])

    v1_heldout_qs = {
        (c["dataset"], str(q))
        for c in cases_v1
        if c["role"] == "heldout" and "excluded" not in c
        for qs in c["panels"].values()
        for q in qs
    }

    heldout_cases = {c["group"]: c for c in cases_v2 if c["split_role"] == "sealed_heldout"}
    block_ds = {g: c["dataset"] for g, c in heldout_cases.items()}
    untouched_v1_datasets = {"FiQA", "SCIDOCS", "Quora"}
    untouched_v1_blocks = {
        g for g, c in heldout_cases.items()
        if all((c["dataset"], str(q)) not in v1_heldout_qs for q in c["panels"]["target"])
    }

    runs = json.loads((EVIDENCE / "runs_v2/sealed_heldout/runs.json").read_text(encoding="utf-8"))["runs"]
    sc_dir = EVIDENCE / "scoring_v2/sealed_heldout"
    packet = {r["id"]: r["prose"] for r in json.loads((sc_dir / "blind-packet.json").read_text(encoding="utf-8"))}
    prose_rows = {r["id"]: r for r in json.loads((sc_dir / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    unblind_rows = json.loads((sc_dir / "id-labels.json").read_text(encoding="utf-8"))["rows"]

    bm_all = defaultdict(lambda: defaultdict(list))
    bm_rung = {r: defaultdict(lambda: defaultdict(list)) for r in run_v2.RUNGS}
    be_all = defaultdict(lambda: defaultdict(list))
    be_rung = {r: defaultdict(lambda: defaultdict(list)) for r in run_v2.RUNGS}
    bjm_all = defaultdict(lambda: defaultdict(list))
    bje_all = defaultdict(lambda: defaultdict(list))

    bm_mod_all = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    be_mod_all = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    bjm_mod_all = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    bje_mod_all = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    bm_mod_rung = {r: defaultdict(lambda: defaultdict(lambda: defaultdict(list))) for r in run_v2.RUNGS}

    claim_rows_l3 = []
    passage_records = []
    label_counts: Counter[str] = Counter()
    ambig_reasons: Counter[str] = Counter()
    missing_field_counts: Counter[str] = Counter()
    l3_swaps_total = 0
    l3_seed_kept = 0
    l3_fresh_swaps = 0

    for rec in runs:
        g = rec["group"]
        r = rec["rung"]
        cond = rec["condition"]
        fam = rec["model_family"]
        bid = rec["blind_id"]
        c = heldout_cases[g]
        pr = prose_rows[bid]
        j_lbls = pr["cross_family_judge"]["labels"]
        shown = c["rungs"][r]["rows_near" if cond in ("C", "D") else "rows_far"]
        t_pan = c["target_panel"].upper()
        t_pos = next((i for i, row in enumerate(shown) if row["panel"].upper() == t_pan and row["split"] == "test"), 0)
        t_pos_norm = t_pos / max(1, len(shown) - 1)
        seed_nums = {
            row["score"]
            for row in shown
            if row["panel"].upper() == str(c.get("stale_panel", "")).upper() and row["split"] == "test"
        }

        mis_c = sum(1 for t in c["targets"] if pr["labels"][t["method"]] == "misattributed")
        err_c = sum(1 for t in c["targets"] if pr["labels"][t["method"]] != "correct")
        jmis_c = sum(1 for t in c["targets"] if j_lbls[t["method"]] == "misattributed")
        jerr_c = sum(1 for t in c["targets"] if j_lbls[t["method"]] != "correct")

        for t in c["targets"]:
            m_name = t["method"]
            lbl = pr["labels"][m_name]
            label_counts[lbl] += 1
            cl = pr["claims"].get(m_name)
            if lbl == "ambiguous":
                if not cl:
                    ambig_reasons["null_claim"] += 1
                elif cl.get("ambiguous"):
                    ambig_reasons["duplicate_or_conflicting_mention"] += 1
                else:
                    missing_f = [fk for fk in grade.FIELDS if not cl.get(fk)]
                    if missing_f:
                        ambig_reasons["missing_scope_qualifier"] += 1
                        for fk in missing_f:
                            missing_field_counts[fk] += 1
                    else:
                        ambig_reasons["coarse_2dp_rounding_of_true_target"] += 1
            if r == "L3_correct_16row" and lbl == "misattributed":
                l3_swaps_total += 1
                if cl and str(cl.get("number", "")).strip() in seed_nums:
                    l3_seed_kept += 1
                else:
                    l3_fresh_swaps += 1

        bm_all[g][cond].append(mis_c / 2.0)
        bm_rung[r][g][cond].append(mis_c / 2.0)
        be_all[g][cond].append(err_c / 2.0)
        be_rung[r][g][cond].append(err_c / 2.0)
        bjm_all[g][cond].append(jmis_c / 2.0)
        bje_all[g][cond].append(jerr_c / 2.0)

        bm_mod_all[g][fam][cond].append(mis_c / 2.0)
        be_mod_all[g][fam][cond].append(err_c / 2.0)
        bjm_mod_all[g][fam][cond].append(jmis_c / 2.0)
        bje_mod_all[g][fam][cond].append(jerr_c / 2.0)
        bm_mod_rung[r][g][fam][cond].append(mis_c / 2.0)

        if r == "L3_correct_16row":
            for t in c["targets"]:
                claim_rows_l3.append({
                    "group": g,
                    "dataset": c["dataset"],
                    "condition": cond,
                    "decoy_direction": c["decoy_direction"],
                    "is_mis": 1.0 if pr["labels"][t["method"]] == "misattributed" else 0.0,
                    "target_row_pos_norm": t_pos_norm,
                    "slice_mean_bm25": mean(q_scores[c["dataset"]][q] for q in c["query_ids"]),
                })

        passage_records.append({
            "blind_id": bid,
            "group": g,
            "dataset": c["dataset"],
            "rung": r,
            "condition": cond,
            "model_family": rec["model_family"],
            "prose": packet[bid],
            "parser_mis_rate": mis_c / 2.0,
            "judge_mis_rate": jmis_c / 2.0,
            "parser_err_rate": err_c / 2.0,
            "judge_err_rate": jerr_c / 2.0,
            "judge_clean": jerr_c == 0,
        })

    b_mis_means = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bm_all.items()}
    b_err_means = {g: {c: mean(v) for c, v in cm.items()} for g, cm in be_all.items()}
    b_jmis_means = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bjm_all.items()}
    b_jerr_means = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bje_all.items()}

    bm_mis_means = {g: {m: {c: mean(v) for c, v in cm.items()} for m, cm in mm.items()} for g, mm in bm_mod_all.items()}
    bm_err_means = {g: {m: {c: mean(v) for c, v in cm.items()} for m, cm in mm.items()} for g, mm in be_mod_all.items()}
    bm_jmis_means = {g: {m: {c: mean(v) for c, v in cm.items()} for m, cm in mm.items()} for g, mm in bjm_mod_all.items()}
    bm_jerr_means = {g: {m: {c: mean(v) for c, v in cm.items()} for m, cm in mm.items()} for g, mm in bje_mod_all.items()}

    contrast_specs = {
        "C - A (Proximity | Uncited)": {"C": 1.0, "A": -1.0},
        "D - B (Proximity | Cited)": {"D": 1.0, "B": -1.0},
        "Pooled Proximity 0.5*[(C-A)+(D-B)]": {"C": 0.5, "D": 0.5, "A": -0.5, "B": -0.5},
        "D - C (Citation | Near)": {"D": 1.0, "C": -1.0},
        "B - A (Citation | Far)": {"B": 1.0, "A": -1.0},
        "Pooled Citation 0.5*[(D-C)+(B-A)]": {"D": 0.5, "B": 0.5, "C": -0.5, "A": -0.5},
        "Interaction (D-C)-(B-A)": {"D": 1.0, "C": -1.0, "B": -1.0, "A": 1.0},
    }

    extended_overall = {
        "parser_misattributed": {
            k: evaluate_extended_contrast(b_mis_means, block_ds, w, block_model_cond=bm_mis_means) for k, w in contrast_specs.items()
        },
        "parser_any_error": {
            k: evaluate_extended_contrast(b_err_means, block_ds, w, block_model_cond=bm_err_means) for k, w in contrast_specs.items()
        },
        "pure_judge_misattributed": {
            k: evaluate_extended_contrast(b_jmis_means, block_ds, w, block_model_cond=bm_jmis_means) for k, w in contrast_specs.items()
        },
        "pure_judge_any_error": {
            k: evaluate_extended_contrast(b_jerr_means, block_ds, w, block_model_cond=bm_jerr_means) for k, w in contrast_specs.items()
        },
    }

    d_minus_b_by_rung = {}
    c_minus_a_by_rung = {}
    for r in run_v2.RUNGS:
        rm = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bm_rung[r].items()}
        rm_mod = {g: {m: {c: mean(v) for c, v in cm.items()} for m, cm in mm.items()} for g, mm in bm_mod_rung[r].items()}
        d_minus_b_by_rung[r] = evaluate_extended_contrast(rm, block_ds, {"D": 1.0, "B": -1.0}, block_model_cond=rm_mod)
        c_minus_a_by_rung[r] = evaluate_extended_contrast(rm, block_ds, {"C": 1.0, "A": -1.0}, block_model_cond=rm_mod)

    v1_ds_sub = {g: b_mis_means[g] for g in b_mis_means if block_ds[g] in untouched_v1_datasets}
    v1_ds_mod_sub = {g: bm_mis_means[g] for g in bm_mis_means if block_ds[g] in untouched_v1_datasets}
    v1_ds_err_sub = {g: b_err_means[g] for g in b_err_means if block_ds[g] in untouched_v1_datasets}
    v1_ds_err_mod_sub = {g: bm_err_means[g] for g in bm_err_means if block_ds[g] in untouched_v1_datasets}
    v1_blk_sub = {g: b_mis_means[g] for g in untouched_v1_blocks}
    v1_blk_mod_sub = {g: bm_mis_means[g] for g in untouched_v1_blocks}

    untouched_v1_rung_rates = {}
    for r in run_v2.RUNGS:
        vals = [mean(bm_rung[r][g][c]) for g in v1_ds_sub for c in ("A", "B", "C", "D")]
        untouched_v1_rung_rates[r] = round(mean(vals) * 100.0, 2)

    ds_slice_means = defaultdict(list)
    for g, c in heldout_cases.items():
        ds_slice_means[c["dataset"]].append((c["decoy_direction"], mean(q_scores[c["dataset"]][q] for q in c["query_ids"])))
    common_support_overlap = {}
    for ds, pairs in ds_slice_means.items():
        pos_v = [v for s, v in pairs if s == "+"]
        neg_v = [v for s, v in pairs if s == "-"]
        common_support_overlap[ds] = {
            "pos_max_slice_bm25": round(max(pos_v), 4),
            "neg_min_slice_bm25": round(min(neg_v), 4),
            "strictly_separated_zero_overlap": max(pos_v) <= min(neg_v),
        }

    texts = [p["prose"] for p in passage_records]
    y_cit = np.array([1 if p["condition"] in ("B", "D") else 0 for p in passage_records], dtype=int)
    grps = np.array([p["group"] for p in passage_records])
    oof_prop = np.zeros(len(passage_records), dtype=float)
    gkf = GroupKFold(n_splits=6)
    for tr, te in gkf.split(texts, y_cit, grps):
        vec = FeatureUnion([
            ("w", TfidfVectorizer(ngram_range=(1, 2), max_features=3000)),
            ("c", TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=4000)),
        ])
        x_tr = vec.fit_transform([texts[i] for i in tr])
        x_te = vec.transform([texts[i] for i in te])
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(x_tr, y_cit[tr])
        oof_prop[te] = clf.predict_proba(x_te)[:, 1]

    disagree_err = np.array([abs(p["judge_err_rate"] - p["parser_err_rate"]) for p in passage_records])
    r_cue, p_cue = stats.pearsonr(oof_prop, disagree_err)
    clipped_p = np.clip(oof_prop, 0.10, 0.90)
    ipw_bd = [p["judge_err_rate"] / clipped_p[i] for i, p in enumerate(passage_records) if p["condition"] in ("B", "D")]
    ipw_ac = [p["judge_err_rate"] / (1.0 - clipped_p[i]) for i, p in enumerate(passage_records) if p["condition"] in ("A", "C")]
    w_bd = [1.0 / clipped_p[i] for i, p in enumerate(passage_records) if p["condition"] in ("B", "D")]
    w_ac = [1.0 / (1.0 - clipped_p[i]) for i, p in enumerate(passage_records) if p["condition"] in ("A", "C")]
    hajek_cit_err_pp = round((sum(ipw_bd) / sum(w_bd) - sum(ipw_ac) / sum(w_ac)) * 100.0, 2)

    val_dir = EVIDENCE / "scoring_v2/calibration_val"
    val_pkt = {r["id"]: r["prose"] for r in json.loads((val_dir / "blind-packet.json").read_text(encoding="utf-8"))}
    val_lbl = {r["id"]: r for r in json.loads((val_dir / "prose-labels.json").read_text(encoding="utf-8"))["rows"]}
    val_unb = json.loads((val_dir / "id-labels.json").read_text(encoding="utf-8"))["rows"]
    val_cases = {c["group"]: c for c in cases_v2 if c["split_role"] == "calibration_val"}

    def eval_extended_verifiers(unb_list, pkt_map, lbl_map, case_map):
        tiers = (
            "V0_token_set_membership",
            "V0b_unscoped_claim_numeric",
            "V1_scoped_numeric",
            "V2_fields_only",
            "V3_panel_anchor_only",
            "V4_full_scope_passage_gate",
            "V4_arth_delta_passive_gate",
            "V5_schema_gate",
            "V5_schema_strict_gate",
            "V5_calibrated_logistic",
            "V5_plus_passage_gate",
        )
        counts = {t: {"accepted": 0, "true_acc": 0, "false_rej": 0, "wrong_acc": 0, "clean_n": 0, "flawed_n": 0} for t in tiers}
        for entry in unb_list:
            bid = entry["id"]
            c = case_map[entry["group"]]
            shown = verifier_v2.shown_rows_for_entry(c, entry)
            t_scope = verifier_v2.make_target_scope(c)
            raw_prose = pkt_map[bid]
            v_dec, diag = verifier_v2.arena_passage_decisions(raw_prose, c["targets"], shown, t_scope, fit)
            parsed = diag["parsed"]
            sources_clean = [grade.row_without_ids(r) for r in shown]

            shown_nums = {r["score"] for r in shown}
            prose_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", raw_prose)]
            v0_tok = bool(prose_nums) and all(n in shown_nums for n in prose_nums)

            v0_unsc = True
            for t in c["targets"]:
                cl = parsed["claims"].get(t["method"])
                if not cl or cl.get("ambiguous") or not cl.get("number"):
                    v0_unsc = False
                    break
                cands = [verifier_v2.extract_symmetric_features(cl, r, t_scope) for r in sources_clean]
                if not any(f[8] == 1 for f in cands):
                    v0_unsc = False
                    break

            v4_arth = check_v4_arth_passage(raw_prose, c["targets"], shown, t_scope)
            sch_v5 = schema_gate_v5.TableSchema.from_rows(shown, c["targets"])
            ev_v5 = schema_gate_v5.evaluate_passage_v5(raw_prose, sch_v5)
            decs = {
                "V0_token_set_membership": v0_tok,
                "V0b_unscoped_claim_numeric": v0_unsc,
                "V1_scoped_numeric": v_dec["V1_numeric"],
                "V2_fields_only": v_dec["V2_fields_only"],
                "V3_panel_anchor_only": v_dec["V3_panel_anchor_only"],
                "V4_full_scope_passage_gate": v_dec["V4_full_scope_passage_gate"],
                "V4_arth_delta_passive_gate": v4_arth,
                "V5_schema_gate": bool(ev_v5["v5_accept"]),
                "V5_schema_strict_gate": bool(ev_v5["v5_strict_accept"]),
                "V5_calibrated_logistic": v_dec["V5_calibrated_logistic"],
                "V5_plus_passage_gate": v_dec["V5_plus_passage_gate"],
            }
            j_info = lbl_map[bid]["cross_family_judge"]
            j_clean = all(j_info["labels"].get(t["method"]) == "correct" for t in c["targets"])
            for t_name, acc in decs.items():
                st = counts[t_name]
                if acc:
                    st["accepted"] += 1
                if j_clean:
                    st["clean_n"] += 1
                    if acc:
                        st["true_acc"] += 1
                    else:
                        st["false_rej"] += 1
                else:
                    st["flawed_n"] += 1
                    if acc:
                        st["wrong_acc"] += 1
        out_t = {}
        for t_name, st in counts.items():
            tot = st["clean_n"] + st["flawed_n"]
            out_t[t_name] = {
                **st,
                "frr_pct": round(st["false_rej"] / st["clean_n"] * 100.0, 2) if st["clean_n"] else 0.0,
                "far_pct": round(st["wrong_acc"] / st["flawed_n"] * 100.0, 2) if st["flawed_n"] else 0.0,
                "review_queue_pct": round((tot - st["accepted"]) / tot * 100.0, 2) if tot else 0.0,
            }
        return out_t

    ver_val = eval_extended_verifiers(val_unb, val_pkt, val_lbl, val_cases)
    ver_held = eval_extended_verifiers(unblind_rows, packet, prose_rows, heldout_cases)

    audit80_rows = list(csv.DictReader((EVIDENCE / "sealed_heldout-v4-incremental-80-audit.csv").open(encoding="utf-8")))
    unb_by_id = {e["id"]: e for e in unblind_rows}
    v4_arth_on_80 = {"benign_rescued": 0, "benign_total": 0, "defect_caught": 0, "defect_total": 0}
    for r80 in audit80_rows:
        bid = r80["blind_id"]
        e = unb_by_id[bid]
        c = heldout_cases[e["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, e)
        acc = check_v4_arth_passage(packet[bid], c["targets"], shown, verifier_v2.make_target_scope(c))
        if r80["audit_verdict"] == "benign_or_regex_fp":
            v4_arth_on_80["benign_total"] += 1
            if acc:
                v4_arth_on_80["benign_rescued"] += 1
        else:
            v4_arth_on_80["defect_total"] += 1
            if not acc:
                v4_arth_on_80["defect_caught"] += 1

    total_claims = sum(label_counts.values())
    failed_claims = total_claims - int(label_counts.get("correct", 0))
    wrong_num_claims = int(label_counts.get("misattributed", 0)) + int(label_counts.get("other_error", 0))
    claim_denominator_audit = {
        "total_target_claims": total_claims,
        "correct_claims": int(label_counts.get("correct", 0)),
        "correct_pct_of_all": round(int(label_counts.get("correct", 0)) / total_claims * 100.0, 2),
        "failed_claims_total": failed_claims,
        "failed_pct_of_all": round(failed_claims / total_claims * 100.0, 2),
        "extracted_wrong_number_claims_total": wrong_num_claims,
        "misattributed_swaps": int(label_counts.get("misattributed", 0)),
        "misattributed_pct_of_all_claims": round(int(label_counts.get("misattributed", 0)) / total_claims * 100.0, 2),
        "misattributed_pct_of_all_failed_claims": round(int(label_counts.get("misattributed", 0)) / failed_claims * 100.0, 2),
        "misattributed_pct_of_extracted_wrong_numbers": round(int(label_counts.get("misattributed", 0)) / wrong_num_claims * 100.0, 2),
        "out_of_table_other_error": int(label_counts.get("other_error", 0)),
        "other_error_pct_of_all_failed_claims": round(int(label_counts.get("other_error", 0)) / failed_claims * 100.0, 2),
        "ambiguous_claims": int(label_counts.get("ambiguous", 0)),
        "ambiguous_pct_of_all_claims": round(int(label_counts.get("ambiguous", 0)) / total_claims * 100.0, 2),
        "ambiguous_pct_of_all_failed_claims": round(int(label_counts.get("ambiguous", 0)) / failed_claims * 100.0, 2),
        "ambiguous_subreasons": dict(ambig_reasons),
        "ambiguous_missing_qualifier_field_counts": dict(missing_field_counts),
        "omitted_claims": int(label_counts.get("omitted", 0)),
        "omitted_pct_of_all_claims": round(int(label_counts.get("omitted", 0)) / total_claims * 100.0, 2),
        "omitted_pct_of_all_failed_claims": round(int(label_counts.get("omitted", 0)) / failed_claims * 100.0, 2),
        "l3_16row_swap_decomposition": {
            "l3_total_misattributed_swaps": l3_swaps_total,
            "l3_stale_seed_retained": l3_seed_kept,
            "l3_stale_seed_share_of_l3_swaps_pct": round(l3_seed_kept / l3_swaps_total * 100.0, 2) if l3_swaps_total else 0.0,
            "l3_fresh_non_seed_row_swaps": l3_fresh_swaps,
            "l3_fresh_non_seed_share_of_l3_swaps_pct": round(l3_fresh_swaps / l3_swaps_total * 100.0, 2) if l3_swaps_total else 0.0,
        },
    }

    val_gold_v5_path = GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json"
    if val_gold_v5_path.is_file():
        vg_obj = json.loads(val_gold_v5_path.read_text(encoding="utf-8"))
        val_gold_map = vg_obj["rows_by_id"] if isinstance(vg_obj.get("rows_by_id"), dict) else {r["blind_id"]: r for r in vg_obj["rows"]}
    else:
        val_gold_map = json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8"))
    val_unb_by_id = {e["id"]: e for e in val_unb}
    val120_cp: dict[str, dict] = {}
    for gname in ("V0_token_set_membership", "V4_full_scope_passage_gate", "V4_arth_delta_passive_gate", "V5_schema_gate"):
        fa_k = fr_k = cl_n = fl_n = 0
        for vid, g_rec in sorted(val_gold_map.items()):
            ent_v = val_unb_by_id[vid]
            cv = val_cases[ent_v["group"]]
            shown_v = verifier_v2.shown_rows_for_entry(cv, ent_v)
            t_sc_v = verifier_v2.make_target_scope(cv)
            raw_v = val_pkt[vid]
            if gname == "V0_token_set_membership":
                s_nums = {r["score"] for r in shown_v}
                p_nums = [m.group(0) for m in re.finditer(r"(?<![\w.])\d+\.\d+(?!\s*%)", raw_v)]
                acc_v = bool(p_nums) and all(n in s_nums for n in p_nums)
            elif gname == "V4_full_scope_passage_gate":
                vd_v, _ = verifier_v2.arena_passage_decisions(raw_v, cv["targets"], shown_v, t_sc_v, fit)
                acc_v = bool(vd_v["V4_full_scope_passage_gate"])
            elif gname == "V4_arth_delta_passive_gate":
                acc_v = check_v4_arth_passage(raw_v, cv["targets"], shown_v, t_sc_v)
            else:
                acc_v = schema_gate_v5.check_v5_schema_passage(raw_v, cv["targets"], shown_v)
            if bool(g_rec.get("gold_passage_valid", g_rec.get("factual_passage_valid"))):
                cl_n += 1
                if not acc_v:
                    fr_k += 1
            else:
                fl_n += 1
                if acc_v:
                    fa_k += 1
        val120_cp[gname] = {
            "n_clean": cl_n,
            "n_flawed": fl_n,
            "fa": fa_k,
            "fr": fr_k,
            "far_pct": round(fa_k / fl_n * 100.0, 2),
            "far_clopper_pearson_ci95_pct": clopper_pearson_ci95_pct(fa_k, fl_n),
            "frr_pct": round(fr_k / cl_n * 100.0, 2),
            "frr_clopper_pearson_ci95_pct": clopper_pearson_ci95_pct(fr_k, cl_n),
        }

    pop_cells_s1: Counter[str] = Counter()
    cell_by_bid: dict[str, str] = {}
    stratum_by_bid: dict[str, str] = {}
    for ent in unblind_rows:
        bid = ent["id"]
        c = heldout_cases[ent["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, ent)
        v_dec, _ = verifier_v2.arena_passage_decisions(packet[bid], c["targets"], shown, verifier_v2.make_target_scope(c), fit)
        j_lbls = prose_rows[bid]["cross_family_judge"]["labels"]
        j_clean = all(j_lbls.get(t["method"]) == "correct" for t in c["targets"])
        st = reconcile_306_gold_v4.classify_stratum(bool(v_dec["V4_full_scope_passage_gate"]), j_clean)
        cid = reconcile_306_gold_v4.make_cell_id(st, ent["model_family"], ent["rung"], ent["condition"])
        stratum_by_bid[bid] = st
        cell_by_bid[bid] = cid
        pop_cells_s1[cid] += 1

    rows_361_csv = list(csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8")))
    s1_gold_v5_path = GOLD_V5_DIR / "study1_361_reconciled_gold_v5.json"
    if s1_gold_v5_path.is_file():
        s1g_obj = json.loads(s1_gold_v5_path.read_text(encoding="utf-8"))
        s1g_rows = s1g_obj.get("rows", s1g_obj)
        s1g_map = {r["blind_id"]: r for r in s1g_rows} if isinstance(s1g_rows, list) else s1g_rows
        for r_csv in rows_361_csv:
            if r_csv["blind_id"] in s1g_map:
                gv = bool(s1g_map[r_csv["blind_id"]].get("gold_passage_valid", s1g_map[r_csv["blind_id"]].get("factual_passage_valid")))
                r_csv["gold_passage_valid"] = "True" if gv else "False"
    sam_361 = Counter(cell_by_bid[r["blind_id"]] for r in rows_361_csv)
    dev_insp_path = GOLD_V5_DIR / "dev_inspected_ids.json"
    if dev_insp_path.is_file():
        insp_data = json.loads(dev_insp_path.read_text(encoding="utf-8"))
        insp_80_set = set(insp_data["dev_inspected_ids"])
        u281_w_map = {k: float(v) for k, v in insp_data.get("unseen_281_weights", {}).items()}
    else:
        insp_80_set = {r["blind_id"] for r in audit80_rows}
        u281_w_map = {}

    w361_fl = np.array([pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]] for r in rows_361_csv if r["gold_passage_valid"].lower() == "false"], dtype=float)
    w361_cl = np.array([pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]] for r in rows_361_csv if r["gold_passage_valid"].lower() == "true"], dtype=float)
    u281_rows = [r for r in rows_361_csv if r["blind_id"] not in insp_80_set]
    i80_rows = [r for r in rows_361_csv if r["blind_id"] in insp_80_set]
    w1648_fl = np.array([
        pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]
        for r in u281_rows if r["gold_passage_valid"].lower() == "false"
    ], dtype=float)
    w1648_cl = np.array([
        pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]
        for r in u281_rows if r["gold_passage_valid"].lower() == "true"
    ], dtype=float)
    w281_fl = np.array([
        u281_w_map.get(r["blind_id"], (146.0 / 66.0) if stratum_by_bid[r["blind_id"]] == "H2_v4_rejected_judge_clean" else pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]])
        for r in u281_rows if r["gold_passage_valid"].lower() == "false"
    ], dtype=float)
    w281_cl = np.array([
        u281_w_map.get(r["blind_id"], (146.0 / 66.0) if stratum_by_bid[r["blind_id"]] == "H2_v4_rejected_judge_clean" else pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]])
        for r in u281_rows if r["gold_passage_valid"].lower() == "true"
    ], dtype=float)

    rows_306_sub = [r for r in rows_361_csv if r["audit_wave"] == "original_306"]
    rows_55_sub = [r for r in rows_361_csv if r["audit_wave"] == "qwen_l3_supp_55"]
    sam_306 = Counter(cell_by_bid[r["blind_id"]] for r in rows_306_sub)
    blocks_36 = sorted(heldout_cases.keys())
    rng_im = np.random.default_rng(20261124)
    picks_im = rng_im.integers(0, len(blocks_36), size=(10000, len(blocks_36)))
    mult_im = np.zeros((10000, len(blocks_36)), dtype=float)
    for col_i in range(len(blocks_36)):
        np.add.at(mult_im, (np.arange(10000), picks_im[:, col_i]), 1.0)

    im_bounds_306: dict[str, dict] = {}
    manski_281_to_1728: dict[str, dict] = {}
    for gname in ("V0_token_set_membership", "V4_full_scope_passage_gate", "V4_arth_delta_passive_gate", "V5_schema_gate"):
        acc_by_bid: dict[str, bool] = {}
        for r in rows_361_csv:
            bid = r["blind_id"]
            ent = unb_by_id[bid]
            c = heldout_cases[ent["group"]]
            shown = verifier_v2.shown_rows_for_entry(c, ent)
            if gname == "V0_token_set_membership":
                acc_by_bid[bid] = bool(schema_gate_v5.evaluate_passage_v5(packet[bid], schema_gate_v5.TableSchema.from_rows(shown, c["targets"]))["v0_accept"])
            elif gname == "V4_full_scope_passage_gate":
                vd_s1, _ = verifier_v2.arena_passage_decisions(packet[bid], c["targets"], shown, verifier_v2.make_target_scope(c), fit)
                acc_by_bid[bid] = bool(vd_s1["V4_full_scope_passage_gate"])
            elif gname == "V4_arth_delta_passive_gate":
                acc_by_bid[bid] = check_v4_arth_passage(packet[bid], c["targets"], shown, verifier_v2.make_target_scope(c))
            else:
                acc_by_bid[bid] = schema_gate_v5.check_v5_schema_passage(packet[bid], c["targets"], shown)

        b_fa_u = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]) for r in u281_rows if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "false" and acc_by_bid[r["blind_id"]]) for g in blocks_36])
        b_fl_u = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]) for r in u281_rows if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "false") for g in blocks_36])
        b_fr_u = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]) for r in u281_rows if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "true" and (not acc_by_bid[r["blind_id"]])) for g in blocks_36])
        b_cl_u = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_361[cell_by_bid[r["blind_id"]]]) for r in u281_rows if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "true") for g in blocks_36])
        b_q_acc = np.array([sum(1.0 for r in i80_rows if unb_by_id[r["blind_id"]]["group"] == g and acc_by_bid[r["blind_id"]]) for g in blocks_36])
        b_q_rej = np.array([sum(1.0 for r in i80_rows if unb_by_id[r["blind_id"]]["group"] == g and (not acc_by_bid[r["blind_id"]])) for g in blocks_36])

        far_lo_u = float(b_fa_u.sum() / (b_fl_u.sum() + b_q_rej.sum()) * 100.0)
        far_hi_u = float((b_fa_u.sum() + b_q_acc.sum()) / (b_fl_u.sum() + b_q_acc.sum()) * 100.0)
        frr_lo_u = float(b_fr_u.sum() / (b_cl_u.sum() + b_q_acc.sum()) * 100.0)
        frr_hi_u = float((b_fr_u.sum() + b_q_rej.sum()) / (b_cl_u.sum() + b_q_rej.sum()) * 100.0)

        bt_far_lo = (mult_im @ b_fa_u) / ((mult_im @ b_fl_u) + (mult_im @ b_q_rej)) * 100.0
        bt_far_hi = ((mult_im @ b_fa_u) + (mult_im @ b_q_acc)) / ((mult_im @ b_fl_u) + (mult_im @ b_q_acc)) * 100.0
        bt_frr_lo = (mult_im @ b_fr_u) / ((mult_im @ b_cl_u) + (mult_im @ b_q_acc)) * 100.0
        bt_frr_hi = ((mult_im @ b_fr_u) + (mult_im @ b_q_rej)) / ((mult_im @ b_cl_u) + (mult_im @ b_q_rej)) * 100.0

        manski_281_to_1728[gname] = {
            "n1648_ipw_far_pct": round(float(b_fa_u.sum() / b_fl_u.sum() * 100.0), 2),
            "n1648_ipw_frr_pct": round(float(b_fr_u.sum() / b_cl_u.sum() * 100.0), 2),
            "quarantined_h2_accepted": int(b_q_acc.sum()),
            "quarantined_h2_rejected": int(b_q_rej.sum()),
            "manski_bounds_1728_far_pct": [round(far_lo_u, 2), round(far_hi_u, 2)],
            "manski_bounds_1728_frr_pct": [round(frr_lo_u, 2), round(frr_hi_u, 2)],
            "imbens_manski_ci95_1728_far_pct": imbens_manski_ci95_pct(far_lo_u, far_hi_u, float(np.std(bt_far_lo, ddof=1)), float(np.std(bt_far_hi, ddof=1))),
            "imbens_manski_ci95_1728_frr_pct": imbens_manski_ci95_pct(frr_lo_u, frr_hi_u, float(np.std(bt_frr_lo, ddof=1)), float(np.std(bt_frr_hi, ddof=1))),
        }
        if gname == "V0_token_set_membership":
            continue

        b_fa = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_306[cell_by_bid[r["blind_id"]]]) for r in rows_306_sub if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "false" and acc_by_bid[r["blind_id"]]) for g in blocks_36])
        b_fl = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_306[cell_by_bid[r["blind_id"]]]) for r in rows_306_sub if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "false") for g in blocks_36])
        b_fr = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_306[cell_by_bid[r["blind_id"]]]) for r in rows_306_sub if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "true" and (not acc_by_bid[r["blind_id"]])) for g in blocks_36])
        b_cl = np.array([sum((pop_cells_s1[cell_by_bid[r["blind_id"]]] / sam_306[cell_by_bid[r["blind_id"]]]) for r in rows_306_sub if unb_by_id[r["blind_id"]]["group"] == g and r["gold_passage_valid"].lower() == "true") for g in blocks_36])
        b_55_acc = np.array([sum(1.0 for r in rows_55_sub if unb_by_id[r["blind_id"]]["group"] == g and acc_by_bid[r["blind_id"]]) for g in blocks_36])
        b_55_rej = np.array([sum(1.0 for r in rows_55_sub if unb_by_id[r["blind_id"]]["group"] == g and (not acc_by_bid[r["blind_id"]])) for g in blocks_36])

        far_lo = float(b_fa.sum() / (b_fl.sum() + b_55_rej.sum()) * 100.0)
        far_hi = float((b_fa.sum() + b_55_acc.sum()) / (b_fl.sum() + b_55_acc.sum()) * 100.0)
        frr_lo = float(b_fr.sum() / (b_cl.sum() + b_55_acc.sum()) * 100.0)
        frr_hi = float((b_fr.sum() + b_55_rej.sum()) / (b_cl.sum() + b_55_rej.sum()) * 100.0)

        bf_lo = (mult_im @ b_fa) / ((mult_im @ b_fl) + (mult_im @ b_55_rej)) * 100.0
        bf_hi = ((mult_im @ b_fa) + (mult_im @ b_55_acc)) / ((mult_im @ b_fl) + (mult_im @ b_55_acc)) * 100.0
        br_lo = (mult_im @ b_fr) / ((mult_im @ b_cl) + (mult_im @ b_55_acc)) * 100.0
        br_hi = ((mult_im @ b_fr) + (mult_im @ b_55_rej)) / ((mult_im @ b_cl) + (mult_im @ b_55_rej)) * 100.0

        im_bounds_306[gname] = {
            "plugin_bounds_far_pct": [round(far_lo, 2), round(far_hi, 2)],
            "plugin_bounds_frr_pct": [round(frr_lo, 2), round(frr_hi, 2)],
            "imbens_manski_far_ci95_pct": imbens_manski_ci95_pct(far_lo, far_hi, float(np.std(bf_lo, ddof=1)), float(np.std(bf_hi, ddof=1))),
            "imbens_manski_frr_ci95_pct": imbens_manski_ci95_pct(frr_lo, frr_hi, float(np.std(br_lo, ddof=1)), float(np.std(br_hi, ddof=1))),
        }

    payload = {
        "extended_contrasts_overall_block_vs_dataset_clusters": extended_overall,
        "proximity_by_rung_C_minus_A_vs_D_minus_B": {
            "C_minus_A": c_minus_a_by_rung,
            "D_minus_B": d_minus_b_by_rung,
        },
        "v1_prototype_disjoint_sensitivity": {
            "untouched_3_datasets_FiQA_SCIDOCS_Quora_B18": {
                "rung_misattribution_pct": untouched_v1_rung_rates,
                "misattributed_C_minus_A": evaluate_extended_contrast(v1_ds_sub, block_ds, {"C": 1.0, "A": -1.0}, block_model_cond=v1_ds_mod_sub),
                "misattributed_Pooled_Proximity": evaluate_extended_contrast(v1_ds_sub, block_ds, {"C": 0.5, "D": 0.5, "A": -0.5, "B": -0.5}, block_model_cond=v1_ds_mod_sub),
                "any_error_Pooled_Citation": evaluate_extended_contrast(v1_ds_err_sub, block_ds, {"D": 0.5, "B": 0.5, "C": -0.5, "A": -0.5}, block_model_cond=v1_ds_err_mod_sub),
            },
            "zero_v1_target_overlap_blocks": {
                "n_blocks": len(v1_blk_sub),
                "misattributed_C_minus_A": evaluate_extended_contrast(v1_blk_sub, block_ds, {"C": 1.0, "A": -1.0}, block_model_cond=v1_blk_mod_sub),
            },
        },
        "claim_denominator_audit": claim_denominator_audit,
        "post_stratification_and_calibration_uncertainty": {
            "kish_effective_sample_sizes": {
                "S1_all_361": {
                    "population_N": 1728,
                    "ess_far": round(float((np.sum(w361_fl) ** 2) / np.sum(w361_fl ** 2)), 2),
                    "ess_frr": round(float((np.sum(w361_cl) ** 2) / np.sum(w361_cl ** 2)), 2),
                    "max_ipw_weight": round(float(np.max(w361_fl)), 2),
                },
                "S1_unseen_281_subpop_1648": {
                    "population_N": 1648,
                    "ess_far": round(float((np.sum(w1648_fl) ** 2) / np.sum(w1648_fl ** 2)), 2),
                    "ess_frr": round(float((np.sum(w1648_cl) ** 2) / np.sum(w1648_cl ** 2)), 2),
                    "max_ipw_weight": round(float(np.max(w1648_fl)), 2),
                },
                "S1_unseen_281": {
                    "population_N": 1728,
                    "ess_far": round(float((np.sum(w281_fl) ** 2) / np.sum(w281_fl ** 2)), 2),
                    "ess_frr": round(float((np.sum(w281_cl) ** 2) / np.sum(w281_cl ** 2)), 2),
                    "max_ipw_weight": round(float(np.max(w281_fl)), 2),
                },
            },
            "val120_clopper_pearson_ci95": val120_cp,
            "manski_bounds_unseen_281_to_1728": manski_281_to_1728,
            "imbens_manski_306_missing_cell_bounds": im_bounds_306,
        },
        "sign_assignment_common_support_audit": common_support_overlap,
        "residual_citation_cue_propensity_audit": {
            "oof_6fold_roc_auc": round(float(np.mean([
                1.0 if oof_prop[i] > oof_prop[j] else (0.5 if oof_prop[i] == oof_prop[j] else 0.0)
                for i in range(len(y_cit)) if y_cit[i] == 1
                for j in range(len(y_cit)) if y_cit[j] == 0
            ])), 4),
            "propensity_vs_parser_judge_disagreement_r": round(float(r_cue), 4),
            "propensity_vs_parser_judge_disagreement_p": round(float(p_cue), 6),
            "unweighted_pure_judge_citation_any_error_diff_pp": extended_overall["pure_judge_any_error"]["Pooled Citation 0.5*[(D-C)+(B-A)]"]["estimate_pp"],
            "hajek_ipw_pure_judge_citation_any_error_diff_pp": hajek_cit_err_pp,
        },
        "extended_verifier_arena_calibration_val": ver_val,
        "extended_verifier_arena_sealed_heldout": ver_held,
        "v4_arth_audit_on_80_incremental_rejections": v4_arth_on_80,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=EVIDENCE / "study1-sensitivity-v4.json")
    args = parser.parse_args()
    res = run_study1_sensitivity(args.out)
    print(json.dumps({
        "C_minus_A_block_ci": res["extended_contrasts_overall_block_vs_dataset_clusters"]["parser_misattributed"]["C - A (Proximity | Uncited)"]["block_cluster_t95_pp"],
        "C_minus_A_dataset_ci": res["extended_contrasts_overall_block_vs_dataset_clusters"]["parser_misattributed"]["C - A (Proximity | Uncited)"]["dataset_cluster_t95_pp"],
        "L1_D_minus_B_pp": res["proximity_by_rung_C_minus_A_vs_D_minus_B"]["D_minus_B"]["L1_preserve"]["estimate_pp"],
        "untouched_18blocks_rungs": res["v1_prototype_disjoint_sensitivity"]["untouched_3_datasets_FiQA_SCIDOCS_Quora_B18"]["rung_misattribution_pct"],
        "cue_r": res["residual_citation_cue_propensity_audit"]["propensity_vs_parser_judge_disagreement_r"],
        "V0_tok_FAR": res["extended_verifier_arena_sealed_heldout"]["V0_token_set_membership"]["far_pct"],
        "V0b_FAR": res["extended_verifier_arena_sealed_heldout"]["V0b_unscoped_claim_numeric"]["far_pct"],
        "V1_FAR": res["extended_verifier_arena_sealed_heldout"]["V1_scoped_numeric"]["far_pct"],
        "V4_FAR_FRR": (
            res["extended_verifier_arena_sealed_heldout"]["V4_full_scope_passage_gate"]["far_pct"],
            res["extended_verifier_arena_sealed_heldout"]["V4_full_scope_passage_gate"]["frr_pct"],
        ),
        "V4_arth_FAR_FRR": (
            res["extended_verifier_arena_sealed_heldout"]["V4_arth_delta_passive_gate"]["far_pct"],
            res["extended_verifier_arena_sealed_heldout"]["V4_arth_delta_passive_gate"]["frr_pct"],
        ),
        "v4_arth_on_80": res["v4_arth_audit_on_80_incremental_rejections"],
    }, indent=2))


if __name__ == "__main__":
    main()
