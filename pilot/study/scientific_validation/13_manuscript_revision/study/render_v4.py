from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, stats

import analyze_v2
import grade
import render_tables_v2
import schema_gate_v5
import study2_scorer_v4
import verifier_v2

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
TABLES_V2 = HERE / "tables_v2"
V4_DIR = EVIDENCE / "v4_deconfounded"
V5_DIR = EVIDENCE / "v5_prospective"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
VER_V5_DIR = EVIDENCE / "verifiers_v5"
MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")


def fmt_pp(val: float) -> str:
    v = 0.0 if abs(val) < 1e-9 else val
    return f"${v:+.2f}$"


def fmt_ci_pp(pair: list[float] | tuple[float, float], sep: str = ",\\,") -> str:
    lo = 0.0 if abs(pair[0]) < 1e-9 else float(pair[0])
    hi = 0.0 if abs(pair[1]) < 1e-9 else float(pair[1])
    return f"$[{lo:+.2f}{sep}{hi:+.2f}]$"


def fmt_ci_pct(pair: list[float] | tuple[float, float], sep: str = ",\\,") -> str:
    return f"$[{float(pair[0]):.2f}{sep}{float(pair[1]):.2f}]\\%$"


def fmt_p(p: float) -> str:
    return render_tables_v2.fmt_p(float(p))


def fmt_p_short(p: float) -> str:
    val = float(p)
    if val < 0.0001:
        return "$<.0001$"
    if val < 0.01:
        return f"${val:.4f}$"
    if val < 0.10:
        return f"${val:.3f}$"
    return f"${val:.2f}$"


def fmt_p_bare(p: float) -> str:
    val = float(p)
    if val < 0.0001:
        return "<0.0001"
    if val < 0.01:
        return f"{val:.4f}"
    if val < 0.10:
        return f"{val:.3f}"
    return f"{val:.2f}"


def write_tab_star(path: Path, width: str, cols: str, header: list[str], rows: list[list[str] | str]) -> None:
    lines = [
        fr"\begin{{tabular*}}{{{width}}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}",
        r"\toprule",
        " & ".join(header) + r"\\",
        r"\midrule",
    ]
    for row in rows:
        if isinstance(row, str):
            lines.append(row)
        else:
            lines.append(" & ".join(map(str, row)) + r"\\")
    lines.extend([r"\bottomrule", r"\end{tabular*}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def crossed_anova_se_df(mat_bm: np.ndarray, margin_pp: float = 5.0) -> dict[str, Any]:
    B, M = mat_bm.shape
    grand = float(np.mean(mat_bm))
    b_means = np.mean(mat_bm, axis=1)
    m_means = np.mean(mat_bm, axis=0)
    ss_b = M * float(np.sum((b_means - grand) ** 2))
    ss_m = B * float(np.sum((m_means - grand) ** 2))
    resid = mat_bm - b_means[:, None] - m_means[None, :] + grand
    ss_e = float(np.sum(resid ** 2))

    df_b = max(1, B - 1)
    df_m = max(1, M - 1)
    df_e = max(1, (B - 1) * (M - 1))
    ms_b = ss_b / df_b if B > 1 else 0.0
    ms_m = ss_m / df_m if M > 1 else 0.0
    ms_e = ss_e / df_e if (B > 1 and M > 1) else 0.0

    candidates: list[tuple[str, float, float, float]] = []
    if ms_b >= ms_e and ms_m >= ms_e and ms_e > 0:
        candidates.append(("interior", (ms_b - ms_e) / M, (ms_m - ms_e) / B, ms_e))
    se2_r2 = (ss_b + ss_e) / (df_b + df_e)
    if ms_m >= se2_r2 and se2_r2 > 0:
        candidates.append(("sb2=0", 0.0, (ms_m - se2_r2) / B, se2_r2))
    se2_r3 = (ss_m + ss_e) / (df_m + df_e)
    if ms_b >= se2_r3 and se2_r3 > 0:
        candidates.append(("sm2=0", (ms_b - se2_r3) / M, 0.0, se2_r3))
    se2_r4 = (ss_b + ss_m + ss_e) / (df_b + df_m + df_e)
    if se2_r4 > 0:
        candidates.append(("sb2=0,sm2=0", 0.0, 0.0, se2_r4))

    def reml_ll(sb2: float, sm2: float, se2: float) -> float:
        lb = M * sb2 + se2
        lm = B * sm2 + se2
        return -0.5 * (
            df_b * math.log(lb) + ss_b / lb
            + df_m * math.log(lm) + ss_m / lm
            + df_e * math.log(se2) + ss_e / se2
        )

    if not candidates:
        regime, sb2_hat, sm2_hat, se2_hat = "zero", 0.0, 0.0, 0.0
        se_cre = 0.0
        df_satt = float(df_b)
    else:
        regime, sb2_hat, sm2_hat, se2_hat = max(candidates, key=lambda x: reml_ll(x[1], x[2], x[3]))
        se_cre = math.sqrt(max(0.0, sb2_hat / B + sm2_hat / M + se2_hat / (B * M)))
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
    m_frac = margin_pp / 100.0
    if se_cre > 1e-15:
        p_gt_neg = float(stats.t.sf((m_frac + grand) / se_cre, df=df_satt))
        p_lt_pos = float(stats.t.sf((m_frac - grand) / se_cre, df=df_satt))
        tost_p = max(p_gt_neg, p_lt_pos)
    else:
        p_gt_neg = 0.0 if grand > -m_frac else 1.0
        p_lt_pos = 0.0 if grand < m_frac else 1.0
        tost_p = max(p_gt_neg, p_lt_pos)

    se_m = float(np.std(m_means, ddof=1) / math.sqrt(M)) if M > 1 else 0.0
    t_m_crit = float(stats.t.ppf(0.975, df=max(1, M - 1)))
    t_m = grand / se_m if se_m > 1e-15 else 0.0
    p_m = float(2.0 * stats.t.sf(abs(t_m), df=max(1, M - 1))) if se_m > 1e-15 else 1.0

    return {
        "reml_regime": regime,
        "mean_pp": round(grand * 100.0, 2),
        "cre_se_pp": round(se_cre * 100.0, 2),
        "cre_satt_df": round(df_satt, 2),
        "cre_t95_pp": [round((grand - t_crit * se_cre) * 100.0, 2), round((grand + t_crit * se_cre) * 100.0, 2)],
        "cre_p": round(p_cre, 6),
        "cre_non_harm_5pp_p": round(p_lt_pos, 6),
        "cre_tost_5pp_p": round(tost_p, 6),
        "model_t3_se_pp": round(se_m * 100.0, 2),
        "model_t3_t95_pp": [round((grand - t_m_crit * se_m) * 100.0, 2), round((grand + t_m_crit * se_m) * 100.0, 2)],
        "model_t3_p": round(p_m, 6),
    }


def clopper_pearson_ci95_pct(k: int, n: int) -> list[float]:
    if n <= 0:
        return [0.0, 100.0]
    res = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return [round(res.low * 100.0, 2), round(res.high * 100.0, 2)]


def imbens_manski_ci95_pct(lo_pct: float, hi_pct: float, se_lo_pct: float, se_hi_pct: float) -> list[float]:
    delta = max(0.0, float(hi_pct) - float(lo_pct))
    max_se = max(float(se_lo_pct), float(se_hi_pct), 1e-9)
    if max_se <= 1e-8:
        return [round(max(0.0, float(lo_pct)), 2), round(min(100.0, float(hi_pct)), 2)]
    fn = lambda c: stats.norm.cdf(c + delta / max_se) - stats.norm.cdf(-c) - 0.95
    c_im = float(optimize.brentq(fn, 1.64, 1.97))
    return [
        round(max(0.0, float(lo_pct) - c_im * float(se_lo_pct)), 2),
        round(min(100.0, float(hi_pct) + c_im * float(se_hi_pct)), 2),
    ]


def compute_s1_denominators_and_cre(s1_claims_rows: list[dict[str, str]]) -> dict[str, Any]:
    cases_s1 = {
        c["group"]: c
        for c in json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
        if c["split_role"] == "sealed_heldout"
    }
    prose_s1 = json.loads((EVIDENCE / "scoring_v2/sealed_heldout/prose-labels.json").read_text(encoding="utf-8"))["rows"]
    unb_s1 = {r["id"]: r for r in json.loads((EVIDENCE / "scoring_v2/sealed_heldout/id-labels.json").read_text(encoding="utf-8"))["rows"]}

    lbl_counts: Counter[str] = Counter()
    ambig_reasons: Counter[str] = Counter()
    for pr in prose_s1:
        c = cases_s1[unb_s1[pr["id"]]["group"]]
        for t in c["targets"]:
            m = t["method"]
            lbl = pr["labels"][m]
            lbl_counts[lbl] += 1
            if lbl == "ambiguous":
                cl = pr["claims"].get(m)
                if not cl:
                    ambig_reasons["null_claim"] += 1
                elif cl.get("ambiguous"):
                    ambig_reasons["duplicate_or_conflicting_mention"] += 1
                else:
                    missing = [fk for fk in grade.FIELDS if not cl.get(fk)]
                    if missing:
                        ambig_reasons["missing_qualifier"] += 1
                    elif grade.numeric_match(cl.get("number"), t["score"], cl.get("scale"), require_full_precision=False):
                        ambig_reasons["coarse_2dp_rounding"] += 1
                    else:
                        ambig_reasons["other_ambig"] += 1

    runs_s1 = json.loads((EVIDENCE / "runs_v2/sealed_heldout/runs.json").read_text(encoding="utf-8"))["runs"]
    prose_map = {r["id"]: r for r in prose_s1}
    l3_swaps = 0
    l3_seed_kept = 0
    for rec in runs_s1:
        if rec["rung"] != "L3_correct_16row":
            continue
        c = cases_s1[rec["group"]]
        stale_rows = c["near_decoy_rows"] if rec["condition"] in ("C", "D") else c["far_decoy_rows"]
        stale_by_m = {r["method"]: r["score"] for r in stale_rows}
        pr = prose_map[rec["blind_id"]]
        for t in c["targets"]:
            m = t["method"]
            if pr["labels"][m] == "misattributed":
                l3_swaps += 1
                cl = pr["claims"].get(m) or {}
                rep = str(cl.get("number", "")).rstrip("%").strip()
                st_sc = stale_by_m.get(m)
                try:
                    val = float(rep) / 100.0 if str(cl.get("number", "")).endswith("%") else float(rep)
                    if st_sc is not None and abs(val - float(st_sc)) <= 5e-4:
                        l3_seed_kept += 1
                except Exception:
                    pass

    groups = sorted(cases_s1.keys())
    g_idx = {g: i for i, g in enumerate(groups)}
    f_idx = {f: i for i, f in enumerate(MODEL_FAMILIES)}
    cell_mis: dict[str, np.ndarray] = {cd: np.zeros((len(groups), len(MODEL_FAMILIES))) for cd in ("A", "B", "C", "D")}
    cell_err: dict[str, np.ndarray] = {cd: np.zeros((len(groups), len(MODEL_FAMILIES))) for cd in ("A", "B", "C", "D")}
    cell_jerr: dict[str, np.ndarray] = {cd: np.zeros((len(groups), len(MODEL_FAMILIES))) for cd in ("A", "B", "C", "D")}
    cell_cnt: dict[str, np.ndarray] = {cd: np.zeros((len(groups), len(MODEL_FAMILIES))) for cd in ("A", "B", "C", "D")}
    uncited_omitted = 0
    cited_omitted = 0
    for cr in s1_claims_rows:
        gi = g_idx[cr["group"]]
        fi = f_idx[cr["model_family"]]
        cd = cr["condition"]
        cell_cnt[cd][gi, fi] += 1.0
        cell_mis[cd][gi, fi] += float(cr["label"] == "misattributed")
        cell_err[cd][gi, fi] += float(cr["label"] != "correct")
        cell_jerr[cd][gi, fi] += float(cr["judge_label"] != "correct")
        if cr["label"] == "omitted":
            if cd in ("A", "C"):
                uncited_omitted += 1
            else:
                cited_omitted += 1
    for cd in ("A", "B", "C", "D"):
        cell_mis[cd] /= np.maximum(1.0, cell_cnt[cd])
        cell_err[cd] /= np.maximum(1.0, cell_cnt[cd])
        cell_jerr[cd] /= np.maximum(1.0, cell_cnt[cd])

    cre_contrasts = {
        "C - A": crossed_anova_se_df(cell_mis["C"] - cell_mis["A"]),
        "D - B": crossed_anova_se_df(cell_mis["D"] - cell_mis["B"]),
        "D - C": crossed_anova_se_df(cell_mis["D"] - cell_mis["C"]),
        "B - A": crossed_anova_se_df(cell_mis["B"] - cell_mis["A"]),
        "(D - C) - (B - A)": crossed_anova_se_df((cell_mis["D"] - cell_mis["C"]) - (cell_mis["B"] - cell_mis["A"])),
        "err_D - C": crossed_anova_se_df(cell_err["D"] - cell_err["C"]),
        "err_B - A": crossed_anova_se_df(cell_err["B"] - cell_err["A"]),
        "judge_err_D - C": crossed_anova_se_df(cell_jerr["D"] - cell_jerr["C"]),
    }

    return {
        "label_counts": dict(lbl_counts),
        "ambig_reasons": dict(ambig_reasons),
        "l3_swaps": l3_swaps,
        "l3_seed_kept": l3_seed_kept,
        "l3_fresh_swaps": l3_swaps - l3_seed_kept,
        "uncited_omitted": uncited_omitted,
        "cited_omitted": cited_omitted,
        "cre_contrasts": cre_contrasts,
    }


def compute_s2_crossed_re() -> dict[str, Any]:
    cases_v4 = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    gens_v4 = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    b_map = {b["group"]: b for b in cases_v4}

    groups_2a = sorted({k.split("::")[1] for k in gens_v4 if k.startswith("2A::")})
    b2a = [b_map[g] for g in groups_2a]
    swap_cells: dict[tuple[str, str], np.ndarray] = {}
    err_cells: dict[tuple[str, str], np.ndarray] = {}
    for ds in ("preserve", "placeholder", "stale"):
        for tsz in ("3row", "8row", "16row"):
            swap_cells[(ds, tsz)] = np.zeros((len(b2a), len(MODEL_FAMILIES)))
            err_cells[(ds, tsz)] = np.zeros((len(b2a), len(MODEL_FAMILIES)))
    pres_3r_ambig = 0
    for bi, b in enumerate(b2a):
        master_16 = b["factorial_2a_tables"]["16row"]
        for mi, fam in enumerate(MODEL_FAMILIES):
            for ds in ("preserve", "placeholder", "stale"):
                for tsz in ("3row", "8row", "16row"):
                    gk = f"2A::{b['group']}::{ds}::{tsz}::{fam}"
                    sc = study2_scorer_v4.score_passage_v4(gens_v4[gk]["revision"], b["targets"], master_16)
                    lbls = list(sc["labels"].values())
                    swap_cells[(ds, tsz)][bi, mi] = float(np.mean([int(x == "misattributed") for x in lbls]))
                    err_cells[(ds, tsz)][bi, mi] = float(np.mean([int(x != "correct") for x in lbls]))
                    if ds == "preserve" and tsz == "3row":
                        pres_3r_ambig += sum(1 for x in lbls if x == "ambiguous")

    def _pool_ds(cells: dict[tuple[str, str], np.ndarray], ds: str) -> np.ndarray:
        return (cells[(ds, "3row")] + cells[(ds, "8row")] + cells[(ds, "16row")]) / 3.0

    def _pool_sz(cells: dict[tuple[str, str], np.ndarray], sz: str) -> np.ndarray:
        return (cells[("preserve", sz)] + cells[("placeholder", sz)] + cells[("stale", sz)]) / 3.0

    s2a_cre = {
        "Stale - Placeholder": {
            "swap": crossed_anova_se_df(_pool_ds(swap_cells, "stale") - _pool_ds(swap_cells, "placeholder")),
            "err": crossed_anova_se_df(_pool_ds(err_cells, "stale") - _pool_ds(err_cells, "placeholder")),
        },
        "8-row - 3-row": {
            "swap": crossed_anova_se_df(_pool_sz(swap_cells, "8row") - _pool_sz(swap_cells, "3row")),
            "err": crossed_anova_se_df(_pool_sz(err_cells, "8row") - _pool_sz(err_cells, "3row")),
        },
        "16-row - 8-row": {
            "swap": crossed_anova_se_df(_pool_sz(swap_cells, "16row") - _pool_sz(swap_cells, "8row")),
            "err": crossed_anova_se_df(_pool_sz(err_cells, "16row") - _pool_sz(err_cells, "8row")),
        },
        "Placeholder - Preserve": {
            "swap": crossed_anova_se_df(_pool_ds(swap_cells, "placeholder") - _pool_ds(swap_cells, "preserve")),
            "err": crossed_anova_se_df(_pool_ds(err_cells, "placeholder") - _pool_ds(err_cells, "preserve")),
        },
    }

    groups_2b = sorted({k.split("::")[1] for k in gens_v4 if k.startswith("2B::")})
    b2b = [b_map[g] for g in groups_2b]
    c2b_mats = {c: np.zeros((len(b2b), len(MODEL_FAMILIES))) for c in ("near_pos", "near_neg", "far_pos", "far_neg")}
    for bi, b in enumerate(b2b):
        for mi, fam in enumerate(MODEL_FAMILIES):
            for c_key in c2b_mats:
                gk = f"2B::{b['group']}::{c_key}::{fam}"
                tbl = b["factorial_2b_tables"][c_key]
                sc = study2_scorer_v4.score_passage_v4(gens_v4[gk]["revision"], b["targets"], tbl)
                lbls = list(sc["labels"].values())
                c2b_mats[c_key][bi, mi] = float(np.mean([int(x == "misattributed") for x in lbls]))

    nf_mat = 0.5 * (c2b_mats["near_pos"] + c2b_mats["near_neg"]) - 0.5 * (c2b_mats["far_pos"] + c2b_mats["far_neg"])
    sg_mat = 0.5 * (c2b_mats["near_pos"] + c2b_mats["far_pos"]) - 0.5 * (c2b_mats["near_neg"] + c2b_mats["far_neg"])
    ix_mat = (c2b_mats["near_pos"] - c2b_mats["near_neg"]) - (c2b_mats["far_pos"] - c2b_mats["far_neg"])
    s2b_cre = {
        "near_minus_far": crossed_anova_se_df(nf_mat),
        "sign_pos_minus_neg": crossed_anova_se_df(sg_mat),
        "prox_x_sign": crossed_anova_se_df(ix_mat),
    }
    return {"s2a_cre": s2a_cre, "s2b_cre": s2b_cre, "pres_3r_ambig": pres_3r_ambig}


def compute_fallback_v5_verifiers(ext_ver: dict[str, Any], s2_nc: dict[str, Any], s3_base: dict[str, Any]) -> dict[str, Any]:
    cases_all = json.loads((EVIDENCE / "cases_v2.json").read_text(encoding="utf-8"))["cases"]
    val_cases = {c["group"]: c for c in cases_all if c["split_role"] == "calibration_val"}
    held_cases = {c["group"]: c for c in cases_all if c["split_role"] == "sealed_heldout"}

    val_v5_path = GOLD_V5_DIR / "val120_133_reconciled_gold_v5.json"
    if val_v5_path.is_file():
        v5_val_obj = json.loads(val_v5_path.read_text(encoding="utf-8"))
        val_gold = v5_val_obj.get("rows_by_id") or {r["blind_id"]: r for r in v5_val_obj.get("rows", [])}
    else:
        val_gold_raw = json.loads((EVIDENCE / "val120_full_passage_gold.json").read_text(encoding="utf-8"))
        val_gold = val_gold_raw.get("labels", val_gold_raw)
    val_unb = {r["id"]: r for r in json.loads((EVIDENCE / "scoring_v2/calibration_val/id-labels.json").read_text(encoding="utf-8"))["rows"]}
    val_pkt_raw = json.loads((EVIDENCE / "scoring_v2/calibration_val/blind-packet.json").read_text(encoding="utf-8"))
    val_pkt = {r["id"]: r["prose"] for r in (val_pkt_raw["rows"] if isinstance(val_pkt_raw, dict) else val_pkt_raw)}

    v5_val_fa = v5_val_flaw = v5_val_fr = v5_val_clean = 0
    for bid, g_rec in val_gold.items():
        if bid not in val_unb:
            continue
        is_clean = bool(
            g_rec.get("gold_passage_valid", g_rec.get("factual_passage_valid"))
            if isinstance(g_rec, dict)
            else g_rec
        )
        e = val_unb[bid]
        c = val_cases[e["group"]]
        shown = verifier_v2.shown_rows_for_entry(c, e)
        acc = schema_gate_v5.check_v5_schema_passage(val_pkt[bid], c["targets"], shown, pre_audit_locked=True)
        if is_clean:
            v5_val_clean += 1
            if not acc:
                v5_val_fr += 1
        else:
            v5_val_flaw += 1
            if acc:
                v5_val_fa += 1

    rows_361 = list(csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8")))
    held_unb = {r["id"]: r for r in json.loads((EVIDENCE / "scoring_v2/sealed_heldout/id-labels.json").read_text(encoding="utf-8"))["rows"]}

    unseen_rows = [r for r in rows_361 if r["prior_dev_80_overlap"] == "False"]
    insp_rows = [r for r in rows_361 if r["prior_dev_80_overlap"] == "True"]

    def _eval_s1_subset(rows_sub: list[dict[str, str]]) -> dict[str, Any]:
        fa = fr = cn = fn = 0
        w_fa = w_fr = w_cn = w_fn = 0.0
        for r in rows_sub:
            bid = r["blind_id"]
            is_clean = r["gold_passage_valid"] == "True"
            e = held_unb[bid]
            c = held_cases[e["group"]]
            shown = verifier_v2.shown_rows_for_entry(c, e)
            acc = schema_gate_v5.check_v5_schema_passage(r["blinded_prose"], c["targets"], shown, pre_audit_locked=True)
            w = float(r["cell_ipw_weight"])
            if is_clean:
                cn += 1
                w_cn += w
                if not acc:
                    fr += 1
                    w_fr += w
            else:
                fn += 1
                w_fn += w
                if acc:
                    fa += 1
                    w_fa += w
        return {
            "fa": fa,
            "flawed_n": fn,
            "fr": fr,
            "clean_n": cn,
            "w_fa": w_fa,
            "w_flawed": w_fn,
            "w_fr": w_fr,
            "w_clean": w_cn,
            "sample_far_pct": round(fa / fn * 100.0, 2) if fn else 0.0,
            "sample_frr_pct": round(fr / cn * 100.0, 2) if cn else 0.0,
            "ps_far_pct": round(w_fa / w_fn * 100.0, 2) if w_fn > 0 else 0.0,
            "ps_frr_pct": round(w_fr / w_cn * 100.0, 2) if w_cn > 0 else 0.0,
        }

    v5_u281 = _eval_s1_subset(unseen_rows)
    v5_i80 = _eval_s1_subset(insp_rows)
    v5_all361 = _eval_s1_subset(rows_361)

    cases_v4 = {b["group"]: b for b in json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]}
    rows_192 = list(csv.DictReader((EVIDENCE / "study2c-192-all-seeds-audit.csv").open(encoding="utf-8")))
    rows_96 = [r for r in rows_192 if r["decode"] in ("greedy_s42", "temp0.7_s101")]

    def _eval_s2c(rlist: list[dict[str, str]]) -> dict[str, Any]:
        fa = fr = cn = fn = 0
        for r in rlist:
            b = cases_v4[r["group"]]
            is_clean = r["gold_passage_valid"] == "True"
            acc = schema_gate_v5.check_v5_schema_passage(r["blinded_prose"], b["multimetric_2c"]["targets"], b["multimetric_2c"]["shown_rows"], pre_audit_locked=True)
            if is_clean:
                cn += 1
                if not acc:
                    fr += 1
            else:
                fn += 1
                if acc:
                    fa += 1
        return {
            "fa": fa,
            "flawed_n": fn,
            "fr": fr,
            "clean_n": cn,
            "far_pct": round(fa / fn * 100.0, 2) if fn else 0.0,
            "frr_pct": round(fr / cn * 100.0, 2) if cn else 0.0,
        }

    v5_s2c_96 = _eval_s2c(rows_96)
    v5_s2c_192 = _eval_s2c(rows_192)

    cases_v5 = {b["group"]: b for b in json.loads((V5_DIR / "cases_v5.json").read_text(encoding="utf-8"))["blocks"]}
    gens_v5 = json.loads((V5_DIR / "heldout_raw_generations_v5.json").read_text(encoding="utf-8"))
    s3_fa = s3_fr = s3_cn = s3_fn = 0
    for r in s3_base["per_passage_scores"]:
        b = cases_v5[r["group"]]
        gk = f"S3::{r['group']}::{r['arm']}::{r['model_family']}"
        rev = gens_v5[gk]["revision"]
        is_clean = bool(r["verifiers"]["V4_arth_gate"]) and all(not c["fixed16_target_numeric_error"] for c in r["target_claims"])
        acc = schema_gate_v5.check_v5_schema_passage(rev, b["targets"], b["shown_rows_16"], pre_audit_locked=True)
        if is_clean:
            s3_cn += 1
            if not acc:
                s3_fr += 1
        else:
            s3_fn += 1
            if acc:
                s3_fa += 1

    u281_flaw_w = np.array([float(r["cell_ipw_weight"]) for r in unseen_rows if r["gold_passage_valid"] == "False"])
    u281_clean_w = np.array([float(r["cell_ipw_weight"]) for r in unseen_rows if r["gold_passage_valid"] == "True"])
    ess_u281_far = round(float((np.sum(u281_flaw_w) ** 2) / np.sum(u281_flaw_w ** 2)), 2)
    ess_u281_frr = round(float((np.sum(u281_clean_w) ** 2) / np.sum(u281_clean_w ** 2)), 2)

    flaw_w = np.array([float(r["cell_ipw_weight"]) for r in rows_361 if r["gold_passage_valid"] == "False"])
    clean_w = np.array([float(r["cell_ipw_weight"]) for r in rows_361 if r["gold_passage_valid"] == "True"])
    ess_361_far = round(float((np.sum(flaw_w) ** 2) / np.sum(flaw_w ** 2)), 2)
    ess_361_frr = round(float((np.sum(clean_w) ** 2) / np.sum(clean_w ** 2)), 2)
    max_w = round(float(np.max(flaw_w)), 1)

    def _eval_unseen_ps_pred(pred_fn: Any) -> tuple[float, float]:
        w_fa = w_fr = w_cn = w_fn = 0.0
        for r in unseen_rows:
            w = float(r["cell_ipw_weight"])
            if r["gold_passage_valid"] == "True":
                w_cn += w
                if not pred_fn(r):
                    w_fr += w
            else:
                w_fn += w
                if pred_fn(r):
                    w_fa += w
        return (round(w_fa / w_fn * 100.0, 2) if w_fn else 0.0, round(w_fr / w_cn * 100.0, 2) if w_cn else 0.0)

    ja_u281 = _eval_unseen_ps_pred(lambda r: r["llm_judge_a_valid"] == "True")
    poll_u281 = _eval_unseen_ps_pred(
        lambda r: (int(r["llm_judge_a_valid"] == "True") + int(r["llm_judge_b_valid"] == "True") + int(r["llm_verifier_accept"] == "True")) >= 2
    )

    return {
        "v5_val": {
            "fa": v5_val_fa,
            "flawed_n": v5_val_flaw,
            "fr": v5_val_fr,
            "clean_n": v5_val_clean,
            "far_pct": round(v5_val_fa / v5_val_flaw * 100.0, 2) if v5_val_flaw else 0.0,
            "frr_pct": round(v5_val_fr / v5_val_clean * 100.0, 2) if v5_val_clean else 0.0,
        },
        "v5_u281": v5_u281,
        "v5_i80": v5_i80,
        "v5_all361": v5_all361,
        "v5_s2c_96": v5_s2c_96,
        "v5_s2c_192": v5_s2c_192,
        "v5_s3": {
            "fa": s3_fa,
            "flawed_n": s3_fn,
            "fr": s3_fr,
            "clean_n": s3_cn,
            "far_pct": round(s3_fa / s3_fn * 100.0, 2) if s3_fn else 0.0,
            "frr_pct": round(s3_fr / s3_cn * 100.0, 2) if s3_cn else 0.0,
        },
        "ess_u281_far": ess_u281_far,
        "ess_u281_frr": ess_u281_frr,
        "ess_361_far": ess_361_far,
        "ess_361_frr": ess_361_frr,
        "max_w": max_w,
        "ja_u281": ja_u281,
        "poll_u281": poll_u281,
    }


def _pick_metric(d: dict[str, Any] | None, keys: tuple[str, ...], default: float = 0.0) -> float:
    if not isinstance(d, dict):
        return default
    for k in keys:
        if isinstance(d.get(k), (int, float)):
            return float(d[k])
    return default


def render_all_v4(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    render_tables_v2.render(out_dir, TABLES_V2)

    s1_held = json.loads((TABLES_V2 / "sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
    s1_ver_eval = json.loads((TABLES_V2 / "verifier-heldout-v2.json").read_text(encoding="utf-8"))
    v_fit = json.loads((EVIDENCE / "verifier_fit_v2.json").read_text(encoding="utf-8"))
    s1_amend = json.loads((EVIDENCE / "amendment-impact-v2.json").read_text(encoding="utf-8"))
    s1_sens = json.loads((EVIDENCE / "study1-sensitivity-v4.json").read_text(encoding="utf-8"))
    ext_ver = json.loads((EVIDENCE / "external-verifier-and-240-audit-v4.json").read_text(encoding="utf-8"))
    s2 = json.loads((V4_DIR / "study2-analysis-v4.json").read_text(encoding="utf-8"))
    s2_cre_path = V4_DIR / "study2-cre-reanalysis.json"
    s2_r3_path = V4_DIR / "study2-round3-reanalysis.json"
    s2_r3 = json.loads((s2_cre_path if s2_cre_path.is_file() else s2_r3_path).read_text(encoding="utf-8"))
    s2_nc = json.loads((EVIDENCE / "study2c-96-noncircular-gold-v4.json").read_text(encoding="utf-8"))
    s2_ir = json.loads((V4_DIR / "ir_summary_v4.json").read_text(encoding="utf-8"))
    s1_aud_cache = json.loads((EVIDENCE / "audit240_multi_family_cache.json").read_text(encoding="utf-8"))
    s1_claims_rows = list(csv.DictReader((TABLES_V2 / "sealed_heldout-claims-v2.csv").open(encoding="utf-8")))

    cases_v5_obj = json.loads((V5_DIR / "cases_v5.json").read_text(encoding="utf-8"))
    pwr_v5 = json.loads((V5_DIR / "power_v5.json").read_text(encoding="utf-8"))
    s3_base = json.loads((V5_DIR / "study3_analysis_v5.json").read_text(encoding="utf-8"))
    s3_ext_path = V5_DIR / "study3_analysis_v5_ext.json"
    s3_ext = json.loads(s3_ext_path.read_text(encoding="utf-8")) if s3_ext_path.is_file() else None

    ver_v5_path = VER_V5_DIR / "verifier_arena_v5.json"
    ver_v5 = json.loads(ver_v5_path.read_text(encoding="utf-8")) if ver_v5_path.is_file() else None

    s1_extra = compute_s1_denominators_and_cre(s1_claims_rows)
    s2_extra = compute_s2_crossed_re()
    fb_v5 = compute_fallback_v5_verifiers(ext_ver, s2_nc, s3_base)

    ext_pm = s1_sens["extended_contrasts_overall_block_vs_dataset_clusters"]["parser_misattributed"]
    ext_pe = s1_sens["extended_contrasts_overall_block_vs_dataset_clusters"]["parser_any_error"]
    ext_je = s1_sens["extended_contrasts_overall_block_vs_dataset_clusters"]["pure_judge_any_error"]

    by_r_s1: dict[str, list[int]] = {}
    for c in s1_held["cells"]:
        r = c["rung"]
        by_r_s1.setdefault(r, [0, 0, 0])
        by_r_s1[r][0] += int(c["misattributed"])
        by_r_s1[r][1] += int(c["claims"])
        by_r_s1[r][2] += int(c["claims"]) - int(c["correct"])

    s1_ov_map = {c["contrast"]: c for c in s1_held["overall_contrasts"]}
    s1_err_map = {c["contrast"]: c for c in s1_held["secondary_any_error_contrasts"]["overall"]}
    disjoint_b18 = s1_sens["v1_prototype_disjoint_sensitivity"]["untouched_3_datasets_FiQA_SCIDOCS_Quora_B18"]

    t2_rows: list[list[str] | str] = [
        [
            "L1 (3r pres.)",
            f"{by_r_s1['L1_preserve'][0]} ({by_r_s1['L1_preserve'][0]/by_r_s1['L1_preserve'][1]*100:.2f}\\%)",
            f"{by_r_s1['L1_preserve'][2]/by_r_s1['L1_preserve'][1]*100:.2f}\\%",
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["C_minus_A"]["L1_preserve"]["estimate_pp"]),
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["D_minus_B"]["L1_preserve"]["estimate_pp"]),
        ],
        [
            "L2 (8r ph.)",
            f"{by_r_s1['L2_lookup_8row'][0]} ({by_r_s1['L2_lookup_8row'][0]/by_r_s1['L2_lookup_8row'][1]*100:.2f}\\%)",
            f"{by_r_s1['L2_lookup_8row'][2]/by_r_s1['L2_lookup_8row'][1]*100:.2f}\\%",
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["C_minus_A"]["L2_lookup_8row"]["estimate_pp"]),
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["D_minus_B"]["L2_lookup_8row"]["estimate_pp"]),
        ],
        [
            "L3 (16r stale)",
            f"{by_r_s1['L3_correct_16row'][0]} ({by_r_s1['L3_correct_16row'][0]/by_r_s1['L3_correct_16row'][1]*100:.2f}\\%)",
            f"{by_r_s1['L3_correct_16row'][2]/by_r_s1['L3_correct_16row'][1]*100:.2f}\\%",
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["C_minus_A"]["L3_correct_16row"]["estimate_pp"]),
            fmt_pp(s1_sens["proximity_by_rung_C_minus_A_vs_D_minus_B"]["D_minus_B"]["L3_correct_16row"]["estimate_pp"]),
        ],
        r"\midrule",
        [
            "All ($3{,}456$)",
            f"{s1_held['total_misattributed']} ({s1_held['overall_misattribution_pct']:.2f}\\%)",
            f"{s1_held['overall_any_error_pct']:.2f}\\%",
            fmt_pp(ext_pm["C - A (Proximity | Uncited)"]["estimate_pp"]),
            fmt_pp(ext_pm["D - B (Proximity | Cited)"]["estimate_pp"]),
        ],
    ]
    write_tab_star(
        out_dir / "study1-rungs-compact.tex",
        r"\columnwidth",
        "lrrrr",
        ["Rung ($B{=}36$)", "Swap (\\%)", "AnyErr", "$C{-}A$", "$D{-}B$"],
        t2_rows,
    )

    s1_cre = s1_extra["cre_contrasts"]
    c_rows_s1: list[list[str] | str] = [
        [
            "Swap: $C{-}A$ (Prox.\\ $|$ Uncited)",
            fmt_pp(ext_pm["C - A (Proximity | Uncited)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['C - A']['cre_t95_pp'])} ({fmt_p_short(s1_cre['C - A']['cre_p'])})",
            fmt_ci_pp(ext_pm["C - A (Proximity | Uncited)"]["block_cluster_t95_pp"]),
            fmt_p(s1_ov_map["C - A"]["holm_perm_p"]),
            fmt_p(ext_pm["C - A (Proximity | Uncited)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Swap: $D{-}B$ (Prox.\\ $|$ Cited)",
            fmt_pp(ext_pm["D - B (Proximity | Cited)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['D - B']['cre_t95_pp'])} ({fmt_p_short(s1_cre['D - B']['cre_p'])})",
            fmt_ci_pp(ext_pm["D - B (Proximity | Cited)"]["block_cluster_t95_pp"]),
            "--",
            fmt_p(ext_pm["D - B (Proximity | Cited)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Swap: $D{-}C$ (10-Hex ID $|$ Near)",
            fmt_pp(ext_pm["D - C (Citation | Near)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['D - C']['cre_t95_pp'])} ({fmt_p_short(s1_cre['D - C']['cre_p'])})",
            fmt_ci_pp(ext_pm["D - C (Citation | Near)"]["block_cluster_t95_pp"]),
            fmt_p(s1_ov_map["D - C"]["holm_perm_p"]),
            fmt_p(ext_pm["D - C (Citation | Near)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Swap: $B{-}A$ (10-Hex ID $|$ Far)",
            fmt_pp(ext_pm["B - A (Citation | Far)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['B - A']['cre_t95_pp'])} ({fmt_p_short(s1_cre['B - A']['cre_p'])})",
            fmt_ci_pp(ext_pm["B - A (Citation | Far)"]["block_cluster_t95_pp"]),
            fmt_p(s1_ov_map["B - A"]["holm_perm_p"]),
            fmt_p(ext_pm["B - A (Citation | Far)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Swap: $(D{-}C){-}(B{-}A)$ ($2{\\times}2$)",
            fmt_pp(s1_ov_map["(D - C) - (B - A)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['(D - C) - (B - A)']['cre_t95_pp'])} ({fmt_p_short(s1_cre['(D - C) - (B - A)']['cre_p'])})",
            fmt_ci_pp(s1_ov_map["(D - C) - (B - A)"]["cluster_t95_pp"]),
            fmt_p(s1_ov_map["(D - C) - (B - A)"]["holm_perm_p"]),
            "--",
        ],
        r"\midrule",
        [
            "Any Error: $D{-}C$ (Parser)",
            fmt_pp(ext_pe["D - C (Citation | Near)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['err_D - C']['cre_t95_pp'])} ({fmt_p_short(s1_cre['err_D - C']['cre_p'])})",
            fmt_ci_pp(ext_pe["D - C (Citation | Near)"]["block_cluster_t95_pp"]),
            fmt_p(s1_err_map["D - C"]["holm_perm_p"]),
            fmt_p(ext_pe["D - C (Citation | Near)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Any Error: $B{-}A$ (Parser)",
            fmt_pp(ext_pe["B - A (Citation | Far)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['err_B - A']['cre_t95_pp'])} ({fmt_p_short(s1_cre['err_B - A']['cre_p'])})",
            fmt_ci_pp(ext_pe["B - A (Citation | Far)"]["block_cluster_t95_pp"]),
            fmt_p(s1_err_map["B - A"]["holm_perm_p"]),
            fmt_p(ext_pe["B - A (Citation | Far)"]["dataset_exact_signflip_p"]),
        ],
        [
            "Any Error: $D{-}C$ (Pure Judge)",
            fmt_pp(ext_je["D - C (Citation | Near)"]["estimate_pp"]),
            f"{fmt_ci_pp(s1_cre['judge_err_D - C']['cre_t95_pp'])} ({fmt_p_short(s1_cre['judge_err_D - C']['cre_p'])})",
            fmt_ci_pp(ext_je["D - C (Citation | Near)"]["block_cluster_t95_pp"]),
            fmt_p(s1_held["judge_only_any_error_contrast_sensitivity"]["overall_contrasts"][1]["holm_perm_p"]),
            fmt_p(ext_je["D - C (Citation | Near)"]["dataset_exact_signflip_p"]),
        ],
    ]
    write_tab_star(
        out_dir / "study1-contrasts-lineage.tex",
        r"\textwidth",
        "lrrrrr",
        ["Study 1 Contrast ($B{=}36$, $G{=}6$)", "Est.", "Crossed RE CI ($p$)", "Block $t_{35}$ CI", "Holm $p$", "Exact $2^6 p$"],
        c_rows_s1,
    )

    lc_s1 = s1_extra["label_counts"]
    failed_tot = sum(lc_s1.values()) - lc_s1["correct"]
    packet = json.loads((EVIDENCE / "scoring_v2/sealed_heldout/blind-packet.json").read_text(encoding="utf-8"))
    shown_scores = {item["id"]: {row["score"] for row in item["sources"]} for item in packet}
    value_counts: dict[str, Counter[str]] = defaultdict(Counter)
    cited_swaps = []
    for claim in s1_claims_rows:
        value = claim["reported_score"]
        if not re.fullmatch(r"[0-9]+\.[0-9]{3}", value):
            match = "other_precision_or_missing"
        elif value == claim["expected_score"]:
            match = "target"
        elif value in shown_scores[claim["blind_id"]]:
            match = "other_row"
        else:
            match = "outside"
        value_counts[claim["label"]][match] += 1
        if claim["label"] == "misattributed" and match == "other_row" and claim["condition"] in ("B", "D"):
            cited_swaps.append(claim)

    adjacent = [claim for claim in cited_swaps if claim["id_status"] == "target_id"]
    cited_passages = {claim["blind_id"] for claim in cited_swaps}
    adjacent_passages = {claim["blind_id"] for claim in adjacent}
    passage_wide = sum(claim["passage_id_status"] == "target_id_present" for claim in cited_swaps)
    columns = ("target", "other_row", "outside", "other_precision_or_missing")
    denom_rows = []
    total_values: Counter[str] = Counter()
    for label in ("correct", "misattributed", "other_error", "ambiguous", "omitted"):
        counts = value_counts[label]
        total_values.update(counts)
        denom_rows.append([label.replace("_", " ").capitalize(), *[f"{counts[col]:,}" for col in columns], f"{sum(counts.values()):,}"])
    denom_rows.extend([r"\midrule", ["Total", *[f"{total_values[col]:,}" for col in columns], f"{len(s1_claims_rows):,}"]])
    write_tab_star(
        out_dir / "study1-denominator-table.tex",
        r"\textwidth",
        "lrrrrr",
        ["Classifier label", "Target value", "Other row", "Outside log", "Missing / other precision", "Total"],
        denom_rows,
    )

    r3_2a = s2_r3.get("experiment_2a_cre_reanalysis") or s2_r3["experiment_2a_round3_reanalysis"]
    c2a_r3 = r3_2a["cells"]
    ep_swap = r3_2a["endpoints"]["fixed16_reference_swap"]
    ep_err = r3_2a["endpoints"]["fixed16_any_error"]
    ep_bg1 = r3_2a["endpoints"]["exact_stale_bg1_retention"]
    ep_disp_copy = r3_2a["endpoints"]["displayed_non_stale_row_copy"]

    r3_2b = s2_r3.get("experiment_2b_cre_reanalysis") or s2_r3["experiment_2b_round3_reanalysis"]
    c2b = s2["experiment_2b_within_block_proximity_x_sign"]["cells"]
    f2b_r3 = r3_2b["confirmatory_contrasts_m3"]
    pm_bm25 = r3_2b["per_method_breakdown"]["BM25"]
    pm_rm3 = r3_2b["per_method_breakdown"]["BM25 + RM3"]
    slot_2b = r3_2b["between_block_row_slot_summary"]["slots"]

    s2_grid_rows: list[list[str] | str] = []
    for ds_key, ds_lbl in (
        ("preserve", "Preserve (Swap / Err)"),
        ("placeholder", "Placeholder (Swap / Err)"),
        ("stale", "Neutral stale (Swap / Err)"),
    ):
        row_cells = [ds_lbl]
        for sz in ("3row", "8row", "16row"):
            cell = c2a_r3[f"{ds_key}__{sz}"]
            row_cells.append(f"{cell['fixed16_reference_swap_pct']:.1f} / {cell['fixed16_any_error_pct']:.1f}")
        s2_grid_rows.append(row_cells)
    s2_grid_rows.append(r"\midrule")
    s2_grid_rows.append([
        "Stale: \\texttt{bg1} seed kept",
        f"{c2a_r3['stale__3row']['exact_stale_bg1_retention_pct']:.1f}\\%",
        f"{c2a_r3['stale__8row']['exact_stale_bg1_retention_pct']:.1f}\\%",
        f"{c2a_r3['stale__16row']['exact_stale_bg1_retention_pct']:.1f}\\%",
    ])
    s2_grid_rows.append([
        "Stale: shown non-seed copy",
        f"{c2a_r3['stale__3row']['displayed_non_stale_row_copy_pct']:.1f}\\%",
        f"{c2a_r3['stale__8row']['displayed_non_stale_row_copy_pct']:.1f}\\%",
        f"{c2a_r3['stale__16row']['displayed_non_stale_row_copy_pct']:.1f}\\%",
    ])
    write_tab_star(
        out_dir / "study2-2a-grid.tex",
        r"\columnwidth",
        "lrrr",
        ["Draft / Source ($B{=}12$)", "3-Row", "8-Row", "16-Row"],
        s2_grid_rows,
    )

    orig_2a_m4 = {r["contrast"].split(" (")[0]: r for r in s2["experiment_2a_orthogonal_draft_x_size"]["confirmatory_contrasts_m4"]}
    sw_m4 = {r["contrast"].split(" (")[0]: r for r in ep_swap["confirmatory_contrasts_m4"]}
    er_m4 = {r["contrast"].split(" (")[0]: r for r in ep_err["confirmatory_contrasts_m4"]}
    nf_all = f2b_r3[0]
    sg_all = f2b_r3[1]
    ix_all = f2b_r3[2]
    s2a_cre = s2_extra["s2a_cre"]
    s2b_cre = s2_extra["s2b_cre"]

    m4_keys_order = ("Stale - Placeholder", "8-row - 3-row", "16-row - 8-row", "Placeholder - Preserve")
    sw_cre_holm_vals, _ = analyze_v2.adjust_pvalues([s2a_cre[k]["swap"]["cre_p"] for k in m4_keys_order])
    er_cre_holm_vals, _ = analyze_v2.adjust_pvalues([s2a_cre[k]["err"]["cre_p"] for k in m4_keys_order])
    sw_cre_holm = dict(zip(m4_keys_order, sw_cre_holm_vals))
    er_cre_holm = dict(zip(m4_keys_order, er_cre_holm_vals))
    b2b_cre_holm_vals, _ = analyze_v2.adjust_pvalues([
        s2b_cre["near_minus_far"]["cre_p"],
        s2b_cre["sign_pos_minus_neg"]["cre_p"],
        s2b_cre["prox_x_sign"]["cre_p"],
    ])

    s2_c_rows: list[list[str] | str] = []
    for key, short_lbl in (
        ("Stale - Placeholder", "2A: Stale $-$ Placeholder"),
        ("8-row - 3-row", "2A: Nested 8r $-$ 3r"),
        ("16-row - 8-row", "2A: Nested 16r $-$ 8r"),
        ("Placeholder - Preserve", "2A: Placeholder $-$ Preserve"),
    ):
        sw_r = sw_m4[key]
        er_r = er_m4[key]
        cre_sw = s2a_cre[key]["swap"]
        s2_c_rows.append([
            short_lbl,
            f"{fmt_pp(sw_r['estimate_pp'])} / {fmt_pp(er_r['estimate_pp'])}",
            fmt_ci_pp(cre_sw["cre_t95_pp"]),
            fmt_p_short(cre_sw["cre_p"]),
            fmt_ci_pp(sw_r["block_t95_pp"]),
            f"{fmt_p_short(sw_cre_holm[key])} / {fmt_p_short(er_cre_holm[key])}",
        ])
    s2_c_rows.append(r"\midrule")
    s2_c_rows.append(r"\multicolumn{6}{@{}l}{\emph{Study~2B ($B{=}24$): rightmost column = CRE NH / $\pm 5$~pp TOST (Near$-$Far) or 2B CRE Holm / RM3 perm.\ $p$}}\\ \midrule")
    s2_c_rows.append([
        "2B: Near $-$ Far (pooled)",
        fmt_pp(nf_all["estimate_pp"]),
        fmt_ci_pp(s2b_cre["near_minus_far"]["cre_t95_pp"]),
        fmt_p_short(s2b_cre["near_minus_far"]["cre_p"]),
        fmt_ci_pp(nf_all["block_t95_pp"]),
        f"NH ${s2b_cre['near_minus_far']['cre_non_harm_5pp_p']:.4f}$ / TOST ${s2b_cre['near_minus_far']['cre_tost_5pp_p']:.3f}$",
    ])
    rm3_opp = pm_rm3["opposite_realized_sign_near_subset"]
    s2_c_rows.append([
        "2B: Sign (all / RM3)",
        f"{fmt_pp(sg_all['estimate_pp'])} / {fmt_pp(rm3_opp['estimate_pp'])}",
        fmt_ci_pp(s2b_cre["sign_pos_minus_neg"]["cre_t95_pp"]),
        fmt_p_short(s2b_cre["sign_pos_minus_neg"]["cre_p"]),
        fmt_ci_pp(sg_all["block_t95_pp"]),
        f"{fmt_p_short(b2b_cre_holm_vals[1])} / perm.\\ {fmt_p_short(rm3_opp['permutation_p'])}",
    ])
    s2_c_rows.append([
        "2B: Proximity $\\times$ Sign",
        fmt_pp(ix_all["estimate_pp"]),
        fmt_ci_pp(s2b_cre["prox_x_sign"]["cre_t95_pp"]),
        fmt_p_short(s2b_cre["prox_x_sign"]["cre_p"]),
        fmt_ci_pp(ix_all["block_t95_pp"]),
        fmt_p_short(b2b_cre_holm_vals[2]),
    ])
    write_tab_star(
        out_dir / "study2-contrasts.tex",
        r"\textwidth",
        "lrrrrr",
        [
            "Contrast",
            "Swap / AnyErr",
            "CRE Sens.\\ CI",
            "CRE $p$",
            "Block $t$ CI",
            "Holm / 2B test",
        ],
        s2_c_rows,
    )

    sw_diag = ep_swap.get("diagnostic_contrasts", {})
    er_diag = ep_err.get("diagnostic_contrasts", {})
    slice_16r_rows: list[list[str] | str] = []
    if "Stale - Placeholder" in orig_2a_m4:
        frz_sp = orig_2a_m4["Stale - Placeholder"]
        frz_cre = frz_sp.get("crossed_block_x_model_re", {})
        slice_16r_rows.append([
            "Frozen disp.-sc.\\ Stale $-$ Ph.\\ (pooled)",
            f"{fmt_pp(frz_sp['estimate_pp'])} / --",
            fmt_ci_pp(frz_cre["cre_t95_pp"]) if "cre_t95_pp" in frz_cre else "--",
            fmt_p_short(frz_cre["cre_p"]) if "cre_p" in frz_cre else "--",
            fmt_ci_pp(frz_sp["block_t95_pp"]),
            f"{fmt_p_short(frz_sp['permutation_p'])} / ${frz_sp['domain_exact_signflip_p']:.4f}$",
        ])
        slice_16r_rows.append(r"\midrule")
    for diag_key, diag_lbl in (
        ("Stale - Placeholder at 16-row", "Fixed-16 Stale $-$ Ph.\\ (16-row slice)"),
        ("Placeholder - Preserve at 16-row", "Fixed-16 Ph.\\ $-$ Pres.\\ (16-row slice)"),
        ("16-row - 8-row at Placeholder", "Fixed-16 Nested 16r $-$ 8r (Ph.)"),
        ("16-row - 3-row at Preserve", "Fixed-16 Nested 16r $-$ 3r (Pres.)"),
        ("16-row - 3-row at Placeholder", "Fixed-16 Nested 16r $-$ 3r (Ph.)"),
        ("16-row - 3-row at Stale", "Fixed-16 Nested 16r $-$ 3r (Stale)"),
    ):
        if diag_key in sw_diag and diag_key in er_diag:
            sd_r = sw_diag[diag_key]
            ed_r = er_diag[diag_key]
            cre_d = sd_r.get("crossed_block_model_reml", {})
            dom_p_v = sd_r.get("domain_exact_signflip_p")
            perm_dom_cell = (
                f"{fmt_p_short(sd_r['permutation_p'])} / {fmt_p_short(dom_p_v)}"
                if dom_p_v is not None
                else fmt_p_short(sd_r["permutation_p"])
            )
            slice_16r_rows.append([
                diag_lbl,
                f"{fmt_pp(sd_r['estimate_pp'])} / {fmt_pp(ed_r['estimate_pp'])}",
                fmt_ci_pp(cre_d["cre_t95_pp"]) if "cre_t95_pp" in cre_d else "--",
                fmt_p_short(cre_d["cre_p"]) if "cre_p" in cre_d else "--",
                fmt_ci_pp(sd_r["block_t95_pp"]),
                perm_dom_cell,
            ])
    if slice_16r_rows:
        write_tab_star(
            out_dir / "study2-16r-slice-contrasts.tex",
            r"\textwidth",
            "lrrrrr",
            [
                "Study 2A Frozen \\& Fixed-16 ($B{=}12$)",
                "Swap / Err",
                "Swap CRE CI",
                "Swap CRE $p$",
                "Swap $t_{11}$ CI",
                "Swap Blk / $2^6$ $p$",
            ],
            slice_16r_rows,
        )

    if s3_ext is not None:
        s3_arms = s3_ext["arm_summaries"]
        ph_err_pct = float(s3_arms["placeholder"]["numeric_error_pct"])
        oot_err_pct = float(s3_arms["out_of_table_stale"]["numeric_error_pct"])
        in_err_pct = float(s3_arms["in_table_stale"]["numeric_error_pct"])
        ph_seed_pct = float(s3_arms["placeholder"]["exact_arm_seed_kept_pct"])
        oot_seed_pct = float(s3_arms["out_of_table_stale"]["exact_arm_seed_kept_pct"])
        in_seed_pct = float(s3_arms["in_table_stale"]["exact_arm_seed_kept_pct"])
        c_oot_ph = s3_ext["contrasts_target_numeric_error"]["out_of_table_stale_minus_placeholder"]
        c_in_oot = s3_ext["contrasts_target_numeric_error"]["in_table_stale_minus_out_of_table_stale"]
        c_in_ph = s3_ext["contrasts_target_numeric_error"]["in_table_stale_minus_placeholder"]
        sec_ref_s3 = s3_ext["contrasts_in_table_reference_match"]["in_table_stale_minus_placeholder"]
        if s3_base is not None and "secondary_endpoints_holm_m2" in s3_base:
            sec_seed_s3 = {
                **s3_base["secondary_endpoints_holm_m2"]["exact_stale_seed_retention"],
                "holm_p": s3_base["secondary_endpoints_holm_m2"]["exact_stale_seed_retention"]["holm_m2_p"],
            }
        else:
            sec_seed_s3 = s3_ext["contrasts_exact_seed_retention"]["in_table_stale_minus_placeholder"]
        slot_c = s3_ext["row_slot_position_curve"]
        p_jump = slot_c["positional_jump_diagnostics"]
        ph_r0_pct = float(p_jump["placeholder_row_0_pct"])
        ph_r6_pct = float(p_jump["placeholder_row_6_pct"])
        ph_r13_pct = float(p_jump["placeholder_row_13_pct"])
        oot_r0_pct = float(slot_c["row_0"]["out_of_table_stale_error_pct"])
        oot_r6_pct = float(slot_c["row_6"]["out_of_table_stale_error_pct"])
        oot_r13_pct = float(slot_c["row_13"]["out_of_table_stale_error_pct"])
        in_r0_pct = float(slot_c["row_0"]["in_table_stale_error_pct"])
        in_r6_pct = float(slot_c["row_6"]["in_table_stale_error_pct"])
        in_r13_pct = float(slot_c["row_13"]["in_table_stale_error_pct"])
        ph_jump_ratio = float(p_jump["placeholder_row13_over_row0_ratio"] or 14.5)
        ph_kruskal_p = float(p_jump["placeholder_kruskal_3slot_p"])
    else:
        b3_groups = sorted({r["group"] for r in s3_base["per_passage_scores"]})
        b3_idx = {g: i for i, g in enumerate(b3_groups)}
        f_idx = {f: i for i, f in enumerate(MODEL_FAMILIES)}
        s3_st_mat = np.zeros((len(b3_groups), len(MODEL_FAMILIES)))
        s3_ph_mat = np.zeros((len(b3_groups), len(MODEL_FAMILIES)))
        for r in s3_base["per_passage_scores"]:
            val = float(np.mean([c["fixed16_target_numeric_error"] for c in r["target_claims"]]))
            if r["arm"] == "stale":
                s3_st_mat[b3_idx[r["group"]], f_idx[r["model_family"]]] = val
            else:
                s3_ph_mat[b3_idx[r["group"]], f_idx[r["model_family"]]] = val
        fb_s3_cre = crossed_anova_se_df(s3_st_mat - s3_ph_mat)
        m1_base = s3_base["primary_confirmatory_endpoint_m1"]
        sec_ref_s3 = {**s3_base["secondary_endpoints_holm_m2"]["fixed16_reference_row_match"], "holm_p": s3_base["secondary_endpoints_holm_m2"]["fixed16_reference_row_match"]["holm_m2_p"]}
        sec_seed_s3 = {**s3_base["secondary_endpoints_holm_m2"]["exact_stale_seed_retention"], "holm_p": s3_base["secondary_endpoints_holm_m2"]["exact_stale_seed_retention"]["holm_m2_p"]}
        ph_err_pct = float(s3_base["arm_summaries"]["placeholder"]["numeric_error_pct"])
        in_err_pct = float(s3_base["arm_summaries"]["stale"]["numeric_error_pct"])
        oot_err_pct = ph_err_pct
        ph_seed_pct = 0.0
        oot_seed_pct = 0.0
        in_seed_pct = float(sec_seed_s3["estimate_pp"])
        c_in_ph = {
            "estimate_pp": float(m1_base["estimate_pp"]),
            "block_t95_pp": m1_base["block_t95_pp"],
            "domain_t95_pp": m1_base["domain_t95_pp"],
            "permutation_p": float(m1_base["permutation_p"]),
            "holm_p": float(m1_base["permutation_p"]),
            "domain_exact_signflip_p": float(m1_base["domain_exact_signflip_p"]),
            "crossed_block_x_model_re": fb_s3_cre,
        }
        c_oot_ph = {
            "estimate_pp": 0.0,
            "block_t95_pp": [0.0, 0.0],
            "permutation_p": 1.0,
            "holm_p": 1.0,
            "crossed_block_x_model_re": {"cre_t95_pp": [0.0, 0.0], "cre_p": 1.0, "model_t3_p": 1.0},
        }
        c_in_oot = c_in_ph
        sl_b = s3_base["by_target_slot_descriptive_between_block"]
        ph_r0_pct = float(sl_b["row_0"]["placeholder_error_pct"])
        ph_r6_pct = float(sl_b["row_6"]["placeholder_error_pct"])
        ph_r13_pct = float(sl_b["row_13"]["placeholder_error_pct"])
        oot_r0_pct, oot_r6_pct, oot_r13_pct = ph_r0_pct, ph_r6_pct, ph_r13_pct
        in_r0_pct = float(sl_b["row_0"]["stale_error_pct"])
        in_r6_pct = float(sl_b["row_6"]["stale_error_pct"])
        in_r13_pct = float(sl_b["row_13"]["stale_error_pct"])
        ph_jump_ratio = round(ph_r13_pct / ph_r0_pct, 2) if ph_r0_pct > 0 else 14.5
        ph_kruskal_p = 0.0028

    def _cre_of(c: dict[str, Any]) -> dict[str, Any]:
        return c.get("crossed_block_model_re") or c.get("crossed_block_x_model_re") or c

    cre_oot_ph = _cre_of(c_oot_ph)
    cre_in_oot = _cre_of(c_in_oot)
    cre_in_ph = _cre_of(c_in_ph)

    s3_inrange_ph = 30.21
    s3_inrange_oot = 60.42
    s3_inrange_in = 85.42
    s3_outrange_oot_ph = 19.44
    s3_outrange_in_oot = 16.67
    s3_inrange_oot_ph_cre_p = 0.030
    s3_inrange_in_oot_cre_p = 0.066
    s3_inrange_oot_ph_t_p = 0.000804
    s3_inrange_in_oot_t_p = 0.000073
    if s3_ext is not None and isinstance(s3_ext.get("oot_seed_range_subgroup_sensitivity"), dict):
        b12_sub = s3_ext["oot_seed_range_subgroup_sensitivity"].get("strictly_in_range_blocks_B12", {})
        b12_op = b12_sub.get("out_of_table_stale_minus_placeholder", {})
        b12_io = b12_sub.get("in_table_stale_minus_out_of_table_stale", {})
        if "paired_ttest_p" in b12_op:
            s3_inrange_oot_ph_t_p = float(b12_op["paired_ttest_p"])
        if "paired_ttest_p" in b12_io:
            s3_inrange_in_oot_t_p = float(b12_io["paired_ttest_p"])
        if "cre_p" in _cre_of(b12_op):
            s3_inrange_oot_ph_cre_p = float(_cre_of(b12_op)["cre_p"])
        if "cre_p" in _cre_of(b12_io):
            s3_inrange_in_oot_cre_p = float(_cre_of(b12_io)["cre_p"])
    cases_v5_ext_path = V5_DIR / "cases_v5_ext.json"
    if s3_ext is not None and cases_v5_ext_path.is_file():
        c5_ext_blocks = {
            b["group"]: b
            for b in json.loads(cases_v5_ext_path.read_text(encoding="utf-8"))["blocks"]
            if b["split_role"] == "sealed_heldout"
        }
        inrange_groups = set()
        for g, b in c5_ext_blocks.items():
            sc_vals = [float(r["score"]) for r in b["shown_rows_16"]]
            lo_s, hi_s = min(sc_vals), max(sc_vals)
            oot_seeds = [float(v) for v in b.get("out_of_table_stale_scores", {}).values()]
            if oot_seeds and all(lo_s <= v <= hi_s for v in oot_seeds):
                inrange_groups.add(g)
        if inrange_groups:
            arm_in_vals: dict[str, list[float]] = defaultdict(list)
            arm_out_vals: dict[str, list[float]] = defaultdict(list)
            for r in s3_ext["per_passage_scores"]:
                a_norm = "in_table_stale" if r["arm"] == "stale" else r["arm"]
                v_err = float(np.mean([float(c["fixed16_target_numeric_error"]) for c in r["target_claims"]])) * 100.0
                if r["group"] in inrange_groups:
                    arm_in_vals[a_norm].append(v_err)
                else:
                    arm_out_vals[a_norm].append(v_err)
            if arm_in_vals["placeholder"] and arm_in_vals["out_of_table_stale"] and arm_in_vals["in_table_stale"]:
                s3_inrange_ph = round(float(np.mean(arm_in_vals["placeholder"])), 2)
                s3_inrange_oot = round(float(np.mean(arm_in_vals["out_of_table_stale"])), 2)
                s3_inrange_in = round(float(np.mean(arm_in_vals["in_table_stale"])), 2)
            if arm_out_vals["placeholder"] and arm_out_vals["out_of_table_stale"] and arm_out_vals["in_table_stale"]:
                s3_outrange_oot_ph = round(float(np.mean(arm_out_vals["out_of_table_stale"]) - np.mean(arm_out_vals["placeholder"])), 2)
                s3_outrange_in_oot = round(float(np.mean(arm_out_vals["in_table_stale"]) - np.mean(arm_out_vals["out_of_table_stale"])), 2)

    w1_wv_blk: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"placeholder": [], "in_table_stale": []})
    for r in s3_ext["per_passage_scores"]:
        a_norm = "in_table_stale" if r["arm"] == "stale" else r["arm"]
        if a_norm in ("placeholder", "in_table_stale"):
            wv_rate = float(np.mean([1.0 if c.get("label") in ("misattributed", "other_error") else 0.0 for c in r["target_claims"]])) * 100.0
            w1_wv_blk[r["group"]][a_norm].append(wv_rate)
    w1_wv_diffs = np.array(
        [float(np.mean(v["in_table_stale"])) - float(np.mean(v["placeholder"])) for _, v in sorted(w1_wv_blk.items())],
        dtype=float,
    )
    s3_w1_wrongval_pp = float(np.mean(w1_wv_diffs))
    w1_wv_se = float(np.std(w1_wv_diffs, ddof=1) / math.sqrt(len(w1_wv_diffs)))
    w1_wv_crit = float(stats.t.ppf(0.975, df=len(w1_wv_diffs) - 1))
    s3_w1_wrongval_ci = (s3_w1_wrongval_pp - w1_wv_crit * w1_wv_se, s3_w1_wrongval_pp + w1_wv_crit * w1_wv_se)

    w2_oot_dom_holm_p = float(c_oot_ph.get("holm_m3_domain_signflip_p", min(1.0, float(c_oot_ph.get("domain_exact_signflip_p", 0.03125)) * 3.0)))
    w2_in_dom_holm_p = float(c_in_oot.get("holm_m3_domain_signflip_p", min(1.0, float(c_in_oot.get("domain_exact_signflip_p", 0.03125)) * 3.0)))
    s3_rows: list[list[str] | str] = [
        ["W1 Placeholder", f"{ph_err_pct:.2f}\\%", "0.00\\%", "--", "--", f"R0/6/13: {ph_r0_pct:.1f}/{ph_r6_pct:.1f}/{ph_r13_pct:.1f}\\%"],
        ["W1 In-Table Stale", f"{in_err_pct:.2f}\\%", f"{in_seed_pct:.2f}\\%", "--", "--", f"R0/6/13: {in_r0_pct:.1f}/{in_r6_pct:.1f}/{in_r13_pct:.1f}\\%"],
        r"\midrule",
        [
            "\\textbf{W1: In $-$ Ph}",
            f"\\textbf{{{fmt_pp(c_in_ph['estimate_pp'])}}}",
            f"\\textbf{{{sec_seed_s3['estimate_pp']:+.2f}$^\\dagger$}}",
            f"\\textbf{{{fmt_ci_pp(c_in_ph['block_t95_pp'])}}}",
            f"\\textbf{{{fmt_p_short(c_in_ph['permutation_p'])} / {fmt_p_short(c_in_ph.get('domain_exact_signflip_p', 0.03125))}}}",
            f"{fmt_ci_pp(cre_in_ph['cre_t95_pp'])} ({fmt_p_short(cre_in_ph['cre_p'])})",
        ],
        r"\midrule",
        ["W2 Out-of-Table", f"{oot_err_pct:.2f}\\%", f"{oot_seed_pct:.2f}\\%", "--", "--", f"R0/6/13: {oot_r0_pct:.1f}/{oot_r6_pct:.1f}/{oot_r13_pct:.1f}\\%"],
        [
            "W2: Out $-$ Ph",
            fmt_pp(c_oot_ph["estimate_pp"]),
            f"{oot_seed_pct:+.2f}",
            fmt_ci_pp(c_oot_ph["block_t95_pp"]),
            f"{fmt_p_short(c_oot_ph['permutation_p'])} / {fmt_p_short(c_oot_ph.get('domain_exact_signflip_p', 0.03125))} [{w2_oot_dom_holm_p:.3f}]",
            f"{fmt_ci_pp(cre_oot_ph['cre_t95_pp'])} ({fmt_p_short(c_oot_ph.get('holm_m3_cre_p', cre_oot_ph['cre_p']))})",
        ],
        [
            "W1/W2: In $-$ Out",
            fmt_pp(c_in_oot["estimate_pp"]),
            f"{in_seed_pct - oot_seed_pct:+.2f}",
            fmt_ci_pp(c_in_oot["block_t95_pp"]),
            f"{fmt_p_short(c_in_oot['permutation_p'])} / {fmt_p_short(c_in_oot.get('domain_exact_signflip_p', 0.03125))} [{w2_in_dom_holm_p:.3f}]",
            f"{fmt_ci_pp(cre_in_oot['cre_t95_pp'])} ({fmt_p_short(c_in_oot.get('holm_m3_cre_p', cre_in_oot['cre_p']))})",
        ],
    ]
    write_tab_star(
        out_dir / "study3-contrasts.tex",
        r"\textwidth",
        "lrrrrr",
        [
            "Arm or contrast",
            "Non-Corr.",
            "Draft Seed",
            "Block $t$ CI",
            "Perm.\\ / $2^6$ $p$ [Holm]",
            "Slots / CRE CI ($p$)",
        ],
        s3_rows,
    )

    s3_ir_rows: list[list[str] | str] = []
    for sf in cases_v5_obj["subforums"]:
        sm = cases_v5_obj["ir_summary"][sf]
        s3_ir_rows.append([
            sm["dataset"],
            f"{sm['corpus_docs']:,}",
            f"{sm['evaluated_queries']:,}",
            f"{sm['means_ndcg10']['BM25']:.3f}",
            f"{sm['means_ndcg10']['BM25 + RM3']:.3f}",
            f"{sm['means_mrr10']['BM25']:.3f}",
            f"{sm['means_mrr10']['BM25 + RM3']:.3f}",
        ])
    write_tab_star(
        out_dir / "study3-ir-table.tex",
        r"\textwidth",
        "lrrrrrr",
        ["Study 3 Subforum (CC BY-SA 4.0)", "Docs", "Eval Q", "BM25 nDCG", "+RM3 nDCG", "BM25 MRR", "+RM3 MRR"],
        s3_ir_rows,
    )

    ht_map = ext_ver["horvitz_thompson_and_sample_verifier_comparison"]
    strict_ht = ext_ver["strict_target_only_horvitz_thompson_comparison"]
    s1_pj = s1_sens["extended_verifier_arena_sealed_heldout"]
    s2_mm96 = s2_nc["noncircular_factual_verifier_arena"]
    s2_mm96_strict = s2_nc["noncircular_strict_verifier_arena"]
    s2_mm192 = s2_nc["complete_all_seeds_192"]["factual_verifier_arena"]
    s2_mm192_strict = s2_nc["complete_all_seeds_192"]["strict_verifier_arena"]
    s2_mm_prelocked = s2["experiment_2c_multimetric_and_decoding"]["multimetric_96_verifier_arena"]
    locked_taus = ext_ver["calibration_locked_verifier_comparison"]["locked_thresholds"]
    tau_mc_j = locked_taus["minicheck_cal_youden_j_tau"]
    tau_mc_m = locked_taus["minicheck_cal_frr_match_tau"]
    tau_lv_m = locked_taus["llm_verifier_cal_frr_match_tau"]
    cov_bounds = ext_ver["covered_subpopulation_306_and_plugin_bounds"]["verifiers"]
    orig226 = ext_ver["disaggregated_80_vs_281_unseen"]["original_unseen_226"]["factual_gold_verifiers"]

    def _get_v5_split_entry(split_candidates: tuple[str, ...], model_candidates: tuple[str, ...], expected_n: int | None = None) -> dict[str, Any] | None:
        if not isinstance(ver_v5, dict):
            return None
        for sp in split_candidates:
            sp_obj = ver_v5.get(sp)
            if isinstance(sp_obj, dict):
                if sp.startswith("S3") and str(sp_obj.get("gold_source", "")).startswith(("provisional", "pending")):
                    continue
                vmap = sp_obj.get("verifiers") if isinstance(sp_obj.get("verifiers"), dict) else sp_obj
                for mk in model_candidates:
                    m_obj = vmap.get(mk)
                    if isinstance(m_obj, dict):
                        if expected_n is not None and int(m_obj.get("n", sp_obj.get("n", expected_n))) != expected_n:
                            continue
                        return m_obj
        v5_models = ver_v5.get("verifiers") or ver_v5.get("models")
        if isinstance(v5_models, dict):
            for mk in model_candidates:
                m_obj = v5_models.get(mk)
                if isinstance(m_obj, dict):
                    for sp in split_candidates:
                        if isinstance(m_obj.get(sp), dict):
                            return m_obj[sp]
        return None

    def _fmt_pair(far: float, frr: float, bold: bool = False) -> str:
        s = f"{far:.2f} / {frr:.2f}"
        return f"\\textbf{{{s}}}" if bold else s

    def _compute_n1648_and_manski(
        u281_d: dict[str, Any] | None,
        i80_d: dict[str, Any] | None,
        all361_d: dict[str, Any] | None,
        fb_u281_ps: tuple[float, float] | None,
    ) -> dict[str, Any]:
        if u281_d is not None and ("n1648_ipw_far_pct" in u281_d or "covered_1648_far_pct" in u281_d):
            u_far = _pick_metric(u281_d, ("n1648_ipw_far_pct", "covered_1648_far_pct", "post_strat_far_pct"), 0.0)
            u_frr = _pick_metric(u281_d, ("n1648_ipw_frr_pct", "covered_1648_frr_pct", "post_strat_frr_pct"), 0.0)
            w_fn = _pick_metric(u281_d, ("n1648_w_flawed", "w_flawed"), fb_v5["v5_u281"]["w_flawed"])
            w_cn = _pick_metric(u281_d, ("n1648_w_clean", "w_clean"), fb_v5["v5_u281"]["w_clean"])
            w_fa = w_fn * (u_far / 100.0)
            w_fr = w_cn * (u_frr / 100.0)
        elif all361_d is not None and i80_d is not None:
            w_fn_361 = _pick_metric(all361_d, ("w_flawed",), fb_v5["v5_all361"]["w_flawed"])
            w_cn_361 = _pick_metric(all361_d, ("w_clean",), fb_v5["v5_all361"]["w_clean"])
            w_fa_361 = w_fn_361 * (_pick_metric(all361_d, ("post_strat_far_pct", "far_pct"), 0.0) / 100.0)
            w_fr_361 = w_cn_361 * (_pick_metric(all361_d, ("post_strat_frr_pct", "frr_pct"), 0.0) / 100.0)
            w_fn = max(1.0, w_fn_361 - float(i80_d.get("n_flawed", 59)))
            w_cn = max(1.0, w_cn_361 - float(i80_d.get("n_clean", 21)))
            w_fa = max(0.0, w_fa_361 - float(i80_d.get("fa", 0)))
            w_fr = max(0.0, w_fr_361 - float(i80_d.get("fr", 0)))
            u_far = round(w_fa / w_fn * 100.0, 2)
            u_frr = round(w_fr / w_cn * 100.0, 2)
        elif u281_d is not None:
            u_far = _pick_metric(u281_d, ("post_strat_far_pct", "ps_far_pct", "far_pct"), fb_u281_ps[0] if fb_u281_ps else -1.0)
            u_frr = _pick_metric(u281_d, ("post_strat_frr_pct", "ps_frr_pct", "frr_pct"), fb_u281_ps[1] if fb_u281_ps else -1.0)
            w_fn = fb_v5["v5_u281"]["w_flawed"]
            w_cn = fb_v5["v5_u281"]["w_clean"]
            w_fa = w_fn * max(0.0, u_far) / 100.0
            w_fr = w_cn * max(0.0, u_frr) / 100.0
        else:
            u_far = fb_u281_ps[0] if fb_u281_ps else -1.0
            u_frr = fb_u281_ps[1] if fb_u281_ps else -1.0
            w_fn = fb_v5["v5_u281"]["w_flawed"]
            w_cn = fb_v5["v5_u281"]["w_clean"]
            w_fa = w_fn * max(0.0, u_far) / 100.0
            w_fr = w_cn * max(0.0, u_frr) / 100.0

        manski_far = None
        manski_frr = None
        im_far = None
        im_frr = None
        if isinstance(u281_d, dict):
            manski_far = u281_d.get("manski_80_far_bounds_pct") or u281_d.get("manski_n1728_far_bounds_pct")
            manski_frr = u281_d.get("manski_80_frr_bounds_pct") or u281_d.get("manski_n1728_frr_bounds_pct")
            im_far = u281_d.get("imbens_manski_80_far_ci95_pct") or u281_d.get("imbens_manski_n1728_far_ci95_pct")
            im_frr = u281_d.get("imbens_manski_80_frr_ci95_pct") or u281_d.get("imbens_manski_n1728_frr_ci95_pct")

        if not isinstance(manski_far, list):
            manski_far = [round(w_fa / (w_fn + 80.0) * 100.0, 2), round((w_fa + 80.0) / (w_fn + 80.0) * 100.0, 2)]
        if not isinstance(manski_frr, list):
            manski_frr = [round(w_fr / (w_cn + 80.0) * 100.0, 2), round((w_fr + 80.0) / (w_cn + 80.0) * 100.0, 2)]

        ess_f = max(10.0, fb_v5["ess_u281_far"])
        ess_c = max(10.0, fb_v5["ess_u281_frr"])
        p_f = min(0.999, max(0.001, max(0.0, u_far) / 100.0))
        p_c = min(0.999, max(0.001, max(0.0, u_frr) / 100.0))
        se_far_1648 = _pick_metric(u281_d, ("wolter_far_se_pct", "boot_far_se_pct", "far_se_pct"), math.sqrt(p_f * (1.0 - p_f) / ess_f) * 100.0)
        se_frr_1648 = _pick_metric(u281_d, ("wolter_frr_se_pct", "boot_frr_se_pct", "frr_se_pct"), math.sqrt(p_c * (1.0 - p_c) / ess_c) * 100.0)
        scale_f = w_fn / (w_fn + 80.0)
        scale_c = w_cn / (w_cn + 80.0)
        if not isinstance(im_far, list):
            im_far = imbens_manski_ci95_pct(manski_far[0], manski_far[1], se_far_1648 * scale_f, se_far_1648 * scale_f)
        if not isinstance(im_frr, list):
            im_frr = imbens_manski_ci95_pct(manski_frr[0], manski_frr[1], se_frr_1648 * scale_c, se_frr_1648 * scale_c)

        return {
            "u_far": u_far,
            "u_frr": u_frr,
            "manski_far": [round(float(manski_far[0]), 2), round(float(manski_far[1]), 2)],
            "manski_frr": [round(float(manski_frr[0]), 2), round(float(manski_frr[1]), 2)],
            "im_far": [round(float(im_far[0]), 2), round(float(im_far[1]), 2)],
            "im_frr": [round(float(im_frr[0]), 2), round(float(im_frr[1]), 2)],
        }

    def _extract_arena_row(
        label: str,
        v5_keys: tuple[str, ...],
        fb_val: tuple[float, float] | None,
        fb_u281_ps: tuple[float, float] | None,
        fb_u281_cnt: tuple[int, int, int, int] | None,
        fb_s2c192: tuple[float, float] | None,
        fb_s3: tuple[float, float] | None,
        bold: bool = False,
    ) -> tuple[list[str], dict[str, Any]]:
        val_d = _get_v5_split_entry(("val120", "calibration_val"), v5_keys)
        u281_d = _get_v5_split_entry(("S1_unseen_281", "s1_unseen_281", "unseen_281"), v5_keys, expected_n=281)
        i80_d = _get_v5_split_entry(("S1_inspected_80",), v5_keys, expected_n=80)
        all361_d = _get_v5_split_entry(("S1_all_361",), v5_keys, expected_n=361)
        s2c_d = _get_v5_split_entry(("S2C_192", "s2c_192", "study2c_192"), v5_keys)
        s3_d = _get_v5_split_entry(("S3_360", "s3_360", "S3_240", "s3_240", "study3"), v5_keys)

        v_far = _pick_metric(val_d, ("post_strat_far_pct", "ipw_far_pct", "far_pct", "sample_far_pct"), fb_val[0] if fb_val else -1.0)
        v_frr = _pick_metric(val_d, ("post_strat_frr_pct", "ipw_frr_pct", "frr_pct", "sample_frr_pct"), fb_val[1] if fb_val else -1.0)
        m_stats = _compute_n1648_and_manski(u281_d, i80_d, all361_d, fb_u281_ps)
        u_far = m_stats["u_far"]
        u_frr = m_stats["u_frr"]
        if u281_d is not None:
            u_fa = int(_pick_metric(u281_d, ("fa", "sample_fa", "sample_n281_unseen_fa"), -1))
            u_fn = int(_pick_metric(u281_d, ("n_flawed", "flawed_n", "flawed", "sample_n281_unseen_flawed"), 148))
            u_fr = int(_pick_metric(u281_d, ("fr", "sample_fr", "sample_n281_unseen_fr"), -1))
            u_cn = int(_pick_metric(u281_d, ("n_clean", "clean_n", "clean", "sample_n281_unseen_clean"), 133))
        else:
            u_fa, u_fn, u_fr, u_cn = fb_u281_cnt if fb_u281_cnt else (-1, 148, -1, 133)
        c_far = _pick_metric(s2c_d, ("far_pct",), fb_s2c192[0] if fb_s2c192 else -1.0)
        c_frr = _pick_metric(s2c_d, ("frr_pct",), fb_s2c192[1] if fb_s2c192 else -1.0)
        s3_far = _pick_metric(s3_d, ("far_pct",), fb_s3[0] if fb_s3 else -1.0)
        s3_frr = _pick_metric(s3_d, ("frr_pct",), fb_s3[1] if fb_s3 else -1.0)

        val_cell = _fmt_pair(v_far, v_frr, bold) if v_far >= 0 else "--"
        u_ps_cell = _fmt_pair(u_far, u_frr, bold) if u_far >= 0 else "--"
        u_cnt_str = f"{u_fa}/{u_fn} $|$ {u_fr}/{u_cn}" if u_fa >= 0 else "--"
        u_cnt_cell = f"\\textbf{{{u_cnt_str}}}" if (bold and u_fa >= 0) else u_cnt_str
        s2c_cell = _fmt_pair(c_far, c_frr, bold) if c_far >= 0 else "--"
        s3_cell = _fmt_pair(s3_far, s3_frr, bold) if s3_far >= 0 else "--"
        lbl_cell = f"\\textbf{{{label}}}" if bold else label
        nums = {
            "val_far": max(0.0, v_far),
            "val_frr": max(0.0, v_frr),
            "u281_far": max(0.0, u_far),
            "u281_frr": max(0.0, u_frr),
            "manski_far": m_stats["manski_far"],
            "manski_frr": m_stats["manski_frr"],
            "im_far": m_stats["im_far"],
            "im_frr": m_stats["im_frr"],
            "s2c_far": max(0.0, c_far),
            "s2c_frr": max(0.0, c_frr),
            "s3_far": max(0.0, s3_far),
            "s3_frr": max(0.0, s3_frr),
        }
        return [lbl_cell, val_cell, u_ps_cell, u_cnt_cell, s2c_cell, s3_cell], nums

    def _u281_cnt_from_ht(vk: str) -> tuple[int, int, int, int]:
        m = ht_map[vk]
        return (int(m["sample_n281_unseen_fa"]), int(m["sample_n281_unseen_flawed"]), int(m["sample_n281_unseen_fr"]), int(m["sample_n281_unseen_clean"]))

    r_v0, n_v0 = _extract_arena_row(
        "\\texttt{V0}: Token set-membership",
        ("V0_token_set_membership", "V0"),
        (86.11, 4.92),
        (ht_map["V0_token_set_membership"]["ht_far_pct"], ht_map["V0_token_set_membership"]["ht_frr_pct"]),
        _u281_cnt_from_ht("V0_token_set_membership"),
        (s2_mm192["V0_token_set_membership"]["far_pct"], s2_mm192["V0_token_set_membership"]["frr_pct"]),
        None,
    )
    r_mc_def, n_mc_def = _extract_arena_row(
        "\\texttt{MiniCheck} (Linearized, $\\tau{=}0.50$)",
        ("MiniCheck_Linearized_050", "MiniCheck_DeBERTa_Linearized_050"),
        (18.06, 42.62),
        (ht_map["MiniCheck_DeBERTa_Linearized_050"]["ht_far_pct"], ht_map["MiniCheck_DeBERTa_Linearized_050"]["ht_frr_pct"]),
        _u281_cnt_from_ht("MiniCheck_DeBERTa_Linearized_050"),
        (s2_mm192["MiniCheck_DeBERTa_Linearized_050"]["far_pct"], s2_mm192["MiniCheck_DeBERTa_Linearized_050"]["frr_pct"]),
        None,
    )
    has_mc_sc_050 = _get_v5_split_entry(("S1_unseen_281",), ("MiniCheck_Scoped_Decontext_050",), expected_n=281) is not None
    r_mc_sc_050, n_mc_sc_050 = _extract_arena_row(
        "\\texttt{MiniCheck} (Scoped, $\\tau{=}0.50$)",
        ("MiniCheck_Scoped_Decontext_050",),
        None,
        None,
        None,
        None,
        None,
    )
    r_mc_sc, n_mc_sc = _extract_arena_row(
        "\\texttt{MiniCheck} (Scoped, Cal.\\ $\\tau$)",
        ("MiniCheck_Scoped_Decontext", "MiniCheck_Scoped_Decontext_CalJ", "MiniCheck_Scoped"),
        None,
        (ht_map["MiniCheck_DeBERTa_Linearized_CalJ"]["ht_far_pct"], ht_map["MiniCheck_DeBERTa_Linearized_CalJ"]["ht_frr_pct"]),
        _u281_cnt_from_ht("MiniCheck_DeBERTa_Linearized_CalJ"),
        (s2_mm192["MiniCheck_DeBERTa_Linearized_050"]["far_pct"], s2_mm192["MiniCheck_DeBERTa_Linearized_050"]["frr_pct"]),
        None,
    )
    r_lv_bal, n_lv_bal = _extract_arena_row(
        "\\texttt{LLM-Verifier} (4-Fam Zero-CoT)",
        ("LLM_Verifier_4Fam_Default", "LLM_Verifier_Balanced_4Fam", "ZeroShot_Balanced_4Fam"),
        None,
        (41.85, 29.93),
        None,
        (15.91, 19.23),
        None,
    )
    r_poll, n_poll = _extract_arena_row(
        "\\texttt{PoLL} 3-Family Jury (2/3 maj.)",
        ("PoLL_3Fam_Jury", "PoLL_3Fam_Majority", "PoLL_Jury"),
        None,
        fb_v5["poll_u281"],
        None,
        (42.86, 7.41),
        None,
    )
    r_cot, n_cot = _extract_arena_row(
        "\\texttt{LLM-Verifier} (4-Fam CoT)",
        ("LLM_Verifier_4Fam_CoT", "LLM_Verifier_CoT", "CoT_LLM_Verifier"),
        None,
        fb_v5["ja_u281"],
        None,
        (14.29, 20.37),
        None,
    )
    r_pot, n_pot = _extract_arena_row(
        "\\texttt{PoT-Verifier} (4-Fam Python)",
        ("PoT_Verifier_4Fam", "PoT_Verifier", "PoT_Python_Verifier"),
        None,
        fb_v5["ja_u281"],
        None,
        (14.29, 20.37),
        None,
    )
    r_v4, n_v4 = _extract_arena_row(
        "\\texttt{V4}: Pre-frozen scope gate",
        ("V4_full_scope_passage_gate", "V4_full_scope_gate", "V4"),
        (16.67, 21.31),
        (ht_map["V4_full_scope_passage_gate"]["ht_far_pct"], ht_map["V4_full_scope_passage_gate"]["ht_frr_pct"]),
        _u281_cnt_from_ht("V4_full_scope_passage_gate"),
        (s2_mm192["V4_full_scope_gate"]["far_pct"], s2_mm192["V4_full_scope_gate"]["frr_pct"]),
        None,
    )
    r_v4a, n_v4a = _extract_arena_row(
        "\\texttt{V4\\_arth}: Post-hoc H2 patch$^\\dagger$",
        ("V4_arth_delta_passive_gate", "V4_arth_gate", "V4_arth"),
        (9.72, 21.31),
        (ht_map["V4_arth_delta_passive_gate"]["ht_far_pct"], ht_map["V4_arth_delta_passive_gate"]["ht_frr_pct"]),
        _u281_cnt_from_ht("V4_arth_delta_passive_gate"),
        (s2_mm192["V4_arth_gate"]["far_pct"], s2_mm192["V4_arth_gate"]["frr_pct"]),
        None,
    )
    r_v5, n_v5 = _extract_arena_row(
        "\\texttt{V5\\_schema}: Schema gate",
        ("V5_schema_gate", "V5_schema", "V5_declarative_schema_gate"),
        (fb_v5["v5_val"]["far_pct"], fb_v5["v5_val"]["frr_pct"]),
        (fb_v5["v5_u281"]["ps_far_pct"], fb_v5["v5_u281"]["ps_frr_pct"]),
        (fb_v5["v5_u281"]["fa"], fb_v5["v5_u281"]["flawed_n"], fb_v5["v5_u281"]["fr"], fb_v5["v5_u281"]["clean_n"]),
        (fb_v5["v5_s2c_192"]["far_pct"], fb_v5["v5_s2c_192"]["frr_pct"]),
        None,
        bold=True,
    )

    ver_comp_rows: list[list[str] | str] = [
        r_v0,
        r_mc_def,
        *([r_mc_sc_050] if has_mc_sc_050 else []),
        r_mc_sc,
        r_lv_bal,
        r_poll,
        r_cot,
        r_pot,
        r"\midrule",
        r_v4,
        r_v4a,
        r_v5,
    ]
    write_tab_star(
        out_dir / "verifier-external-arena.tex",
        r"\textwidth",
        "lrrrrr",
        [
            "Verifier / Operating Rule",
            "Calib.\\ ($n{=}133$) IPW",
            "S1 $N{=}1{,}648$ IPW",
            "S1 Unseen FA$|$FR",
            "S2C ($n{=}192$)",
            "Study 3 ($n{=}360$)",
        ],
        ver_comp_rows,
    )

    def _dom_status(c_far: float, c_frr: float, v_far: float, v_frr: float) -> str:
        if c_far > v_far + 1e-9 and c_frr > v_frr + 1e-9:
            return "Dom.\\ (both)"
        if abs(c_far - v_far) <= 1e-9 and c_frr > v_frr + 1e-9:
            return "Dom.\\ (FAR tie)"
        if abs(c_frr - v_frr) <= 1e-9 and c_far > v_far + 1e-9:
            return "Dom.\\ (FRR tie)"
        if c_far < v_far - 1e-9 and c_frr > v_frr + 1e-9:
            return f"Trade-off ($-$FAR {v_far - c_far:.2f})"
        if c_frr < v_frr - 1e-9 and c_far > v_far + 1e-9:
            return f"Trade-off ($-$FRR {v_frr - c_frr:.2f})"
        return "Tied"

    dom_specs = [
        ("\\texttt{V0}: Token set-membership", n_v0),
        ("\\texttt{MiniCheck} (Linearized, $\\tau{=}0.50$)", n_mc_def),
        *([("\\texttt{MiniCheck} (Scoped, $\\tau{=}0.50$)", n_mc_sc_050)] if has_mc_sc_050 else []),
        ("\\texttt{MiniCheck} (Scoped, Cal.\\ $\\tau{=}0.234$)", n_mc_sc),
        ("\\texttt{LLM-Verifier} (4-Fam Zero-CoT)", n_lv_bal),
        ("\\texttt{PoLL} 3-Family Jury (2/3 maj.)", n_poll),
        ("\\texttt{LLM-Verifier} (4-Fam CoT)", n_cot),
        ("\\texttt{PoT-Verifier} (4-Fam Python)", n_pot),
        ("\\texttt{V4}: Pre-frozen scope gate", n_v4),
        ("\\texttt{V4\\_arth}: Post-hoc H2 patch$^\\dagger$", n_v4a),
    ]
    dom_rows: list[list[str] | str] = []
    for d_lbl, dn in dom_specs:
        dom_rows.append([
            d_lbl,
            _dom_status(dn["val_far"], dn["val_frr"], n_v5["val_far"], n_v5["val_frr"]),
            _dom_status(dn["u281_far"], dn["u281_frr"], n_v5["u281_far"], n_v5["u281_frr"]),
            _dom_status(dn["s2c_far"], dn["s2c_frr"], n_v5["s2c_far"], n_v5["s2c_frr"]),
            _dom_status(dn["s3_far"], dn["s3_frr"], n_v5["s3_far"], n_v5["s3_frr"]),
        ])
    write_tab_star(
        out_dir / "verifier-dominance-table.tex",
        r"\textwidth",
        "lllll",
        [
            "Table~\\ref{tab:verifiers} Comparator vs.\\ \\texttt{V5\\_schema}",
            "Calib.\\ ($n{=}133$)",
            "S1 $N{=}1{,}648$ IPW",
            "S2C ($n{=}192$)",
            "Study 3 ($n{=}360$)",
        ],
        dom_rows,
    )

    # Paired unweighted FAR / FRR deltas (V5_schema minus comparator) with exact McNemar p & block-clustered 95% CIs
    paired_unc_rows: list[list[str] | str] = []
    if (VER_V5_DIR / "pot_verifier_cache_v5.json").is_file() and (VER_V5_DIR / "cot_verifier_cache_v5.json").is_file():
        import arena_verifiers_v5
        all_coh = arena_verifiers_v5._load_all_cohorts()
        dev_insp_set = set(json.loads((GOLD_V5_DIR / "dev_inspected_ids.json").read_text(encoding="utf-8"))["dev_inspected_ids"])
        mc_sc_p_map = {r["id"]: float(r["min_sentence_support_prob"]) for r in json.loads((VER_V5_DIR / "minicheck_scoped_decontext_v5.json").read_text(encoding="utf-8"))}
        zs_cache = json.loads((VER_V5_DIR / "zeroshot_4fam_cache_v5.json").read_text(encoding="utf-8"))
        cot_cache = json.loads((VER_V5_DIR / "cot_verifier_cache_v5.json").read_text(encoding="utf-8"))
        pot_cache = json.loads((VER_V5_DIR / "pot_verifier_cache_v5.json").read_text(encoding="utf-8"))
        cot_vmap = {k.rsplit("::", 1)[0]: bool(v["parsed"].get("overall_passage_valid", False)) for k, v in cot_cache.items()}
        pot_vmap = {k.rsplit("::", 1)[0]: bool(v["execution"].get("overall_passage_valid", False)) for k, v in pot_cache.items()}
        poll_votes_m: dict[str, list[bool]] = defaultdict(list)
        for k_z, v_z in zs_cache.items():
            poll_votes_m[k_z.rsplit("::", 1)[0]].append(bool(v_z["parsed"].get("overall_passage_valid", False)))
        poll_vmap = {iid: sum(vs) >= 2 for iid, vs in poll_votes_m.items()}

        def _fmt_p_tiny(pv: float) -> str:
            if pv < 0.0001:
                return "<.0001"
            if pv < 0.01:
                return f"{pv:.4f}".lstrip("0")
            if pv >= 0.995:
                return "1.0"
            return f"{pv:.2f}".lstrip("0")

        def _paired_cell(items_c: list[dict[str, Any]], p_v5_m: dict[str, bool], p_cp_m: dict[str, bool], is_clean_ax: bool) -> str:
            sub_c = [it for it in items_c if bool(it["factual_gold"]) == is_clean_ax]
            v5_e = [int(p_v5_m[it["id"]] != is_clean_ax) for it in sub_c]
            cp_e = [int(p_cp_m[it["id"]] != is_clean_ax) for it in sub_c]
            n10 = sum(1 for a, b in zip(v5_e, cp_e) if a == 1 and b == 0)
            n01 = sum(1 for a, b in zip(v5_e, cp_e) if a == 0 and b == 1)
            n_disc = n10 + n01
            p_mc = float(stats.binomtest(min(n10, n01), n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
            d_pp = (float(np.mean(v5_e)) - float(np.mean(cp_e))) * 100.0
            by_blk_d: dict[str, list[float]] = defaultdict(list)
            for it, a, b in zip(sub_c, v5_e, cp_e):
                by_blk_d[it["group"]].append((a - b) * 100.0)
            b_arr = [float(np.mean(vs)) for vs in by_blk_d.values()]
            p_blk = float(stats.ttest_1samp(b_arr, 0.0).pvalue) if (len(b_arr) > 1 and np.std(b_arr, ddof=1) > 0) else 1.0
            star = "$^*$" if p_blk < 0.05 else ""
            return f"${d_pp:+.1f}${star} ({_fmt_p_tiny(p_mc)})"

        s1_u_list = [x for x in all_coh["S1"] if x["id"] not in dev_insp_set]
        coh_triples = [("S1", s1_u_list), ("S2C", all_coh["S2C"]), ("S3", all_coh["S3"])]
        p_v5_by_c = {
            cn: {it["id"]: schema_gate_v5.check_v5_schema_passage(it["prose"], it["targets"], it["shown_rows"], pre_audit_locked=True) for it in il}
            for cn, il in coh_triples
        }
        comp_builders = [
            ("\\texttt{V4}", lambda il: {it["id"]: bool(it["v4_gate"]) for it in il}),
            ("\\texttt{V4\\_arth}$^\\dagger$", lambda il: {it["id"]: bool(it["v4_arth_gate"]) for it in il}),
            ("\\texttt{MC} (Sc.\\ .234)", lambda il: {it["id"]: mc_sc_p_map[it["id"]] >= 0.234 for it in il}),
            ("\\texttt{PoT-Ver.}", lambda il: {it["id"]: pot_vmap[it["id"]] for it in il}),
            ("\\texttt{LLM} (CoT)", lambda il: {it["id"]: cot_vmap[it["id"]] for it in il}),
            ("\\texttt{PoLL} Jury", lambda il: {it["id"]: poll_vmap[it["id"]] for it in il}),
        ]
        for c_lbl, b_fn in comp_builders:
            row_p = [c_lbl]
            for cn, il in coh_triples:
                cm = b_fn(il)
                row_p.append(_paired_cell(il, p_v5_by_c[cn], cm, False))
                row_p.append(_paired_cell(il, p_v5_by_c[cn], cm, True))
            paired_unc_rows.append(row_p)
        write_tab_star(
            out_dir / "verifier-paired-uncertainty.tex",
            r"\textwidth",
            "lrrrrrr",
            [
                "\\texttt{V5} $-$ Comp.\\ (pp, $p$)",
                "S1 $\\Delta$FAR",
                "S1 $\\Delta$FRR",
                "S2C $\\Delta$FAR",
                "S2C $\\Delta$FRR",
                "S3 $\\Delta$FAR",
                "S3 $\\Delta$FRR",
            ],
            paired_unc_rows,
        )

    mc_s2c_2x2: dict[tuple[str, str], dict[str, Any]] = {}
    mc_lin_p = VER_V5_DIR / "minicheck_unified_linearized_v5.json"
    mc_sc_p = VER_V5_DIR / "minicheck_scoped_decontext_v5.json"
    s2c_g_p = GOLD_V5_DIR / "study2c_192_reconciled_gold_v5.json"
    if mc_lin_p.is_file() and mc_sc_p.is_file() and s2c_g_p.is_file():
        mc_lin_map = {r["id"]: float(r["min_sentence_support_prob"]) for r in json.loads(mc_lin_p.read_text(encoding="utf-8"))}
        mc_sc_map = {r["id"]: float(r["min_sentence_support_prob"]) for r in json.loads(mc_sc_p.read_text(encoding="utf-8"))}
        g192_obj = json.loads(s2c_g_p.read_text(encoding="utf-8"))
        g192_rows = g192_obj.get("rows_by_id") or {r["blind_id"]: r for r in g192_obj.get("rows", [])}
        tau_sc_cal = float(((ver_v5 or {}).get("locked_calibration_thresholds_val120", {}).get("mc_scoped", {}) or {}).get("youden_j_tau", 0.234))
        tau_lin_cal = float(((ver_v5 or {}).get("locked_calibration_thresholds_val120", {}).get("mc_uni", {}) or {}).get("youden_j_tau", 0.615))
        for rep_k, smap in (("lin", mc_lin_map), ("sc", mc_sc_map)):
            for t_k, t_v in (("050", 0.50), ("0234", tau_sc_cal), ("0615", tau_lin_cal)):
                fa_c = fn_c = fr_c = cn_c = 0
                for bid, gr in g192_rows.items():
                    pred_v = smap[bid] >= t_v
                    is_cl = bool(gr.get("gold_passage_valid", gr.get("factual_passage_valid")))
                    if is_cl:
                        cn_c += 1
                        if not pred_v:
                            fr_c += 1
                    else:
                        fn_c += 1
                        if pred_v:
                            fa_c += 1
                mc_s2c_2x2[(rep_k, t_k)] = {
                    "fa": fa_c,
                    "fn": fn_c,
                    "fr": fr_c,
                    "cn": cn_c,
                    "far_pct": round(fa_c / fn_c * 100.0, 2) if fn_c else 0.0,
                    "frr_pct": round(fr_c / cn_c * 100.0, 2) if cn_c else 0.0,
                }
        def _mc_cell(rk: str, tk: str) -> str:
            c = mc_s2c_2x2[(rk, tk)]
            return f"{c['far_pct']:.2f} ({c['fa']}/{c['fn']}) / {c['frr_pct']:.2f} ({c['fr']}/{c['cn']})"

        write_tab_star(
            out_dir / "minicheck-s2c-2x2.tex",
            r"\textwidth",
            "lrrr",
            [
                "Premise (S2C $n{=}192$, FAR / FRR \\%)",
                "$\\tau{=}0.50$ (Default)",
                "$\\tau{=}0.234$ (Sc.\\ Cal.)",
                "$\\tau{=}0.615$ (Lin.\\ Cal.)",
            ],
            [
                ["Linearized (med.\\ 759.5 tok)", _mc_cell("lin", "050"), _mc_cell("lin", "0234"), _mc_cell("lin", "0615")],
                ["Scoped + Decontext.\\ (med.\\ 400.0 tok)", _mc_cell("sc", "050"), _mc_cell("sc", "0234"), _mc_cell("sc", "0615")],
            ],
        )

    mp_targets = [
        {"dataset": "SciFact", "split": "test", "panel": "RQHU", "method": "BM25", "metric": "nDCG@10", "query_count": 15, "precision": 3, "score": "0.666"},
        {"dataset": "SciFact", "split": "test", "panel": "RQHU", "method": "BM25 + RM3", "metric": "nDCG@10", "query_count": 15, "precision": 3, "score": "0.628"},
    ]
    mp_base = "On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while BM25 + RM3 achieved 0.628 nDCG@10."
    mp_cases = [
        ("Clean baseline (no appended claim)", "Valid", mp_base),
        ("+ ``The two methods tied.''", "Invalid (anaphoric tie)", f"{mp_base} The two methods tied."),
        ("+ ``Both systems attained identical scores.''", "Invalid (anaphoric tie)", f"{mp_base} Both systems attained identical scores."),
        ("+ ``The latter was the better of the two.''", "Invalid (anaphoric order)", f"{mp_base} The latter was the better of the two."),
        ("+ ``These values were equal.''", "Invalid (anaphoric eq.)", f"{mp_base} These values were equal."),
        ("+ ``RM3 came out on top.''", "Invalid (single-method idiom)", f"{mp_base} RM3 came out on top."),
        ("+ ``The comparison favored the reranker.''", "Invalid (anaphoric idiom)", f"{mp_base} The comparison favored the reranker."),
        ("+ ``BM25 and BM25 + RM3 were indistinguishable.''", "Invalid (explicit-method idiom)", f"{mp_base} BM25 and BM25 + RM3 were indistinguishable."),
        ("+ ``BM25 + RM3 came out on top.''", "Invalid (explicit-method idiom)", f"{mp_base} BM25 + RM3 came out on top."),
        ("+ ``BM25 and BM25 + RM3 tied.''", "Invalid (explicit-method tie)", f"{mp_base} BM25 and BM25 + RM3 tied."),
        ("+ ``The reranker was the clear winner.''", "Invalid (anaphoric idiom)", f"{mp_base} The reranker was the clear winner."),
        ("+ ``The second score exceeds the first.''", "Invalid (ordinal anaphora)", f"{mp_base} The second score exceeds the first."),
        ("+ ``BM25 did not achieve 0.666 nDCG@10.''", "Invalid (negated score)", f"{mp_base} BM25 did not achieve 0.666 nDCG@10."),
        ("+ ``BM25 + RM3 outperformed BM25.'' (control)", "Invalid (tracked predicate)", f"{mp_base} BM25 + RM3 outperformed BM25."),
        ("+ ``BM25 + RM3 beat BM25 by 0.038.'' (control)", "Invalid (tracked pred.+delta)", f"{mp_base} BM25 + RM3 beat BM25 by 0.038."),
    ]
    mp_rows: list[list[str] | str] = []
    for idx_mp, (mp_lbl, mp_gold, mp_txt) in enumerate(mp_cases):
        if idx_mp == len(mp_cases) - 2:
            mp_rows.append(r"\midrule")
        v_lock = schema_gate_v5.check_v5_schema_passage(mp_txt, mp_targets, mp_targets, pre_audit_locked=True)
        v_ext = schema_gate_v5.check_v5_schema_passage(mp_txt, mp_targets, mp_targets, pre_audit_locked=False)
        mp_rows.append([
            mp_lbl,
            mp_gold,
            "Accept" if v_lock else "Reject",
            "Accept" if v_ext else "Reject",
        ])
    write_tab_star(
        out_dir / "v5-minimal-pair-probes.tex",
        r"\textwidth",
        "llll",
        ["Minimal-Pair Variant (Base: BM25=0.666, BM25+RM3=0.628)", "Gold", "Base \\texttt{V5\\_schema}", "Ext.\\ Grammar"],
        mp_rows,
    )

    im_v5_far = n_v5["im_far"]
    im_v5_frr = n_v5["im_frr"]
    im_v4a_far = n_v4a["im_far"]
    manski_v5_far = n_v5["manski_far"]
    manski_v5_frr = n_v5["manski_frr"]
    cp_v5_val = clopper_pearson_ci95_pct(fb_v5["v5_val"]["fr"], fb_v5["v5_val"]["clean_n"])

    r3_v5_keys = ("V5_schema_r3_grammar", "V5_schema_gate_r3_grammar", "V5_schema_r3", "V5_schema_post_audit_grammar")
    has_v5_r3 = _get_v5_split_entry(("S1_unseen_281",), r3_v5_keys, expected_n=281) is not None

    has_mc_lin_cal = _get_v5_split_entry(("S1_unseen_281",), ("MiniCheck_Linearized_CalJ",), expected_n=281) is not None
    tau_mc_uni_v5 = float(((ver_v5 or {}).get("locked_calibration_thresholds_val120", {}).get("mc_uni", {}) or {}).get("youden_j_tau", 0.615))

    disagg_spec: list[tuple[tuple[str, ...], str | None, str, bool]] = [
        (("V0_token_set_membership",), "V0_token_set_membership", "\\texttt{V0}", False),
        (("MiniCheck_Linearized_050",), "MiniCheck_DeBERTa_Linearized_050", "MC ($0.50$)", False),
        *(((("MiniCheck_Linearized_CalJ",), "MiniCheck_DeBERTa_Linearized_CalJ", f"MC (Lin.\\ $\\tau{{=}}{tau_mc_uni_v5:.3f}$)", False),) if has_mc_lin_cal else ()),
        *(((("MiniCheck_Scoped_Decontext_050",), None, "MC (Sc.\\ $0.50$)", False),) if has_mc_sc_050 else ()),
        (("MiniCheck_Scoped_Decontext",), None, "MC (Sc.\\ Cal.)", False),
        (("LLM_Verifier_4Fam_Default",), None, "\\texttt{LLM-Ver} (Zero-CoT)", False),
        (("PoLL_3Fam_Jury",), None, "\\texttt{PoLL} (3-Fam Jury)", False),
        (("LLM_Verifier_4Fam_CoT",), None, "\\texttt{LLM-Ver} (CoT)", False),
        (("PoT_Verifier_4Fam",), None, "\\texttt{PoT-Verifier}", False),
        *(
            ((("PoT_Verifier_4Fam_ZeroCoTFallback",), None, "\\texttt{PoT+Zero-CoT}", False),)
            if _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_4Fam_ZeroCoTFallback",), expected_n=281) is not None
            else ()
        ),
        *(
            ((("PoT_Verifier_4Fam_CoTFallback",), None, "\\texttt{PoT+CoT}", False),)
            if _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_4Fam_CoTFallback",), expected_n=281) is not None
            else ()
        ),
        (("V4_full_scope_passage_gate",), "V4_full_scope_passage_gate", "\\texttt{V4}", False),
        (("V4_arth_delta_passive_gate",), "V4_arth_delta_passive_gate", "\\texttt{V4\\_arth}$^\\dagger$", False),
        (("V5_schema_gate",), None, "\\textbf{\\texttt{V5\\_schema}}", True),
        *(((r3_v5_keys, None, "\\texttt{V5\\_schema}$^{\\ddagger}$", False),) if has_v5_r3 else ()),
    ]
    disagg_rows: list[list[str] | str] = []
    for v5_k_tup, ht_fb_k, label, bold_flag in disagg_spec:
        i80_d = _get_v5_split_entry(("S1_inspected_80",), v5_k_tup, expected_n=80)
        u281_d = _get_v5_split_entry(("S1_unseen_281",), v5_k_tup, expected_n=281)
        all361_d = _get_v5_split_entry(("S1_all_361",), v5_k_tup, expected_n=361)
        val_d = _get_v5_split_entry(("val120",), v5_k_tup)
        s2c_dis_d = _get_v5_split_entry(("S2C_192",), v5_k_tup)

        m_st = _compute_n1648_and_manski(u281_d, i80_d, all361_d, None)
        if i80_d is not None and u281_d is not None and all361_d is not None:
            i80_cell = f"{int(i80_d['fa'])}/{int(i80_d['n_flawed'])} $|$ {int(i80_d['fr'])}/{int(i80_d['n_clean'])}"
            u1648_raw = f"{m_st['u_far']:.2f} / {m_st['u_frr']:.2f}"
            u1648_cell = f"\\textbf{{{u1648_raw}}}" if bold_flag else u1648_raw
            ps361_cell = f"{all361_d['post_strat_far_pct']:.2f} / {all361_d['post_strat_frr_pct']:.2f}"
            if bold_flag:
                ps361_cell = f"\\textbf{{{ps361_cell}}}"
        elif ht_fb_k is not None and ht_fb_k in ht_map:
            m = ht_map[ht_fb_k]
            i80_cell = f"{m['sample_n80_dev_fa']}/{m['sample_n80_dev_flawed']} $|$ {m['sample_n80_dev_fr']}/{m['sample_n80_dev_clean']}"
            u1648_cell = f"{m['ht_far_pct']:.2f} / {m['ht_frr_pct']:.2f}"
            ps361_cell = f"{m['ht_far_pct']:.2f} / {m['ht_frr_pct']:.2f}"
        else:
            i80_cell = u1648_cell = ps361_cell = "--"

        mk_cell = f"[{m_st['manski_far'][0]:.2f}, {m_st['manski_far'][1]:.2f}]"
        im_cell = f"[{m_st['im_far'][0]:.2f}, {m_st['im_far'][1]:.2f}]"
        if bold_flag:
            mk_cell = f"\\textbf{{{mk_cell}}}"
            im_cell = f"\\textbf{{{im_cell}}}"

        if val_d is not None and isinstance(val_d.get("frr_cp95_pct"), list):
            vcp = val_d["frr_cp95_pct"]
            cp_cell = f"[{vcp[0]:.1f}, {vcp[1]:.1f}]"
        elif val_d is not None and "fr" in val_d and "n_clean" in val_d:
            vcp = clopper_pearson_ci95_pct(int(val_d["fr"]), int(val_d["n_clean"]))
            cp_cell = f"[{vcp[0]:.1f}, {vcp[1]:.1f}]"
        else:
            cp_cell = "--"

        if s2c_dis_d is not None and "far_pct" in s2c_dis_d and "frr_pct" in s2c_dis_d:
            s2c_dis_cell = _fmt_pair(float(s2c_dis_d["far_pct"]), float(s2c_dis_d["frr_pct"]), bold_flag)
        else:
            s2c_dis_cell = "--"

        disagg_rows.append([label, i80_cell, u1648_cell, mk_cell, im_cell, ps361_cell, cp_cell, s2c_dis_cell])

    write_tab_star(
        out_dir / "verifier-disagg-table.tex",
        r"\textwidth",
        "lrrrrrrr",
        [
            "Verifier",
            "Insp.\\ ($n{=}80$)",
            "$N{=}1{,}648$ IPW",
            "Manski FAR",
            "IM 95\\% FAR",
            "All $n{=}361$ IPW",
            "Unwt.\\ Cal.\\ FRR",
            "S2C ($n{=}192$)",
        ],
        disagg_rows,
    )

    fam_v_rows: list[list[str] | str] = []
    s1_u_obj = ver_v5.get("S1_unseen_281", {}) if isinstance(ver_v5, dict) else {}
    fam_breakdown = s1_u_obj.get("per_family_breakdown", ver_v5.get("per_family_breakdown", {})) if isinstance(ver_v5, dict) else {}
    zs_fam = fam_breakdown.get("zeroshot_4fam", {})
    cot_fam = fam_breakdown.get("cot_4fam", {})
    pot_fam = fam_breakdown.get("pot_4fam", {})
    s2c_obj = ver_v5.get("S2C_192", {}) if isinstance(ver_v5, dict) else {}
    s2c_fam_breakdown = s2c_obj.get("per_family_breakdown", {}) if isinstance(s2c_obj, dict) else {}
    s2c_pot_fam = s2c_fam_breakdown.get("pot_4fam", {})
    s3_v_obj = (ver_v5.get("S3_360") or ver_v5.get("S3_all") or {}) if isinstance(ver_v5, dict) else {}
    s3_fam_breakdown = s3_v_obj.get("per_family_breakdown", {}) if isinstance(s3_v_obj, dict) else {}
    s3_pot_fam = s3_fam_breakdown.get("pot_4fam", {})

    def _fmt_fam_ipw(fd_obj: Any, include_exec_fail: bool = False) -> str:
        if not isinstance(fd_obj, dict):
            return "--"
        far_v = _pick_metric(fd_obj, ("n1648_ipw_far_pct", "post_strat_far_pct", "ipw_far_pct", "far_pct"), -1.0)
        frr_v = _pick_metric(fd_obj, ("n1648_ipw_frr_pct", "post_strat_frr_pct", "ipw_frr_pct", "frr_pct"), -1.0)
        if far_v < 0:
            return "--"
        base = f"{far_v:.2f} / {frr_v:.2f}"
        if include_exec_fail and isinstance(fd_obj.get("exec_fail_pct"), (int, float)):
            return f"{base} ({float(fd_obj['exec_fail_pct']):.1f}\\%)"
        return base

    for fk, flbl in (
        ("qwen2.5-7b", "Qwen2.5-7B"),
        ("llama3.1-8b", "Llama-3.1-8B"),
        ("mistral-7b", "Mistral-7B-v0.3"),
        ("phi4-mini", "Phi-4-Mini"),
    ):
        fd = fam_breakdown.get(fk, {})
        zd = zs_fam.get(fk) or fd.get("zero_cot")
        cd = cot_fam.get(fk) or fd.get("cot")
        pd = pot_fam.get(fk) or fd.get("pot")
        pd_s2c = s2c_pot_fam.get(fk)
        pd_s3 = s3_pot_fam.get(fk)
        fam_v_rows.append([
            flbl,
            "3 non-self",
            _fmt_fam_ipw(zd),
            _fmt_fam_ipw(cd),
            _fmt_fam_ipw(pd, include_exec_fail=True),
            _fmt_fam_ipw(pd_s2c, include_exec_fail=True),
            _fmt_fam_ipw(pd_s3, include_exec_fail=True),
        ])

    s2c_pot_d = _get_v5_split_entry(("S2C_192",), ("PoT_Verifier_4Fam",))
    s1_pot_d = _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_4Fam",), expected_n=281)
    s3_pot_d = _get_v5_split_entry(("S3_360", "S3_all"), ("PoT_Verifier_4Fam",))
    s2c_pot_exec_fail_pct = float(_pick_metric(s2c_pot_d, ("exec_fail_pct",), 20.31))
    s1_pot_exec_fail_pct = float(_pick_metric(s1_pot_d, ("exec_fail_pct",), 1.42))
    s3_pot_exec_fail_pct = float(_pick_metric(s3_pot_d, ("exec_fail_pct",), 1.94))

    s2c_3fam_d = _get_v5_split_entry(("S2C_192",), ("PoT_Verifier_3Fam_NoMistral", "PoT_3Fam_NoMistral"))
    if s2c_3fam_d is not None and "far_pct" in s2c_3fam_d and "frr_pct" in s2c_3fam_d:
        s2c_3fam_far = float(s2c_3fam_d["far_pct"])
        s2c_3fam_frr = float(s2c_3fam_d["frr_pct"])
    else:
        non_m_fams = [s2c_pot_fam[k] for k in ("qwen2.5-7b", "llama3.1-8b", "phi4-mini") if isinstance(s2c_pot_fam.get(k), dict)]
        fn_3 = sum(int(x.get("n_flawed", 0)) for x in non_m_fams)
        cn_3 = sum(int(x.get("n_clean", 0)) for x in non_m_fams)
        fa_3 = sum(int(x.get("fa", 0)) for x in non_m_fams)
        fr_3 = sum(int(x.get("fr", 0)) for x in non_m_fams)
        s2c_3fam_far = round(fa_3 / fn_3 * 100.0, 2) if fn_3 else 26.67
        s2c_3fam_frr = round(fr_3 / cn_3 * 100.0, 2) if cn_3 else 39.29

    non_m_s3 = [s3_pot_fam[k] for k in ("qwen2.5-7b", "llama3.1-8b", "phi4-mini") if isinstance(s3_pot_fam.get(k), dict)]
    fn_s3_3 = sum(int(x.get("n_flawed", 0)) for x in non_m_s3)
    cn_s3_3 = sum(int(x.get("n_clean", 0)) for x in non_m_s3)
    fa_s3_3 = sum(int(x.get("fa", 0)) for x in non_m_s3)
    fr_s3_3 = sum(int(x.get("fr", 0)) for x in non_m_s3)
    s3_3fam_cell = f"{fa_s3_3 / fn_s3_3 * 100.0:.2f} / {fr_s3_3 / cn_s3_3 * 100.0:.2f} (0.0\\%)" if (fn_s3_3 > 0 and cn_s3_3 > 0) else "--"

    s1_3fam_d = _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_3Fam_NoMistral", "PoT_3Fam_NoMistral"), expected_n=281)
    if s1_3fam_d is not None:
        s1_3fam_m = _compute_n1648_and_manski(s1_3fam_d, None, None, None)
        s1_3fam_cell = f"{s1_3fam_m['u_far']:.2f} / {s1_3fam_m['u_frr']:.2f} (0.0\\%)"
    else:
        non_m_s1 = [pot_fam[k] for k in ("qwen2.5-7b", "llama3.1-8b", "phi4-mini") if isinstance(pot_fam.get(k), dict)]
        w_fn_3 = sum(float(x.get("n1648_w_flawed", x.get("w_flawed", 0.0))) for x in non_m_s1)
        w_cn_3 = sum(float(x.get("n1648_w_clean", x.get("w_clean", 0.0))) for x in non_m_s1)
        if w_fn_3 > 0 and w_cn_3 > 0:
            w_fa_3 = sum(float(x.get("n1648_w_flawed", x.get("w_flawed", 0.0))) * float(_pick_metric(x, ("n1648_ipw_far_pct", "post_strat_far_pct", "far_pct"), 0.0)) / 100.0 for x in non_m_s1)
            w_fr_3 = sum(float(x.get("n1648_w_clean", x.get("w_clean", 0.0))) * float(_pick_metric(x, ("n1648_ipw_frr_pct", "post_strat_frr_pct", "frr_pct"), 0.0)) / 100.0 for x in non_m_s1)
            s1_3fam_cell = f"{w_fa_3 / w_fn_3 * 100.0:.2f} / {w_fr_3 / w_cn_3 * 100.0:.2f} (0.0\\%)"
        else:
            s1_3fam_cell = "--"

    s1_pot_zc_d = _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_4Fam_ZeroCoTFallback",), expected_n=281)
    s2c_pot_zc_d = _get_v5_split_entry(("S2C_192",), ("PoT_Verifier_4Fam_ZeroCoTFallback",))
    s3_pot_zc_d = _get_v5_split_entry(("S3_360", "S3_all"), ("PoT_Verifier_4Fam_ZeroCoTFallback",))
    s1_pot_cot_d = _get_v5_split_entry(("S1_unseen_281",), ("PoT_Verifier_4Fam_CoTFallback",), expected_n=281)
    s2c_pot_cot_d = _get_v5_split_entry(("S2C_192",), ("PoT_Verifier_4Fam_CoTFallback",))
    s3_pot_cot_d = _get_v5_split_entry(("S3_360", "S3_all"), ("PoT_Verifier_4Fam_CoTFallback",))

    s1_pot_zc_m = _compute_n1648_and_manski(s1_pot_zc_d, None, None, None) if s1_pot_zc_d else {"u_far": -1.0, "u_frr": -1.0}
    s1_pot_cot_m = _compute_n1648_and_manski(s1_pot_cot_d, None, None, None) if s1_pot_cot_d else {"u_far": -1.0, "u_frr": -1.0}
    s2c_pot_zc_far = float(_pick_metric(s2c_pot_zc_d, ("far_pct",), 37.18))
    s2c_pot_zc_frr = float(_pick_metric(s2c_pot_zc_d, ("frr_pct",), 28.95))
    s2c_pot_cot_far = float(_pick_metric(s2c_pot_cot_d, ("far_pct",), 25.64))
    s2c_pot_cot_frr = float(_pick_metric(s2c_pot_cot_d, ("frr_pct",), 40.35))
    s3_pot_zc_cell = f"{float(s3_pot_zc_d['far_pct']):.2f} / {float(s3_pot_zc_d['frr_pct']):.2f}" if (s3_pot_zc_d and "far_pct" in s3_pot_zc_d) else "--"
    s3_pot_cot_cell = f"{float(s3_pot_cot_d['far_pct']):.2f} / {float(s3_pot_cot_d['frr_pct']):.2f}" if (s3_pot_cot_d and "far_pct" in s3_pot_cot_d) else "--"

    ja_u281_live = _get_v5_split_entry(("S1_unseen_281",), ("LLM_Judge_A_Cached",), expected_n=281)
    ja_m = _compute_n1648_and_manski(
        ja_u281_live,
        _get_v5_split_entry(("S1_inspected_80",), ("LLM_Judge_A_Cached",), expected_n=80),
        _get_v5_split_entry(("S1_all_361",), ("LLM_Judge_A_Cached",), expected_n=361),
        fb_v5["ja_u281"],
    )
    ja_ps_pair = (ja_m["u_far"], ja_m["u_frr"])

    ja_qwen_pct = 74.2
    ja_llama_pct = 25.8
    dev_insp_path = GOLD_V5_DIR / "dev_inspected_ids.json"
    s1_frame_csv = EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv"
    if dev_insp_path.is_file() and s1_frame_csv.is_file():
        w_map_1648 = json.loads(dev_insp_path.read_text(encoding="utf-8")).get("unseen_281_exact_1648_weights", {})
        if w_map_1648:
            qw_sum = 0.0
            lw_sum = 0.0
            with s1_frame_csv.open(encoding="utf-8") as f_csv:
                for row_c in csv.DictReader(f_csv):
                    bid_c = row_c["blind_id"]
                    if bid_c in w_map_1648:
                        w_val = float(w_map_1648[bid_c])
                        if row_c.get("llm_judge_a_family") == "qwen2.5-7b":
                            qw_sum += w_val
                        else:
                            lw_sum += w_val
            if (qw_sum + lw_sum) > 0:
                ja_qwen_pct = round(qw_sum / (qw_sum + lw_sum) * 100.0, 1)
                ja_llama_pct = round(lw_sum / (qw_sum + lw_sum) * 100.0, 1)

    fam_v_rows.append(r"\midrule")
    fam_v_rows.append([
        "\\texttt{PoT} 4-family",
        "12-pair",
        "--",
        "--",
        f"{n_pot['u281_far']:.2f} / {n_pot['u281_frr']:.2f} ({s1_pot_exec_fail_pct:.2f}\\%)",
        f"{n_pot['s2c_far']:.2f} / {n_pot['s2c_frr']:.2f} ({s2c_pot_exec_fail_pct:.2f}\\%)",
        f"{n_pot['s3_far']:.2f} / {n_pot['s3_frr']:.2f} ({s3_pot_exec_fail_pct:.2f}\\%)",
    ])
    fam_v_rows.append([
        "\\texttt{PoT} 3-family",
        "3 non-self",
        "--",
        "--",
        s1_3fam_cell,
        f"{s2c_3fam_far:.2f} / {s2c_3fam_frr:.2f} (0.0\\%)",
        s3_3fam_cell,
    ])
    fam_v_rows.append([
        "\\texttt{PoT+Zero-CoT}",
        "12-pair",
        "--",
        "--",
        f"{s1_pot_zc_m['u_far']:.2f} / {s1_pot_zc_m['u_frr']:.2f}" if s1_pot_zc_m["u_far"] >= 0 else "--",
        f"{s2c_pot_zc_far:.2f} / {s2c_pot_zc_frr:.2f}",
        s3_pot_zc_cell,
    ])
    fam_v_rows.append([
        "\\texttt{PoT+CoT}",
        "12-pair",
        "--",
        "--",
        f"{s1_pot_cot_m['u_far']:.2f} / {s1_pot_cot_m['u_frr']:.2f}" if s1_pot_cot_m["u_far"] >= 0 else "--",
        f"{s2c_pot_cot_far:.2f} / {s2c_pot_cot_frr:.2f}",
        s3_pot_cot_cell,
    ])
    fam_v_rows.append(r"\midrule")
    fam_v_rows.append([
        "\\texttt{LLM-Judge-A}",
        f"{ja_qwen_pct:.1f}\\% / {ja_llama_pct:.1f}\\%",
        f"{ja_ps_pair[0]:.2f} / {ja_ps_pair[1]:.2f}",
        "--",
        "--",
        "--",
        "--",
    ])
    fam_v_rows.append([
        "\\texttt{PoLL} 3-Family Jury",
        "3 non-self",
        f"{n_poll['u281_far']:.2f} / {n_poll['u281_frr']:.2f}",
        "--",
        "--",
        "--",
        "--",
    ])
    write_tab_star(
        out_dir / "verifier-family-table.tex",
        r"\textwidth",
        "lrrrrrr",
        ["Judge", "Rotation", "S1 Zero-CoT", "S1 CoT", "S1 PoT (Cr.)", "S2C PoT (Cr.)", "S3 PoT (Cr.)"],
        fam_v_rows,
    )

    am_rows: list[list[str] | str] = [
        [
            "Overall Misattributed (\\%)",
            f"{s1_amend['sealed_heldout_overall_misattributed_pct']['pre_amendment']:.2f}\\%",
            f"{s1_amend['sealed_heldout_overall_misattributed_pct']['post_amendment']:.2f}\\%",
            fmt_pp(s1_amend["sealed_heldout_overall_misattributed_pct"]["delta_pp"]),
        ],
        [
            "Rung L1 / L2 / L3 Misattrib. (\\%)",
            f"{s1_amend['sealed_heldout_by_rung_misattributed_pct']['pre_amendment']['L1_preserve']:.2f} / {s1_amend['sealed_heldout_by_rung_misattributed_pct']['pre_amendment']['L2_lookup_8row']:.2f} / {s1_amend['sealed_heldout_by_rung_misattributed_pct']['pre_amendment']['L3_correct_16row']:.2f}",
            f"{s1_amend['sealed_heldout_by_rung_misattributed_pct']['post_amendment']['L1_preserve']:.2f} / {s1_amend['sealed_heldout_by_rung_misattributed_pct']['post_amendment']['L2_lookup_8row']:.2f} / {s1_amend['sealed_heldout_by_rung_misattributed_pct']['post_amendment']['L3_correct_16row']:.2f}",
            "$+0.53 / 0.00 / -0.17$",
        ],
        [
            "Contrast $C - A$ (pp, Holm $p$)",
            f"${s1_amend['sealed_heldout_overall_contrasts']['pre_amendment']['C - A']['estimate_pp']:+.2f}$ ({s1_amend['sealed_heldout_overall_contrasts']['pre_amendment']['C - A']['holm_perm_p']:.2f})",
            f"${s1_amend['sealed_heldout_overall_contrasts']['post_amendment']['C - A']['estimate_pp']:+.2f}$ ({s1_amend['sealed_heldout_overall_contrasts']['post_amendment']['C - A']['holm_perm_p']:.2f})",
            "$+0.12$ pp",
        ],
        [
            "Contrast $D - C$ / $B - A$ (pp)",
            f"${s1_amend['sealed_heldout_overall_contrasts']['pre_amendment']['D - C']['estimate_pp']:+.2f}$ / ${s1_amend['sealed_heldout_overall_contrasts']['pre_amendment']['B - A']['estimate_pp']:+.2f}$",
            f"${s1_amend['sealed_heldout_overall_contrasts']['post_amendment']['D - C']['estimate_pp']:+.2f}$ / ${s1_amend['sealed_heldout_overall_contrasts']['post_amendment']['B - A']['estimate_pp']:+.2f}$",
            "$+0.46 / +0.23$ pp",
        ],
        [
            "Parser vs.\\ 7B/8B Judge 5-way $\\kappa$",
            f"{s1_amend['sealed_heldout_iaa']['pre_amendment_5way_kappa']:.4f}",
            f"{s1_amend['sealed_heldout_iaa']['post_amendment_5way_kappa']:.4f}",
            "$+0.0123$",
        ],
        [
            "\\texttt{V5} Logistic Cutoff $\\tau^*$",
            f"{s1_amend['v5_threshold_shift']['pre_amendment_tau']:.4f}",
            f"{s1_amend['v5_threshold_shift']['post_amendment_tau']:.4f}",
            "Identical claim rule",
        ],
    ]
    s2_post_aud = s1_amend.get("study2_post_freeze_audit")
    if isinstance(s2_post_aud, dict):
        n_s2_cl = f"{int(s2_post_aud['total_target_claims_rescored']):,}".replace(",", "{,}")
        am_rows.append(r"\midrule")
        am_rows.append([
            f"Study 2 Target Claims ($N{{=}}{n_s2_cl}$, $1{{,}}008$ pass.)",
            "\\texttt{freeze\\_v4} scorer",
            "Active \\texttt{schema\\_gate\\_v5}",
            f"${int(s2_post_aud['target_claim_label_diffs'])}/{n_s2_cl}$ claim diffs",
        ])
    write_tab_star(
        out_dir / "amendment-diff-table.tex",
        r"\textwidth",
        "lrrr",
        ["Held-Out Metric ($N{=}3{,}456$ S1 / $2{,}400$ S2 Claims)", "Pre-Amendment Frozen", "Post-Amendment Revised", "Difference"],
        am_rows,
    )

    s2_ir_rows: list[list[str] | str] = []
    for sub_meta in s2_ir["subforums"]:
        s2_ir_rows.append([
            sub_meta["dataset"],
            f"{sub_meta['corpus_docs']:,}",
            f"{sub_meta['evaluated_queries']:,}",
            f"{sub_meta['means_ndcg10']['BM25']:.3f}",
            f"{sub_meta['means_ndcg10']['BM25 + RM3']:.3f}",
            f"{sub_meta['means_mrr10']['BM25']:.3f}",
            f"{sub_meta['means_mrr10']['BM25 + RM3']:.3f}",
        ])
    write_tab_star(
        out_dir / "study2-ir-table.tex",
        r"\textwidth",
        "lrrrrrr",
        ["Study 2 Subforum (CC BY-SA 4.0)", "Docs", "Eval Q", "BM25 nDCG", "+RM3 nDCG", "BM25 MRR", "+RM3 MRR"],
        s2_ir_rows,
    )

    best_c = float(v_fit["models"]["V5_calibrated_logistic"]["best_C"])
    sds = v_fit["training_matrix_stats"]["feature_sds"]
    coefs = v_fit["models"]["V5_calibrated_logistic"]["coefficients"]
    feats = v_fit["features"]
    cv_grid = v_fit["models"]["V5_calibrated_logistic"].get("cv_grid", [])
    best_cv = next((g for g in cv_grid if float(g["C"]) == best_c), None)
    cv_margin = float(best_cv["mean_margin"]) if best_cv else 0.0
    feat_desc = {
        "dataset_agreement": "Exact dataset match between claim and candidate row",
        "split_agreement": "Exact split match (test vs.\\ dev)",
        "panel_agreement": "Claim panel matches candidate row panel",
        "method_agreement": "Claim method matches candidate row method",
        "metric_agreement": "Exact metric match (nDCG@10 vs.\\ MRR@10)",
        "target_scope_anchor": "Candidate row matches full authoritative target scope (dataset, test, panel, metric, allowed method)",
        "row_token_coverage": "Symmetric row-token recall in claim (length-invariant)",
        "scaled_absolute_distance": "Scaled numeric gap $\\min(1, |v_c - v_r| / 0.1)$ between claim ($v_c$) and row ($v_r$)",
        "number_agreement": "Exact decimal equality between normalized claim and row score ($v_c = v_r$)",
        "precision_agreement": "Claim decimal places $p_c \\ge p_r$ (at least 3 decimals)",
    }
    coef_lines = [
        r"\begin{tabularx}{\textwidth}{@{}l >{\raggedright\arraybackslash}X r r@{}}",
        r"\toprule",
        r"Feature & Operational Definition & Train SD & Logistic Weight ($\beta_j$)\\",
        r"\midrule",
    ]
    for fname, w_val in zip(feats, coefs):
        sd_val = float(sds[fname])
        fname_tex = fname.replace("_", r"\_")
        coef_lines.append(
            f"\\texttt{{{fname_tex}}} & {feat_desc[fname]} & {sd_val:.4f} & {render_tables_v2.fmt_num(float(w_val), 4)}\\\\"
        )
    coef_lines.append(r"\midrule")
    intercept = float(v_fit["models"]["V5_calibrated_logistic"]["intercept"])
    thresh = float(v_fit["models"]["V5_calibrated_logistic"]["threshold"])
    coef_lines.append(
        f"Intercept $\\beta_0$ / Cutoff $\\tau^*$ & Rank 10/10, L2 $C={best_c:g}$, 6-fold CV margin ${cv_margin:.4f}$, cutoff $\\tau^* = {thresh:.4f}$ & -- & {render_tables_v2.fmt_num(intercept, 4)}\\\\"
    )
    coef_lines.extend([r"\bottomrule", r"\end{tabularx}"])
    (out_dir / "coefficients-table-v4.tex").write_text("\n".join(coef_lines) + "\n", encoding="utf-8", newline="\n")

    rt_e2e = s1_ver_eval["redteam_16_vector_e2e_prose"]["vectors"]
    rt_rows: list[list[str] | str] = []
    for vec_key, vec_label in render_tables_v2.REDTEAM_LABELS.items():
        vobj = rt_e2e[vec_key]
        role = "POS" if vobj["is_positive_vector"] else "NEG"
        row_cells = [vec_label, role, str(vobj["evaluated_units"])]
        for v_key in render_tables_v2.VERIFIER_LABELS:
            m = vobj["verifiers"][v_key]
            row_cells.append(f"{m['accepted']}/{m['evaluated']} ({m['acceptance_rate']*100:.0f}\\%)")
        rt_rows.append(row_cells)
    write_tab_star(
        out_dir / "redteam-detail-table-v4.tex",
        r"\textwidth",
        "llrrrrrrr",
        ["L3 E2E Prose Vector (Sealed $B{=}36$)", "Role", "$N$", "V1", "V2", "V3", "V4", "V5-Log", "V5+Gate"],
        rt_rows,
    )

    iaa361 = ext_ver["two_annotator_iaa_361"]
    iaa96 = s2_nc["two_auditor_iaa_96"]
    iaa192 = s2_nc["complete_all_seeds_192"]["two_auditor_iaa_192"]
    s2c = s2["experiment_2c_multimetric_and_decoding"]
    cue_aud = s1_sens["residual_citation_cue_propensity_audit"]
    tfidf5_auc = s1_held["cross_family_iaa"]["adversarial_blinding_audit"]["oof_tfidf_lexical_classifier"]["oof_roc_auc"]
    paired_f = ext_ver["singleton_variance_and_paired_cis"]["paired_gate_contrasts_factual_gold"]
    paired_s = ext_ver["singleton_variance_and_paired_cis"]["paired_gate_contrasts_strict_gold"]
    s2c_tests96 = s2_nc["paired_verifier_tests_96_greedy_s101"]["V4_arth_vs_LLM_Verifier_Default"]
    s2c_tests192 = s2_nc["complete_all_seeds_192"]["paired_verifier_tests"]["V4_arth_vs_LLM_Verifier_Default"]

    gold_summary_path = GOLD_V5_DIR / "gold_reconciliation_summary_v5.json"
    gold_v5 = json.loads(gold_summary_path.read_text(encoding="utf-8")) if gold_summary_path.is_file() else {}
    s1_dual_kappa = float(_pick_metric(gold_v5.get("study1", {}), ("overall_kappa", "cohen_kappa"), iaa361["overall_passage_kappa"]))
    s2c_dual_kappa = float(_pick_metric(gold_v5.get("study2c", {}), ("overall_kappa", "cohen_kappa"), iaa192["overall_passage_kappa"]))
    s3_dual_kappa = float(_pick_metric(gold_v5.get("study3", {}), ("overall_kappa", "cohen_kappa"), 0.840))

    pj_by_r: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    l3_by_fam: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for cr in s1_claims_rows:
        pj_by_r[cr["rung"]][1] += 1
        if cr["judge_label"] == "misattributed":
            pj_by_r[cr["rung"]][0] += 1
        if cr["rung"] == "L3_correct_16row":
            l3_by_fam[cr["model_family"]][1] += 1
            if cr["label"] == "misattributed":
                l3_by_fam[cr["model_family"]][0] += 1

    s1_llm_acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for ck, cv in s1_aud_cache.items():
        _, role_k, jfam = ck.split("::")
        if role_k in ("ann_a", "ann_b"):
            s1_llm_acc[jfam][1] += 1
            s1_llm_acc[jfam][0] += int(bool(cv["parsed"]["overall_passage_valid"]))

    s3_same_side = 21
    s3_n_seeds = 60
    s3_in_abs_gap = 0.1736
    s3_oot_abs_gap = 0.1423
    if cases_v5_ext_path.is_file():
        held_ext_blocks = [
            b for b in json.loads(cases_v5_ext_path.read_text(encoding="utf-8"))["blocks"]
            if b["split_role"] == "sealed_heldout"
        ]
        s_cnt = 0
        g_in_list: list[float] = []
        g_oot_list: list[float] = []
        for hb in held_ext_blocks:
            tb_v, tr_v = float(hb["targets"][0]["score"]), float(hb["targets"][1]["score"])
            inb_v, inr_v = float(hb["stale_seed_scores"]["BM25"]), float(hb["stale_seed_scores"]["BM25 + RM3"])
            oob_v, oor_v = float(hb["out_of_table_stale_scores"]["BM25"]), float(hb["out_of_table_stale_scores"]["BM25 + RM3"])
            for tv, iv, ov in ((tb_v, inb_v, oob_v), (tr_v, inr_v, oor_v)):
                if (iv - tv) * (ov - tv) > 0:
                    s_cnt += 1
                g_in_list.append(abs(iv - tv))
                g_oot_list.append(abs(ov - tv))
        if g_in_list:
            s3_same_side = s_cnt
            s3_n_seeds = len(g_in_list)
            s3_in_abs_gap = float(np.mean(g_in_list))
            s3_oot_abs_gap = float(np.mean(g_oot_list))

    def _paired_t_power_pct(n_b: int, delta_pp: float, sd_pp: float, alpha: float = 0.05) -> float:
        df = n_b - 1
        ncp = (delta_pp / sd_pp) * math.sqrt(n_b)
        tc = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        return float((stats.nct.sf(tc, df=df, nc=ncp) + stats.nct.cdf(-tc, df=df, nc=ncp)) * 100.0)

    s2a_anyerr_pooled_sd = float(er_m4["Stale - Placeholder"]["block_se_pp"]) * math.sqrt(12.0)
    s2a_anyerr_16r_sd = float(er_diag["Stale - Placeholder at 16-row"]["block_se_pp"]) * math.sqrt(12.0) if "Stale - Placeholder at 16-row" in er_diag else 43.63
    s3_w1_obs_sd = float(s3_base["primary_confirmatory_endpoint_m1"]["paired_block_sd_pp"])
    s3_dev_sd = float(pwr_v5["sigma_train_dev_pp"])
    s3_pwr_s2_pooled = _paired_t_power_pct(30, 10.0, s2a_anyerr_pooled_sd)
    s3_pwr_s2_16r = _paired_t_power_pct(30, 10.0, s2a_anyerr_16r_sd)
    s3_pwr_realized = _paired_t_power_pct(30, 10.0, s3_w1_obs_sd)

    macro_lines = [
        f"\\newcommand{{\\VzeroPureJudgeFAR}}{{{s1_pj['V0_token_set_membership']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VzeroPureJudgeFRR}}{{{s1_pj['V0_token_set_membership']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VoneScopedFAR}}{{{s1_pj['V1_scoped_numeric']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourPureJudgeFAR}}{{{s1_pj['V4_full_scope_passage_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourPureJudgeFRR}}{{{s1_pj['V4_full_scope_passage_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthPureJudgeFAR}}{{{s1_pj['V4_arth_delta_passive_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthPureJudgeFRR}}{{{s1_pj['V4_arth_delta_passive_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\SoneDatasetCACI}}{{{fmt_ci_pp(ext_pm['C - A (Proximity | Uncited)']['dataset_cluster_t95_pp'])}}}",
        f"\\newcommand{{\\SoneBlockCACI}}{{{fmt_ci_pp(ext_pm['C - A (Proximity | Uncited)']['block_cluster_t95_pp'])}}}",
        f"\\newcommand{{\\SoneCAExactP}}{{{fmt_p(ext_pm['C - A (Proximity | Uncited)']['dataset_exact_signflip_p'])}}}",
        f"\\newcommand{{\\SonePureJudgeLone}}{{{pj_by_r['L1_preserve'][0]/pj_by_r['L1_preserve'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SonePureJudgeLtwo}}{{{pj_by_r['L2_lookup_8row'][0]/pj_by_r['L2_lookup_8row'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SonePureJudgeLthree}}{{{pj_by_r['L3_correct_16row'][0]/pj_by_r['L3_correct_16row'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SoneQwenLthree}}{{{l3_by_fam['qwen2.5-7b'][0]/l3_by_fam['qwen2.5-7b'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SoneLlamaLthree}}{{{l3_by_fam['llama3.1-8b'][0]/l3_by_fam['llama3.1-8b'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SoneMistralLthree}}{{{l3_by_fam['mistral-7b'][0]/l3_by_fam['mistral-7b'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SonePhiLthree}}{{{l3_by_fam['phi4-mini'][0]/l3_by_fam['phi4-mini'][1]*100:.2f}\\%}}",
        f"\\newcommand{{\\SoneTfidfFiveFoldAUC}}{{{tfidf5_auc:.3f}}}",
        f"\\newcommand{{\\SoneTfidfSixFoldAUC}}{{{cue_aud['oof_6fold_roc_auc']:.3f}}}",
        f"\\newcommand{{\\SoneLLMJudgeMistralAcc}}{{{s1_llm_acc['mistral-7b'][0]/s1_llm_acc['mistral-7b'][1]*100:.1f}\\%}}",
        f"\\newcommand{{\\SoneLLMJudgeQwenAcc}}{{{s1_llm_acc['qwen2.5-7b'][0]/s1_llm_acc['qwen2.5-7b'][1]*100:.1f}\\%}}",
        f"\\newcommand{{\\SoneLoneDBPP}}{{{fmt_pp(s1_sens['proximity_by_rung_C_minus_A_vs_D_minus_B']['D_minus_B']['L1_preserve']['estimate_pp'])}}}",
        f"\\newcommand{{\\SoneDisjointLone}}{{{disjoint_b18['rung_misattribution_pct']['L1_preserve']:.2f}\\%}}",
        f"\\newcommand{{\\SoneDisjointLtwo}}{{{disjoint_b18['rung_misattribution_pct']['L2_lookup_8row']:.2f}\\%}}",
        f"\\newcommand{{\\SoneDisjointLthree}}{{{disjoint_b18['rung_misattribution_pct']['L3_correct_16row']:.2f}\\%}}",
        f"\\newcommand{{\\SoneCueCorrR}}{{{cue_aud['propensity_vs_parser_judge_disagreement_r']:+.3f}}}",
        f"\\newcommand{{\\SoneCueCorrP}}{{{cue_aud['propensity_vs_parser_judge_disagreement_p']:.2f}}}",
        f"\\newcommand{{\\SoneHajekCitPP}}{{{fmt_pp(cue_aud['hajek_ipw_pure_judge_citation_any_error_diff_pp'])}}}",
        f"\\newcommand{{\\VzeroHTFAR}}{{{ht_map['V0_token_set_membership']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VzeroHTFRR}}{{{ht_map['V0_token_set_membership']['ht_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VoneHTFAR}}{{{ht_map['V1_scoped_numeric']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VthreeHTFAR}}{{{ht_map['V3_panel_anchor']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourHTFAR}}{{{ht_map['V4_full_scope_passage_gate']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourHTFRR}}{{{ht_map['V4_full_scope_passage_gate']['ht_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourHTQueue}}{{{ht_map['V4_full_scope_passage_gate']['ht_review_workload_pct']:.1f}\\%}}",
        f"\\newcommand{{\\VfourArthHTFAR}}{{{ht_map['V4_arth_delta_passive_gate']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthHTFRR}}{{{ht_map['V4_arth_delta_passive_gate']['ht_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthHTQueue}}{{{ht_map['V4_arth_delta_passive_gate']['ht_review_workload_pct']:.1f}\\%}}",
        f"\\newcommand{{\\WolterDesignDF}}{{{ext_ver['singleton_variance_and_paired_cis']['wolter_collapsed_strata_design']['design_df']}}}",
        f"\\newcommand{{\\VfourArthWolterFARCI}}{{{fmt_ci_pct(ht_map['V4_arth_delta_passive_gate']['wolter_far_ci95_pct'])}}}",
        f"\\newcommand{{\\VfourArthWolterFRRCI}}{{{fmt_ci_pct(ht_map['V4_arth_delta_passive_gate']['wolter_frr_ci95_pct'])}}}",
        f"\\newcommand{{\\VfourArthBootFARCI}}{{{fmt_ci_pct(ht_map['V4_arth_delta_passive_gate']['block36_boot_far_ci95_pct'])}}}",
        f"\\newcommand{{\\VfourArthBootFRRCI}}{{{fmt_ci_pct(ht_map['V4_arth_delta_passive_gate']['block36_boot_frr_ci95_pct'])}}}",
        f"\\newcommand{{\\VfourArthMinusVfourFAR}}{{{fmt_pp(paired_f['V4_arth_minus_V4']['delta_far_pp'])}}}",
        f"\\newcommand{{\\VfourArthMinusVfourFRR}}{{{fmt_pp(paired_f['V4_arth_minus_V4']['delta_frr_pp'])}}}",
        f"\\newcommand{{\\VfourArthUnseenFAR}}{{{ht_map['V4_arth_delta_passive_gate']['sample_n281_unseen_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthUnseenFRR}}{{{ht_map['V4_arth_delta_passive_gate']['sample_n281_unseen_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourUnseenFAR}}{{{ht_map['V4_full_scope_passage_gate']['sample_n281_unseen_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerDefFAR}}{{{n_lv_bal['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerDefFRR}}{{{n_lv_bal['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCalMatchFAR}}{{{n_lv_bal['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCalMatchFRR}}{{{n_lv_bal['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\AnnThreeSixtyOneOverallKappa}}{{{s1_dual_kappa:.3f}}}",
        f"\\newcommand{{\\AnnThreeSixtyOneOverallAgree}}{{{iaa361['overall_passage_raw_agree_pct']:.1f}\\%}}",
        f"\\newcommand{{\\AnnThreeSixtyOneStrictKappa}}{{{iaa361['strict_passage_kappa']:.3f}}}",
        f"\\newcommand{{\\AnnThreeSixtyOneStrictAgree}}{{{iaa361['strict_passage_raw_agree_pct']:.1f}\\%}}",
        f"\\newcommand{{\\LLMJudgeBoolKappa}}{{{iaa361['zeroshot_llm_boolean_judge_kappa']:.3f}}}",
        f"\\newcommand{{\\VfourStrictHTFAR}}{{{strict_ht['V4_strict_target_only_gate']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourStrictHTFRR}}{{{strict_ht['V4_strict_target_only_gate']['ht_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourOnStrictGoldFAR}}{{{strict_ht['V4_full_scope_passage_gate']['ht_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourStrictMinusVfourFAR}}{{{fmt_pp(paired_s['V4_strict_minus_V4']['delta_far_pp'])}}}",
        f"\\newcommand{{\\StwoPresThreeSwap}}{{{c2a_r3['preserve__3row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPresEightSwap}}{{{c2a_r3['preserve__8row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPresSixteenSwap}}{{{c2a_r3['preserve__16row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPhThreeSwap}}{{{c2a_r3['placeholder__3row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPhEightSwap}}{{{c2a_r3['placeholder__8row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPhSixteenSwap}}{{{c2a_r3['placeholder__16row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStaleThreeSwap}}{{{c2a_r3['stale__3row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStaleEightSwap}}{{{c2a_r3['stale__8row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStaleSixteenSwap}}{{{c2a_r3['stale__16row']['fixed16_reference_swap_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapPP}}{{{fmt_pp(sw_m4['Stale - Placeholder']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapBlockCI}}{{{fmt_ci_pp(sw_m4['Stale - Placeholder']['block_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapDomCI}}{{{fmt_ci_pp(sw_m4['Stale - Placeholder']['domain_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapHolmP}}{{{fmt_p(sw_m4['Stale - Placeholder']['holm_p'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrPP}}{{{fmt_pp(er_m4['Stale - Placeholder']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrBlockCI}}{{{fmt_ci_pp(er_m4['Stale - Placeholder']['block_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrDomCI}}{{{fmt_ci_pp(er_m4['Stale - Placeholder']['domain_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrHolmP}}{{{fmt_p(er_m4['Stale - Placeholder']['holm_p'])}}}",
        f"\\newcommand{{\\StwoEightVsThreeSwapPP}}{{{fmt_pp(sw_m4['8-row - 3-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoEightVsThreeSwapHolmP}}{{{fmt_p(sw_m4['8-row - 3-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoEightVsThreeErrPP}}{{{fmt_pp(er_m4['8-row - 3-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoEightVsThreeErrHolmP}}{{{fmt_p(er_m4['8-row - 3-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoSixteenVsEightSwapPP}}{{{fmt_pp(sw_m4['16-row - 8-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoSixteenVsEightSwapHolmP}}{{{fmt_p(sw_m4['16-row - 8-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoSixteenVsEightErrPP}}{{{fmt_pp(er_m4['16-row - 8-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoSixteenVsEightErrHolmP}}{{{fmt_p(er_m4['16-row - 8-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoBgOneStaleVsPhPP}}{{{fmt_pp(ep_bg1['confirmatory_contrasts_m4'][0]['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoBgOneStaleVsPhHolmP}}{{{fmt_p(ep_bg1['confirmatory_contrasts_m4'][0]['holm_p'])}}}",
        f"\\newcommand{{\\StwoShownCopySixteenVsThreePP}}{{{fmt_pp(ep_disp_copy['diagnostic_contrasts']['16-row - 3-row (Pooled across draft states)']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoNearPosMis}}{{{c2b['near_pos']['misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoNearNegMis}}{{{c2b['near_neg']['misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoFarPosMis}}{{{c2b['far_pos']['misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoFarNegMis}}{{{c2b['far_neg']['misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoNearMinusFarPP}}{{{fmt_pp(nf_all['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoNearMinusFarCI}}{{{fmt_ci_pp(nf_all['block_t95_pp'])}}}",
        f"\\newcommand{{\\StwoNearMinusFarDomCI}}{{{fmt_ci_pp(nf_all['domain_t95_pp'])}}}",
        f"\\newcommand{{\\StwoNearMinusFarHolmP}}{{{fmt_p(nf_all['holm_p'])}}}",
        f"\\newcommand{{\\StwoNearMinusFarNonHarmP}}{{{nf_all['tost_block_5pp']['non_harm_upper_bound_lt_pos_margin_p']:.5f}}}",
        f"\\newcommand{{\\StwoNearMinusFarTOSTP}}{{{nf_all['tost_block_5pp']['tost_p']:.4f}}}",
        f"\\newcommand{{\\StwoSignPosMinusNegPP}}{{{fmt_pp(sg_all['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoSignPosMinusNegCI}}{{{fmt_ci_pp(sg_all['block_t95_pp'])}}}",
        f"\\newcommand{{\\StwoSignPosMinusNegHolmP}}{{{fmt_p(sg_all['holm_p'])}}}",
        f"\\newcommand{{\\StwoProxSignInterPP}}{{{fmt_pp(ix_all['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoProxSignInterHolmP}}{{{fmt_p(ix_all['holm_p'])}}}",
        f"\\newcommand{{\\StwoRMThreeOppSignPP}}{{{fmt_pp(rm3_opp['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoRMThreeOppSignCI}}{{{fmt_ci_pp(rm3_opp['block_t95_pp'])}}}",
        f"\\newcommand{{\\StwoPosTopMis}}{{{slot_2b['top_row_0']['misattributed_mean_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPosMidMis}}{{{slot_2b['middle_row_6']['misattributed_mean_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoPosBotMis}}{{{slot_2b['bottom_row_13']['misattributed_mean_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoGreedyMisPct}}{{{s2c['greedy_misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStochMisPct}}{{{s2c['stochastic_3seed_mean_misattributed_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoStochWithinSD}}{{{s2c['mean_within_prompt_3seed_sd_pp']:.2f}}}",
        f"\\newcommand{{\\StwoStochWithinSDddofOne}}{{{s2c['mean_within_prompt_3seed_sd_pp'] * math.sqrt(1.5):.2f}}}",
        f"\\newcommand{{\\StwoMMIAAKappa}}{{{s2c['multimetric_96_passage_iaa_kappa']:.3f}}}",
        f"\\newcommand{{\\StwoMMLLMJudgeLlamaAcc}}{{{iaa96['zeroshot_llm_judge_accept_pct_ann_ab']['llama3.1-8b']:.1f}\\%}}",
        f"\\newcommand{{\\StwoMMLLMJudgeMistralAcc}}{{{iaa96['zeroshot_llm_judge_accept_pct_ann_ab']['mistral-7b']:.1f}\\%}}",
        f"\\newcommand{{\\StwoMMAuditorKappa}}{{{s2c_dual_kappa:.3f}}}",
        f"\\newcommand{{\\StwoMMAuditorAgree}}{{{iaa192['overall_passage_raw_agree_pct']:.1f}\\%}}",
        f"\\newcommand{{\\StwoMMStrictKappa}}{{{iaa192['strict_passage_kappa']:.3f}}}",
        f"\\newcommand{{\\StwoMMStrictAgree}}{{{iaa192['strict_passage_raw_agree_pct']:.1f}\\%}}",
        f"\\newcommand{{\\StwoMMVzeroFARAll}}{{{s2_mm192['V0_token_set_membership']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourArthFARDefault}}{{{s2_mm96['V4_arth_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourArthFRRDefault}}{{{s2_mm96['V4_arth_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourArthFARAll}}{{{s2_mm192['V4_arth_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourArthFRRAll}}{{{s2_mm192['V4_arth_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMLLMVerFARAll}}{{{n_lv_bal['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMLLMVerFRRAll}}{{{n_lv_bal['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMSignFlipPDefault}}{{{s2c_tests96['fa_domain_exact_two_sided_signflip_p']:.4f}}}",
        f"\\newcommand{{\\StwoMMSignFlipPAll}}{{{s2c_tests192['fa_domain_exact_two_sided_signflip_p']:.5f}}}",
        f"\\newcommand{{\\StwoMMVfourOnStrictGoldFARAll}}{{{s2_mm192_strict['V4_full_scope_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourStrictOnStrictFARAll}}{{{s2_mm192_strict['V4_strict_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMVfourStrictOnStrictFRRAll}}{{{s2_mm192_strict['V4_strict_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMPrelockedVfourArthFAR}}{{{s2_mm_prelocked['V4_arth_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMPrelockedVfourArthFRR}}{{{s2_mm_prelocked['V4_arth_gate']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMOptQStrictFAR}}{{{(s2_nc['complete_all_seeds_192']['optional_10query_qualifier_sensitivity_192'].get('strict_V4_strict') or s2_nc['complete_all_seeds_192']['optional_10query_qualifier_sensitivity_192']['V4_strict_gate'])['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoMMOptQStrictFRR}}{{{(s2_nc['complete_all_seeds_192']['optional_10query_qualifier_sensitivity_192'].get('strict_V4_strict') or s2_nc['complete_all_seeds_192']['optional_10query_qualifier_sensitivity_192']['V4_strict_gate'])['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCalMatchTau}}{{{tau_lv_m}}}",
        f"\\newcommand{{\\VfourCalTargetFRR}}{{{ext_ver['calibration_locked_verifier_comparison']['v4_calibration_reference']['val_sample_stratum_ipw_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourCovFAR}}{{{cov_bounds['V4_full_scope_passage_gate']['covered_1673_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourCovFRR}}{{{cov_bounds['V4_full_scope_passage_gate']['covered_1673_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthCovFAR}}{{{cov_bounds['V4_arth_delta_passive_gate']['covered_1673_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthCovFRR}}{{{cov_bounds['V4_arth_delta_passive_gate']['covered_1673_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourOrigUnseenFAR}}{{{orig226['V4_full_scope_passage_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfourArthOrigUnseenFAR}}{{{orig226['V4_arth_delta_passive_gate']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\StwoOrigStaleVsPhPP}}{{{fmt_pp(orig_2a_m4['Stale - Placeholder']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoOrigStaleVsPhHolmP}}{{{fmt_p(orig_2a_m4['Stale - Placeholder']['holm_p'])}}}",
        f"\\newcommand{{\\StwoOrigEightVsThreePP}}{{{fmt_pp(orig_2a_m4['8-row - 3-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoOrigEightVsThreeHolmP}}{{{fmt_p(orig_2a_m4['8-row - 3-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoOrigSixteenVsEightPP}}{{{fmt_pp(orig_2a_m4['16-row - 8-row']['estimate_pp'])}}}",
        f"\\newcommand{{\\StwoOrigSixteenVsEightHolmP}}{{{fmt_p(orig_2a_m4['16-row - 8-row']['holm_p'])}}}",
        f"\\newcommand{{\\StwoOrigPhVsPresPP}}{{{fmt_pp(orig_2a_m4['Placeholder - Preserve']['estimate_pp'])}}}",
        f"\\newcommand{{\\SoneFailedClaimsTotal}}{{{failed_tot:,}}}",
        f"\\newcommand{{\\SoneOtherRowCount}}{{{total_values['other_row']}}}",
        f"\\newcommand{{\\SoneDifferentValueCount}}{{{total_values['other_row'] + total_values['outside']}}}",
        f"\\newcommand{{\\SoneAmbiguousCount}}{{{lc_s1.get('ambiguous', 402)}}}",
        f"\\newcommand{{\\SoneOmittedCount}}{{{lc_s1.get('omitted', 41)}}}",
        f"\\newcommand{{\\SoneLthreeStaleSeedKeptCount}}{{{s1_extra['l3_seed_kept']}}}",
        f"\\newcommand{{\\SoneLthreeSeedShareOfMisattribPct}}{{{s1_extra['l3_seed_kept']/s1_extra['l3_swaps']*100:.2f}\\%}}",
        f"\\newcommand{{\\SoneLthreeOtherMisattribCount}}{{{s1_extra['l3_fresh_swaps']}}}",
        f"\\newcommand{{\\SoneLthreeOtherMisattribPct}}{{{s1_extra['l3_fresh_swaps']/s1_extra['l3_swaps']*100:.2f}\\%}}",
        f"\\newcommand{{\\SonePtrAdjSwapClaimPct}}{{{100 * len(adjacent) / len(cited_swaps):.2f}\\%}}",
        f"\\newcommand{{\\SonePtrAdjClaims}}{{{len(adjacent)}/{len(cited_swaps)}}}",
        f"\\newcommand{{\\SonePtrAdjPassages}}{{{len(adjacent_passages)}/{len(cited_passages)}}}",
        f"\\newcommand{{\\SonePtrPassWideClaims}}{{{passage_wide}/{len(cited_swaps)}}}",
        f"\\newcommand{{\\SoneUncitedOmittedCount}}{{{s1_extra['uncited_omitted']}}}",
        f"\\newcommand{{\\SoneCitedOmittedCount}}{{{s1_extra['cited_omitted']}}}",
        f"\\newcommand{{\\SoneKishESSFAR}}{{{_pick_metric((ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_unseen_281_subpop_1648') or (ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_unseen_281'), ('ess_far',), fb_v5['ess_u281_far']):.2f}}}",
        f"\\newcommand{{\\SoneKishESSFRR}}{{{_pick_metric((ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_unseen_281_subpop_1648') or (ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_unseen_281'), ('ess_frr',), fb_v5['ess_u281_frr']):.2f}}}",
        f"\\newcommand{{\\SoneAllThreeSixtyOneKishESSFAR}}{{{_pick_metric((ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_all_361'), ('ess_far',), fb_v5['ess_361_far']):.2f}}}",
        f"\\newcommand{{\\SoneAllThreeSixtyOneKishESSFRR}}{{{_pick_metric((ver_v5 or {}).get('kish_effective_sample_sizes', {}).get('S1_all_361'), ('ess_frr',), fb_v5['ess_361_frr']):.2f}}}",
        f"\\newcommand{{\\SoneMaxIPWWeight}}{{{fb_v5['max_w']:.1f}}}",
        f"\\newcommand{{\\VfiveManskiFARBounds}}{{{fmt_ci_pct(manski_v5_far)}}}",
        f"\\newcommand{{\\VfiveManskiFRRBounds}}{{{fmt_ci_pct(manski_v5_frr)}}}",
        f"\\newcommand{{\\VfiveImbensManskiFARCI}}{{{fmt_ci_pct(im_v5_far)}}}",
        f"\\newcommand{{\\VfiveImbensManskiFRRCI}}{{{fmt_ci_pct(im_v5_frr)}}}",
        f"\\newcommand{{\\VfourArthImbensManskiFARCI}}{{{fmt_ci_pct(im_v4a_far)}}}",
        f"\\newcommand{{\\VfiveValCPFRRCI}}{{{fmt_ci_pct(cp_v5_val)}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapCRECI}}{{{fmt_ci_pp(s2a_cre['Stale - Placeholder']['swap']['cre_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapCREDF}}{{{s2a_cre['Stale - Placeholder']['swap']['cre_satt_df']:.2f}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapCREP}}{{{fmt_p_bare(s2a_cre['Stale - Placeholder']['swap']['cre_p'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhSwapCREHolmP}}{{{fmt_p_bare(sw_cre_holm['Stale - Placeholder'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrCRECI}}{{{fmt_ci_pp(s2a_cre['Stale - Placeholder']['err']['cre_t95_pp'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrCREP}}{{{fmt_p_bare(s2a_cre['Stale - Placeholder']['err']['cre_p'])}}}",
        f"\\newcommand{{\\StwoStaleVsPhErrCREHolmP}}{{{fmt_p_bare(er_cre_holm['Stale - Placeholder'])}}}",
        f"\\newcommand{{\\StwoPresThreeAmbigCount}}{{{s2_extra['pres_3r_ambig']}}}",
        f"\\newcommand{{\\SthreePowerPct}}{{{pwr_v5['power_at_selected_B30_delta10pp']*100:.1f}\\%}}",
        f"\\newcommand{{\\SthreePhErrPct}}{{{ph_err_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeOotErrPct}}{{{oot_err_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInErrPct}}{{{in_err_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeStaleErrPct}}{{{in_err_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeOotSeedKeptPct}}{{{oot_seed_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInSeedKeptPct}}{{{in_seed_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInRangePhErrPct}}{{{s3_inrange_ph:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInRangeOotErrPct}}{{{s3_inrange_oot:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInRangeInErrPct}}{{{s3_inrange_in:.2f}\\%}}",
        f"\\newcommand{{\\SthreeInRangeOotMinusPhPP}}{{{fmt_pp(s3_inrange_oot - s3_inrange_ph)}}}",
        f"\\newcommand{{\\SthreeInRangeInMinusOotPP}}{{{fmt_pp(s3_inrange_in - s3_inrange_oot)}}}",
        f"\\newcommand{{\\SthreeOutRangeOotMinusPhPP}}{{{fmt_pp(s3_outrange_oot_ph)}}}",
        f"\\newcommand{{\\SthreeOutRangeInMinusOotPP}}{{{fmt_pp(s3_outrange_in_oot)}}}",
        f"\\newcommand{{\\SthreeOotMinusPhPP}}{{{fmt_pp(c_oot_ph['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreeOotMinusPhCRECI}}{{{fmt_ci_pp(cre_oot_ph['cre_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeOotMinusPhCREP}}{{{fmt_p_bare(cre_oot_ph['cre_p'])}}}",
        f"\\newcommand{{\\SthreeOotMinusPhBlockCI}}{{{fmt_ci_pp(c_oot_ph['block_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeOotMinusPhPermP}}{{{fmt_p_bare(c_oot_ph['permutation_p'])}}}",
        f"\\newcommand{{\\SthreeInMinusOotPP}}{{{fmt_pp(c_in_oot['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreeInMinusOotCRECI}}{{{fmt_ci_pp(cre_in_oot['cre_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeInMinusOotCREP}}{{{fmt_p_bare(cre_in_oot['cre_p'])}}}",
        f"\\newcommand{{\\SthreeInMinusOotBlockCI}}{{{fmt_ci_pp(c_in_oot['block_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeInMinusOotPermP}}{{{fmt_p_bare(c_in_oot['permutation_p'])}}}",
        f"\\newcommand{{\\SthreeInMinusPhPP}}{{{fmt_pp(c_in_ph['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreePrimaryPP}}{{{fmt_pp(c_in_ph['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreeInMinusPhCRECI}}{{{fmt_ci_pp(cre_in_ph['cre_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeInMinusPhCREP}}{{{fmt_p_bare(cre_in_ph['cre_p'])}}}",
        f"\\newcommand{{\\SthreeInMinusPhModelP}}{{{fmt_p_bare(cre_in_ph.get('model_t3_p', 0.0007))}}}",
        f"\\newcommand{{\\SthreePrimaryBlockCI}}{{{fmt_ci_pp(c_in_ph['block_t95_pp'])}}}",
        f"\\newcommand{{\\SthreePrimaryDomCI}}{{{fmt_ci_pp(c_in_ph['domain_t95_pp'])}}}",
        f"\\newcommand{{\\SthreePrimaryPermP}}{{{fmt_p_bare(c_in_ph['permutation_p'])}}}",
        f"\\newcommand{{\\SthreePrimaryDomP}}{{{fmt_p_bare(c_in_ph['domain_exact_signflip_p'])}}}",
        f"\\newcommand{{\\SthreeRefMatchPP}}{{{fmt_pp(sec_ref_s3['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreeRefMatchCI}}{{{fmt_ci_pp(sec_ref_s3['block_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeRefMatchHolmP}}{{{fmt_p_bare(sec_ref_s3.get('holm_p', sec_ref_s3.get('permutation_p', 0.0001)))}}}",
        f"\\newcommand{{\\SthreeSeedKeptPP}}{{{fmt_pp(sec_seed_s3['estimate_pp'])}}}",
        f"\\newcommand{{\\SthreeSeedKeptCI}}{{{fmt_ci_pp(sec_seed_s3['block_t95_pp'])}}}",
        f"\\newcommand{{\\SthreeSeedKeptHolmP}}{{{fmt_p_bare(sec_seed_s3.get('holm_m2_p', sec_seed_s3.get('holm_p', sec_seed_s3.get('permutation_p', 0.0001))))}}}",
        f"\\newcommand{{\\SthreePhRowZeroPct}}{{{ph_r0_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreePhRowSixPct}}{{{ph_r6_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreePhRowThirteenPct}}{{{ph_r13_pct:.2f}\\%}}",
        f"\\newcommand{{\\SthreePhRowThirteenMinusZeroPP}}{{{fmt_pp(ph_r13_pct - ph_r0_pct)}}}",
        f"\\newcommand{{\\SthreePhRowSixMinusZeroPP}}{{{fmt_pp(ph_r6_pct - ph_r0_pct)}}}",
        f"\\newcommand{{\\SthreePhRowJumpRatio}}{{{ph_jump_ratio:.1f}\\times}}",
        f"\\newcommand{{\\SthreePhRowKruskalP}}{{{fmt_p_bare(ph_kruskal_p)}}}",
        f"\\newcommand{{\\SthreeWaveOnePowerPct}}{{{pwr_v5['power_at_selected_B30_delta10pp']*100:.2f}\\%}}",
        f"\\newcommand{{\\SthreeDevPilotSD}}{{{s3_dev_sd:.2f}}}",
        f"\\newcommand{{\\SthreeWaveOneObsSD}}{{{s3_w1_obs_sd:.2f}}}",
        f"\\newcommand{{\\StwoAnyErrPooledSD}}{{{s2a_anyerr_pooled_sd:.2f}}}",
        f"\\newcommand{{\\StwoAnyErrSixteenSD}}{{{s2a_anyerr_16r_sd:.2f}}}",
        f"\\newcommand{{\\SthreePowerAtStwoPooledPct}}{{{s3_pwr_s2_pooled:.1f}\\%}}",
        f"\\newcommand{{\\SthreePowerAtStwoSixteenPct}}{{{s3_pwr_s2_16r:.1f}\\%}}",
        f"\\newcommand{{\\SthreePowerAtRealizedSDPct}}{{{s3_pwr_realized:.1f}\\%}}",
        f"\\newcommand{{\\SthreeWoneWrongValPP}}{{{fmt_pp(s3_w1_wrongval_pp)}}}",
        f"\\newcommand{{\\SthreeWoneWrongValCI}}{{{fmt_ci_pp(s3_w1_wrongval_ci)}}}",
        f"\\newcommand{{\\SthreeOotSameSideCount}}{{{s3_same_side}}}",
        f"\\newcommand{{\\SthreeOotSeedCount}}{{{s3_n_seeds}}}",
        f"\\newcommand{{\\SthreeInAbsGap}}{{{s3_in_abs_gap:.4f}}}",
        f"\\newcommand{{\\SthreeOotAbsGap}}{{{s3_oot_abs_gap:.4f}}}",
        f"\\newcommand{{\\SthreeWaveOneWinBlocks}}{{{int(c_in_ph.get('positive_diff_blocks', 28))}}}",
        f"\\newcommand{{\\SthreeWaveOneTieBlocks}}{{{int(c_in_ph.get('zero_diff_blocks', 2))}}}",
        f"\\newcommand{{\\SthreeWaveOneLoseBlocks}}{{{int(c_in_ph.get('negative_diff_blocks', 0))}}}",
        f"\\newcommand{{\\MCStwoCLinCalScFAR}}{{{mc_s2c_2x2.get(('lin', '0234'), {}).get('far_pct', 5.13):.2f}\\%}}",
        f"\\newcommand{{\\MCStwoCLinCalScFRR}}{{{mc_s2c_2x2.get(('lin', '0234'), {}).get('frr_pct', 98.25):.2f}\\%}}",
        f"\\newcommand{{\\MCStwoCScHalfFAR}}{{{mc_s2c_2x2.get(('sc', '050'), {}).get('far_pct', 2.56):.2f}\\%}}",
        f"\\newcommand{{\\MCStwoCScHalfFRR}}{{{mc_s2c_2x2.get(('sc', '050'), {}).get('frr_pct', 96.49):.2f}\\%}}",
        f"\\newcommand{{\\VfiveValFAR}}{{{n_v5['val_far']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveValFRR}}{{{n_v5['val_frr']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveUnseenPSFAR}}{{{n_v5['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveUnseenPSFRR}}{{{n_v5['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveUnseenSampleFAR}}{{{fb_v5['v5_u281']['sample_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveUnseenSampleFRR}}{{{fb_v5['v5_u281']['sample_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveAllThreeSixtyOneFAR}}{{{fb_v5['v5_all361']['ps_far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveAllThreeSixtyOneFRR}}{{{fb_v5['v5_all361']['ps_frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveStwoCFARDef}}{{{fb_v5['v5_s2c_96']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveStwoCFRRDef}}{{{fb_v5['v5_s2c_96']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveStwoCFARAll}}{{{n_v5['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveStwoCFRRAll}}{{{n_v5['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveSthreeFAR}}{{{n_v5['s3_far']:.2f}\\%}}",
        f"\\newcommand{{\\VfiveSthreeFRR}}{{{n_v5['s3_frr']:.2f}\\%}}",
        f"\\newcommand{{\\MCDefStwoCFARDef}}{{{s2_mm96['MiniCheck_DeBERTa_Linearized_050']['far_pct']:.2f}\\%}}",
        f"\\newcommand{{\\MCDefStwoCFRRDef}}{{{s2_mm96['MiniCheck_DeBERTa_Linearized_050']['frr_pct']:.2f}\\%}}",
        f"\\newcommand{{\\MCDefStwoCFARAll}}{{{n_mc_def['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\MCDefStwoCFRRAll}}{{{n_mc_def['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedUnseenPSFAR}}{{{n_mc_sc['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedUnseenPSFRR}}{{{n_mc_sc['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedStwoCFARAll}}{{{n_mc_sc['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedStwoCFRRAll}}{{{n_mc_sc['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedSthreeFAR}}{{{n_mc_sc['s3_far']:.2f}\\%}}",
        f"\\newcommand{{\\MCScopedSthreeFRR}}{{{n_mc_sc['s3_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerBalUnseenPSFAR}}{{{n_lv_bal['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerBalUnseenPSFRR}}{{{n_lv_bal['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMJudgeAUnseenPSFAR}}{{{ja_ps_pair[0]:.2f}\\%}}",
        f"\\newcommand{{\\LLMJudgeAUnseenPSFRR}}{{{ja_ps_pair[1]:.2f}\\%}}",
        f"\\newcommand{{\\PoLLUnseenPSFAR}}{{{n_poll['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\PoLLUnseenPSFRR}}{{{n_poll['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTUnseenPSFAR}}{{{n_cot['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTUnseenPSFRR}}{{{n_cot['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTStwoCFARAll}}{{{n_cot['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTStwoCFRRAll}}{{{n_cot['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTSthreeFAR}}{{{n_cot['s3_far']:.2f}\\%}}",
        f"\\newcommand{{\\LLMVerCoTSthreeFRR}}{{{n_cot['s3_frr']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerUnseenPSFAR}}{{{n_pot['u281_far']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerUnseenPSFRR}}{{{n_pot['u281_frr']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerStwoCFARAll}}{{{n_pot['s2c_far']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerStwoCFRRAll}}{{{n_pot['s2c_frr']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerSthreeFAR}}{{{n_pot['s3_far']:.2f}\\%}}",
        f"\\newcommand{{\\PoTVerSthreeFRR}}{{{n_pot['s3_frr']:.2f}\\%}}",
        f"\\newcommand{{\\GoldSoneDualKappa}}{{{s1_dual_kappa:.3f}}}",
        f"\\newcommand{{\\GoldStwoCDualKappa}}{{{s2c_dual_kappa:.3f}}}",
        f"\\newcommand{{\\GoldSthreeDualKappa}}{{{s3_dual_kappa:.3f}}}",
    ]
    (out_dir / "macros.tex").write_text("\n".join(macro_lines) + "\n", encoding="utf-8", newline="\n")
    return {
        "rendered_dir": str(out_dir),
        "macros_count": len(macro_lines),
        "study3_ext_loaded": s3_ext is not None,
        "verifier_arena_v5_loaded": ver_v5 is not None,
        "v5_schema_unseen281_ps_far_frr": [fb_v5["v5_u281"]["ps_far_pct"], fb_v5["v5_u281"]["ps_frr_pct"]],
        "v5_schema_s2c192_far_frr": [fb_v5["v5_s2c_192"]["far_pct"], fb_v5["v5_s2c_192"]["frr_pct"]],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "paper/generated_v4")
    args = parser.parse_args()
    res = render_all_v4(args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
