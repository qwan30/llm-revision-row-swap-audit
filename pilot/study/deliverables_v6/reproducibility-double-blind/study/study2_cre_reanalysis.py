from __future__ import annotations

import argparse
import itertools
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

import analyze_v2
import grade
import models_adapter
import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4
import study2_substrate

HERE = Path(__file__).resolve().parent
V4_DIR = HERE / "evidence/v4_deconfounded"


def exact_paired_sign_flip_p(diffs: list[float]) -> float:
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) == 0:
        return 1.0
    if len(nz) <= 20:
        obs = abs(float(np.sum(nz)))
        k = len(nz)
        exceed = sum(
            1
            for signs in itertools.product((-1.0, 1.0), repeat=k)
            if abs(float(np.dot(nz, signs))) >= obs - 1e-12
        )
        return float(exceed / (1 << k))
    return float(analyze_v2.paired_sign_flip_permutation_p(diffs))


def exact_balanced_crossed_reml(mat_bm: np.ndarray, margin_pp: float = 5.0) -> dict:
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
        se_reml = 0.0
        df_reml = float(df_b)
    else:
        regime, sb2_hat, sm2_hat, se2_hat = max(candidates, key=lambda x: reml_ll(x[1], x[2], x[3]))
        se_reml = math.sqrt(max(0.0, sb2_hat / B + sm2_hat / M + se2_hat / (B * M)))
        if regime == "interior":
            lin = ms_b + ms_m - ms_e
            den = (ms_b ** 2) / df_b + (ms_m ** 2) / df_m + (ms_e ** 2) / df_e
            df_reml = (lin ** 2) / den if den > 1e-20 else float(df_b)
        elif regime == "sb2=0":
            df_reml = float(df_m)
        elif regime == "sm2=0":
            df_reml = float(df_b)
        else:
            df_reml = float(df_b + df_m + df_e)

    t_crit = float(stats.t.ppf(0.975, df=df_reml))
    p_reml = float(2.0 * stats.t.sf(abs(grand / se_reml), df=df_reml)) if se_reml > 1e-15 else 1.0
    m_frac = margin_pp / 100.0
    if se_reml > 1e-15:
        p_gt_neg = float(stats.t.sf((m_frac + grand) / se_reml, df=df_reml))
        p_lt_pos = float(stats.t.sf((m_frac - grand) / se_reml, df=df_reml))
        tost_p = max(p_gt_neg, p_lt_pos)
    else:
        p_gt_neg = 0.0 if grand > -m_frac else 1.0
        p_lt_pos = 0.0 if grand < m_frac else 1.0
        tost_p = max(p_gt_neg, p_lt_pos)

    return {
        "reml_regime": regime,
        "mean_pp": round(grand * 100.0, 2),
        "cre_se_pp": round(se_reml * 100.0, 3),
        "cre_satt_df": round(df_reml, 2),
        "cre_t95_pp": [
            round((grand - t_crit * se_reml) * 100.0, 2),
            round((grand + t_crit * se_reml) * 100.0, 2),
        ],
        "cre_p": round(p_reml, 6),
        "cre_non_harm_5pp_p": round(p_lt_pos, 6),
        "cre_tost_5pp_p": round(tost_p, 6),
    }


def paired_summary_cre(
    block_vals: dict[str, float],
    block_dom: dict[str, str],
    mat_bm: np.ndarray | None = None,
) -> dict:
    bkeys = sorted(block_vals.keys())
    diffs = [block_vals[g] for g in bkeys]
    arr = np.asarray(diffs, dtype=float)
    est = float(np.mean(arr))
    se_b = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    t_b = float(stats.t.ppf(0.975, df=max(1, len(arr) - 1)))
    perm_p = exact_paired_sign_flip_p(diffs)
    wil_p = analyze_v2.exact_integer_wilcoxon(diffs)[1]

    by_d: dict[str, list[float]] = defaultdict(list)
    for g, d in zip(bkeys, diffs):
        by_d[block_dom[g]].append(d)
    d_means = [mean(by_d[d]) for d in sorted(by_d.keys())]
    arr_d = np.asarray(d_means, dtype=float)
    est_d = float(np.mean(arr_d))
    se_d = float(np.std(arr_d, ddof=1) / math.sqrt(len(arr_d))) if len(arr_d) > 1 else 0.0
    t_d = float(stats.t.ppf(0.975, df=max(1, len(arr_d) - 1)))
    exact_d_p = study1_sensitivity_v4.exact_sign_flip_p(d_means)
    tost_5 = study1_sensitivity_v4.tost_equivalence(diffs, margin_pp=5.0)
    tost_5["tost_5pp_equivalence_established"] = bool(tost_5["tost_p"] < 0.05)
    tost_5["non_harm_5pp_established"] = bool(tost_5["non_harm_upper_bound_lt_pos_margin_p"] < 0.05)

    out = {
        "n_blocks": len(bkeys),
        "n_domains": len(d_means),
        "estimate_pp": round(est * 100.0, 2),
        "block_se_pp": round(se_b * 100.0, 3),
        "block_t95_pp": [round((est - t_b * se_b) * 100.0, 2), round((est + t_b * se_b) * 100.0, 2)],
        "wilcoxon_p": round(float(wil_p), 6),
        "permutation_p": round(float(perm_p), 6),
        "domain_mean_pp": round(est_d * 100.0, 2),
        "domain_se_pp": round(se_d * 100.0, 3),
        "domain_t95_pp": [round((est_d - t_d * se_d) * 100.0, 2), round((est_d + t_d * se_d) * 100.0, 2)],
        "domain_exact_signflip_p": round(float(exact_d_p), 6),
        "tost_block_5pp": tost_5,
    }
    if mat_bm is not None:
        out["crossed_block_model_reml"] = exact_balanced_crossed_reml(mat_bm)
    return out


def apply_holm_cre(items: list[dict]) -> None:
    pvals = [it["permutation_p"] for it in items]
    holm, bh = analyze_v2.adjust_pvalues(pvals)
    for it, hp, bq in zip(items, holm, bh):
        it["holm_p"] = round(hp, 6)
        it["bh_q"] = round(bq, 6)
    if all("crossed_block_model_reml" in it for it in items):
        cre_pvals = [it["crossed_block_model_reml"]["cre_p"] for it in items]
        cre_holm, cre_bh = analyze_v2.adjust_pvalues(cre_pvals)
        for it, chp, cbq in zip(items, cre_holm, cre_bh):
            it["crossed_block_model_reml"]["cre_holm_p"] = round(chp, 6)
            it["crossed_block_model_reml"]["cre_bh_q"] = round(cbq, 6)


def summarize_2a_endpoint(
    block_cell_vals: dict[str, dict[tuple[str, str], list[float]]],
    bm_cell_mats: dict[tuple[str, str], np.ndarray],
    block_dom: dict[str, str],
) -> dict:
    bmeans = {
        g: {cell: mean(vals) for cell, vals in cm.items()}
        for g, cm in block_cell_vals.items()
    }
    pool_ds = lambda ds: sum(bm_cell_mats[(ds, ts)] for ts in study2_runner_v4.TABLE_SIZES) / 3.0
    pool_sz = lambda sz: sum(bm_cell_mats[(ds, sz)] for ds in study2_runner_v4.DRAFT_STATES) / 3.0

    c_stale_ph = paired_summary_cre(
        {g: mean(bmeans[g][("stale", ts)] - bmeans[g][("placeholder", ts)] for ts in study2_runner_v4.TABLE_SIZES) for g in bmeans},
        block_dom,
        pool_ds("stale") - pool_ds("placeholder"),
    )
    c_ph_pres = paired_summary_cre(
        {g: mean(bmeans[g][("placeholder", ts)] - bmeans[g][("preserve", ts)] for ts in study2_runner_v4.TABLE_SIZES) for g in bmeans},
        block_dom,
        pool_ds("placeholder") - pool_ds("preserve"),
    )
    c_16_8 = paired_summary_cre(
        {g: mean(bmeans[g][(ds, "16row")] - bmeans[g][(ds, "8row")] for ds in study2_runner_v4.DRAFT_STATES) for g in bmeans},
        block_dom,
        pool_sz("16row") - pool_sz("8row"),
    )
    c_8_3 = paired_summary_cre(
        {g: mean(bmeans[g][(ds, "8row")] - bmeans[g][(ds, "3row")] for ds in study2_runner_v4.DRAFT_STATES) for g in bmeans},
        block_dom,
        pool_sz("8row") - pool_sz("3row"),
    )
    confirmatory_m4 = [
        {"contrast": "Stale - Placeholder (Pooled across 3/8/16 rows)", **c_stale_ph},
        {"contrast": "Placeholder - Preserve (Pooled across 3/8/16 rows)", **c_ph_pres},
        {"contrast": "16-row - 8-row (Pooled across draft states)", **c_16_8},
        {"contrast": "8-row - 3-row (Pooled across draft states)", **c_8_3},
    ]
    apply_holm_cre(confirmatory_m4)

    diagnostics = {
        "16-row - 3-row (Pooled across draft states)": paired_summary_cre(
            {g: mean(bmeans[g][(ds, "16row")] - bmeans[g][(ds, "3row")] for ds in study2_runner_v4.DRAFT_STATES) for g in bmeans},
            block_dom,
            pool_sz("16row") - pool_sz("3row"),
        ),
        "Stale - Placeholder at 3-row": paired_summary_cre(
            {g: bmeans[g][("stale", "3row")] - bmeans[g][("placeholder", "3row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("stale", "3row")] - bm_cell_mats[("placeholder", "3row")],
        ),
        "Stale - Placeholder at 8-row": paired_summary_cre(
            {g: bmeans[g][("stale", "8row")] - bmeans[g][("placeholder", "8row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("stale", "8row")] - bm_cell_mats[("placeholder", "8row")],
        ),
        "Stale - Placeholder at 16-row": paired_summary_cre(
            {g: bmeans[g][("stale", "16row")] - bmeans[g][("placeholder", "16row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("stale", "16row")] - bm_cell_mats[("placeholder", "16row")],
        ),
        "Placeholder - Preserve at 16-row": paired_summary_cre(
            {g: bmeans[g][("placeholder", "16row")] - bmeans[g][("preserve", "16row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("placeholder", "16row")] - bm_cell_mats[("preserve", "16row")],
        ),
        "16-row - 8-row at Placeholder": paired_summary_cre(
            {g: bmeans[g][("placeholder", "16row")] - bmeans[g][("placeholder", "8row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("placeholder", "16row")] - bm_cell_mats[("placeholder", "8row")],
        ),
        "16-row - 3-row at Preserve": paired_summary_cre(
            {g: bmeans[g][("preserve", "16row")] - bmeans[g][("preserve", "3row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("preserve", "16row")] - bm_cell_mats[("preserve", "3row")],
        ),
        "16-row - 3-row at Placeholder": paired_summary_cre(
            {g: bmeans[g][("placeholder", "16row")] - bmeans[g][("placeholder", "3row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("placeholder", "16row")] - bm_cell_mats[("placeholder", "3row")],
        ),
        "16-row - 3-row at Stale": paired_summary_cre(
            {g: bmeans[g][("stale", "16row")] - bmeans[g][("stale", "3row")] for g in bmeans},
            block_dom,
            bm_cell_mats[("stale", "16row")] - bm_cell_mats[("stale", "3row")],
        ),
        "Draft_Stale x Size_16_vs_3 Interaction": paired_summary_cre(
            {
                g: (bmeans[g][("stale", "16row")] - bmeans[g][("stale", "3row")])
                - (bmeans[g][("placeholder", "16row")] - bmeans[g][("placeholder", "3row")])
                for g in bmeans
            },
            block_dom,
            (bm_cell_mats[("stale", "16row")] - bm_cell_mats[("stale", "3row")])
            - (bm_cell_mats[("placeholder", "16row")] - bm_cell_mats[("placeholder", "3row")]),
        ),
    }
    return {
        "confirmatory_contrasts_m4": confirmatory_m4,
        "diagnostic_contrasts": diagnostics,
    }


S1_DATASET_NAMES_RE = re.compile(r"\b(?:SciFact|NFCorpus|ArguAna|FiQA-2018|FiQA|SCIDOCS|Quora)\b", re.I)


def _score_and_extract_single_metric(raw_revision: str, targets: list[dict], rows: list[dict]) -> tuple[dict[str, str], dict[str, dict | None]]:
    cleaned = grade.strip_ids(raw_revision)
    masked = S1_DATASET_NAMES_RE.sub("OTHER_BENCHMARK", cleaned)
    target_ds = str(targets[0]["dataset"])
    bound_text = re.sub(fr"\b{re.escape(target_ds)}\b", "SciFact", masked, flags=re.I)

    def _bind_row(r: dict) -> dict:
        base = grade.row_without_ids(r)
        r_ds = str(r["dataset"])
        return {**base, "dataset": "SciFact" if r_ds.lower() == target_ds.lower() else "NFCorpus"}

    t_bound = [_bind_row(t) for t in targets]
    r_bound = [_bind_row(r) for r in rows]
    parsed = grade.initial_assertions(bound_text, t_bound, r_bound)
    labels = {
        orig_t["method"]: grade.classify(parsed["claims"].get(bt["method"]), bt, r_bound)
        for orig_t, bt in zip(targets, t_bound)
    }
    claims = {orig_t["method"]: parsed["claims"].get(bt["method"]) for orig_t, bt in zip(targets, t_bound)}
    return labels, claims


def run_study2_cre_reanalysis(out_json: Path = V4_DIR / "study2-cre-reanalysis.json") -> dict:
    cases = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    held_blocks = [b for b in cases if b["split_role"] == "sealed_heldout"]
    block_dom = {b["group"]: b["subforum"] for b in held_blocks}
    gen_cache = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))

    blocks_2a = sorted([b for b in held_blocks if b["block_index"] in (3, 4)], key=lambda x: x["group"])
    blocks_2a_by_g = {b["group"]: b for b in blocks_2a}
    b2a_idx = {b["group"]: i for i, b in enumerate(blocks_2a)}
    fam_idx = {f: i for i, f in enumerate(models_adapter.MODEL_FAMILIES)}

    bg1_visibility_by_size: dict[str, set[int]] = defaultdict(set)
    for b in blocks_2a:
        ids_3 = {r["result_id"] for r in b["factorial_2a_tables"]["3row"]}
        ids_8 = {r["result_id"] for r in b["factorial_2a_tables"]["8row"]}
        ids_16 = {r["result_id"] for r in b["factorial_2a_tables"]["16row"]}
        if not (ids_3 < ids_8 < ids_16):
            raise ValueError(f"Non-nested Study 2A tables in {b['group']}")
        stale_rids = {r["result_id"] for r in b["neutral_stale_rows"]}
        for sz, rset in (("3row", ids_3), ("8row", ids_8), ("16row", ids_16)):
            bg1_visibility_by_size[sz].add(len(stale_rids & rset))

    drift_counts = Counter()
    any_error_drift_examples = []
    misattributed_drift_examples = []
    for key in sorted(k for k in gen_cache if k.startswith("2A::")):
        _, g, _, _, _ = key.split("::")
        b = blocks_2a_by_g[g]
        raw_rev = gen_cache[key]["revision"]
        cleaned = grade.strip_ids(raw_rev)
        l16_map, _ = _score_and_extract_single_metric(raw_rev, b["targets"], b["factorial_2a_tables"]["16row"])

        disp_by_m: dict[str, dict[str, str]] = defaultdict(dict)
        fixed_by_m: dict[str, dict[str, str]] = defaultdict(dict)
        for sz in study2_runner_v4.TABLE_SIZES:
            ls_map, _ = _score_and_extract_single_metric(raw_rev, b["targets"], b["factorial_2a_tables"][sz])
            for t in b["targets"]:
                m = t["method"]
                disp_by_m[m][sz] = ls_map[m]
                fixed_by_m[m][sz] = l16_map[m]

        drift_counts["revisions"] += 1
        for t in b["targets"]:
            m = t["method"]
            lvls = [disp_by_m[m][sz] for sz in study2_runner_v4.TABLE_SIZES]
            flvls = [fixed_by_m[m][sz] for sz in study2_runner_v4.TABLE_SIZES]
            drift_counts["claims"] += 1
            sub_drift = len(set(lvls)) > 1
            mis_drift = len({x == "misattributed" for x in lvls}) > 1
            err_drift = len({x != "correct" for x in lvls}) > 1
            fix_drift = len(set(flvls)) > 1
            drift_counts["subtype_5way_drift"] += int(sub_drift)
            drift_counts["misattributed_drift"] += int(mis_drift)
            drift_counts["any_error_drift"] += int(err_drift)
            drift_counts["fixed16_drift"] += int(fix_drift)
            if err_drift:
                any_error_drift_examples.append({
                    "trial_key": key,
                    "method": m,
                    "labels_by_table_size": disp_by_m[m],
                    "fixed16_label": flvls[0],
                    "blinded_prose": cleaned,
                })
            if mis_drift and len(misattributed_drift_examples) < 8:
                misattributed_drift_examples.append({
                    "trial_key": key,
                    "method": m,
                    "labels_by_table_size": disp_by_m[m],
                    "fixed16_label": flvls[0],
                    "blinded_prose": cleaned,
                })

    endpoint_names_2a = (
        "fixed16_any_error",
        "fixed16_reference_swap",
        "exact_stale_bg1_retention",
        "displayed_non_stale_row_copy",
        "unseen_16row_coincidence",
        "displayed_table_any_error",
        "displayed_table_misattributed",
    )
    ep_block_vals: dict[str, dict[str, dict[tuple[str, str], list[float]]]] = {
        ep: defaultdict(lambda: defaultdict(list)) for ep in endpoint_names_2a
    }
    ep_bm_mats: dict[str, dict[tuple[str, str], np.ndarray]] = {
        ep: {
            (ds, ts): np.zeros((len(blocks_2a), len(models_adapter.MODEL_FAMILIES)))
            for ds in study2_runner_v4.DRAFT_STATES
            for ts in study2_runner_v4.TABLE_SIZES
        }
        for ep in endpoint_names_2a
    }
    cells_2a_raw: dict[tuple[str, str], Counter] = defaultdict(Counter)

    for b in blocks_2a:
        g = b["group"]
        bi = b2a_idx[g]
        r16 = b["factorial_2a_tables"]["16row"]
        stale_scores = {r["score"] for r in b["neutral_stale_rows"]}
        for ds in study2_runner_v4.DRAFT_STATES:
            for ts in study2_runner_v4.TABLE_SIZES:
                shown = b["factorial_2a_tables"][ts]
                c_acc = cells_2a_raw[(ds, ts)]
                for fam in models_adapter.MODEL_FAMILIES:
                    mi = fam_idx[fam]
                    raw_rev = gen_cache[f"2A::{g}::{ds}::{ts}::{fam}"]["revision"]
                    l16_map, c16_map = _score_and_extract_single_metric(raw_rev, b["targets"], r16)
                    ls_map, _ = _score_and_extract_single_metric(raw_rev, b["targets"], shown)
                    c_acc["revisions"] += 1
                    rev_ep_sums: Counter = Counter()
                    for t in b["targets"]:
                        m = t["method"]
                        c16 = c16_map.get(m)
                        l16 = l16_map[m]
                        ls = ls_map[m]

                        is_f16_err = l16 != "correct"
                        is_f16_swap = l16 == "misattributed"
                        is_disp_err = ls != "correct"
                        is_disp_mis = ls == "misattributed"

                        num = c16.get("number") if c16 else None
                        sc = c16.get("scale") if c16 else None
                        in_bg1 = bool(
                            num is not None
                            and any(grade.numeric_match(num, sv, sc, require_full_precision=False) for sv in stale_scores)
                        )
                        in_shown = bool(
                            num is not None
                            and any(grade.numeric_match(num, sr["score"], sc, require_full_precision=False) for sr in shown)
                        )
                        in_r16 = bool(
                            num is not None
                            and any(grade.numeric_match(num, sr["score"], sc, require_full_precision=False) for sr in r16)
                        )
                        matches_target_num = bool(
                            num is not None
                            and grade.numeric_match(num, t["score"], sc, require_full_precision=False)
                        )

                        swap_bg1 = is_f16_swap and in_bg1
                        swap_disp_non_stale = is_f16_swap and (not in_bg1) and in_shown
                        swap_unseen16 = is_f16_swap and (not in_bg1) and (not in_shown) and in_r16
                        if is_f16_swap != (swap_bg1 or swap_disp_non_stale or swap_unseen16):
                            raise AssertionError(f"Non-exhaustive swap partition in {g} {ds} {ts} {fam} {m}")

                        wrong_val = bool(
                            num is not None
                            and not grade.numeric_match(num, t["score"], sc, require_full_precision=True)
                        )
                        wv_bg1 = wrong_val and in_bg1
                        wv_disp_non_stale = wrong_val and (not in_bg1) and in_shown
                        wv_unseen16 = wrong_val and (not in_bg1) and (not in_shown) and in_r16
                        wv_outside16 = wrong_val and (not in_bg1) and (not in_shown) and (not in_r16)

                        c_acc["claims"] += 1
                        c_acc["fixed16_correct"] += int(l16 == "correct")
                        c_acc["fixed16_any_error"] += int(is_f16_err)
                        c_acc["fixed16_reference_swap"] += int(is_f16_swap)
                        c_acc["fixed16_ambiguous"] += int(l16 == "ambiguous")
                        c_acc["fixed16_omitted"] += int(l16 == "omitted")
                        c_acc["fixed16_other_error"] += int(l16 == "other_error")
                        c_acc["displayed_any_error"] += int(is_disp_err)
                        c_acc["displayed_misattributed"] += int(is_disp_mis)
                        c_acc["exact_stale_bg1_retention"] += int(swap_bg1)
                        c_acc["displayed_non_stale_row_copy"] += int(swap_disp_non_stale)
                        c_acc["displayed_non_stale_wrong_value_copy"] += int(swap_disp_non_stale and not matches_target_num)
                        c_acc["displayed_target_value_wrong_scope"] += int(swap_disp_non_stale and matches_target_num)
                        c_acc["unseen_16row_coincidence"] += int(swap_unseen16)
                        c_acc["wv_total"] += int(wrong_val)
                        c_acc["wv_bg1"] += int(wv_bg1)
                        c_acc["wv_disp_non_stale"] += int(wv_disp_non_stale)
                        c_acc["wv_unseen16"] += int(wv_unseen16)
                        c_acc["wv_outside16"] += int(wv_outside16)

                        vals_map = {
                            "fixed16_any_error": float(is_f16_err),
                            "fixed16_reference_swap": float(is_f16_swap),
                            "exact_stale_bg1_retention": float(swap_bg1),
                            "displayed_non_stale_row_copy": float(swap_disp_non_stale),
                            "unseen_16row_coincidence": float(swap_unseen16),
                            "displayed_table_any_error": float(is_disp_err),
                            "displayed_table_misattributed": float(is_disp_mis),
                        }
                        for ep_k, ep_v in vals_map.items():
                            ep_block_vals[ep_k][g][(ds, ts)].append(ep_v)
                            rev_ep_sums[ep_k] += ep_v

                    n_t = max(1, len(b["targets"]))
                    for ep_k in endpoint_names_2a:
                        ep_bm_mats[ep_k][(ds, ts)][bi, mi] = rev_ep_sums[ep_k] / n_t

    cells_2a = {}
    for ds in study2_runner_v4.DRAFT_STATES:
        for ts in study2_runner_v4.TABLE_SIZES:
            st = cells_2a_raw[(ds, ts)]
            n = st["claims"]
            cells_2a[f"{ds}__{ts}"] = {
                "revisions": st["revisions"],
                "claims": n,
                "fixed16_correct": st["fixed16_correct"],
                "fixed16_any_error": st["fixed16_any_error"],
                "fixed16_any_error_pct": round(st["fixed16_any_error"] / n * 100.0, 2),
                "fixed16_reference_swap": st["fixed16_reference_swap"],
                "fixed16_reference_swap_pct": round(st["fixed16_reference_swap"] / n * 100.0, 2),
                "exact_stale_bg1_retention": st["exact_stale_bg1_retention"],
                "exact_stale_bg1_retention_pct": round(st["exact_stale_bg1_retention"] / n * 100.0, 2),
                "displayed_non_stale_row_copy": st["displayed_non_stale_row_copy"],
                "displayed_non_stale_row_copy_pct": round(st["displayed_non_stale_row_copy"] / n * 100.0, 2),
                "displayed_non_stale_wrong_value_copy": st["displayed_non_stale_wrong_value_copy"],
                "displayed_target_value_wrong_scope": st["displayed_target_value_wrong_scope"],
                "unseen_16row_coincidence": st["unseen_16row_coincidence"],
                "unseen_16row_coincidence_pct": round(st["unseen_16row_coincidence"] / n * 100.0, 2),
                "fixed16_ambiguous": st["fixed16_ambiguous"],
                "fixed16_omitted": st["fixed16_omitted"],
                "fixed16_other_error": st["fixed16_other_error"],
                "displayed_any_error": st["displayed_any_error"],
                "displayed_any_error_pct": round(st["displayed_any_error"] / n * 100.0, 2),
                "displayed_misattributed": st["displayed_misattributed"],
                "displayed_misattributed_pct": round(st["displayed_misattributed"] / n * 100.0, 2),
                "qualifier_agnostic_wrong_value_partition": {
                    "wrong_value_total": st["wv_total"],
                    "bg1_stale_seed": st["wv_bg1"],
                    "bg1_stale_seed_pct": round(st["wv_bg1"] / n * 100.0, 2),
                    "displayed_non_stale_row": st["wv_disp_non_stale"],
                    "displayed_non_stale_row_pct": round(st["wv_disp_non_stale"] / n * 100.0, 2),
                    "unseen_16row_coincidence": st["wv_unseen16"],
                    "outside_16row": st["wv_outside16"],
                },
            }

    endpoints_2a = {
        ep: summarize_2a_endpoint(ep_block_vals[ep], ep_bm_mats[ep], block_dom)
        for ep in endpoint_names_2a
    }

    held_sorted = sorted(held_blocks, key=lambda x: x["group"])
    b2b_idx = {b["group"]: i for i, b in enumerate(held_sorted)}
    block_2b_pooled: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bm_2b_mats = {
        pc: np.zeros((len(held_sorted), len(models_adapter.MODEL_FAMILIES)))
        for pc in study2_runner_v4.PROX_SIGN_CELLS
    }
    block_2b_method: dict[str, dict[str, dict[str, list[float]]]] = {
        "BM25": defaultdict(lambda: defaultdict(list)),
        "BM25 + RM3": defaultdict(lambda: defaultdict(list)),
    }
    method_cell_counts: dict[str, dict[str, Counter]] = {
        "BM25": defaultdict(Counter),
        "BM25 + RM3": defaultdict(Counter),
    }

    for b in held_sorted:
        g = b["group"]
        bi = b2b_idx[g]
        for pc in study2_runner_v4.PROX_SIGN_CELLS:
            rs = b["factorial_2b_tables"][pc]
            for fam in models_adapter.MODEL_FAMILIES:
                mi = fam_idx[fam]
                raw_rev = gen_cache[f"2B::{g}::{pc}::{fam}"]["revision"]
                lbl_map, _ = _score_and_extract_single_metric(raw_rev, b["targets"], rs)
                mis_k = 0
                for t in b["targets"]:
                    m = t["method"]
                    lbl = lbl_map[m]
                    is_mis = lbl == "misattributed"
                    is_err = lbl != "correct"
                    block_2b_method[m][g][pc].append(float(is_mis))
                    mc = method_cell_counts[m][pc]
                    mc["claims"] += 1
                    mc["correct"] += int(not is_err)
                    mc["misattributed"] += int(is_mis)
                    mc["any_error"] += int(is_err)
                    mis_k += int(is_mis)
                rate = mis_k / max(1, len(b["targets"]))
                block_2b_pooled[g][pc].append(rate)
                bm_2b_mats[pc][bi, mi] = rate

    b2b_means = {g: {pc: mean(v) for pc, v in cm.items()} for g, cm in block_2b_pooled.items()}
    nf_mat = 0.5 * (bm_2b_mats["near_pos"] + bm_2b_mats["near_neg"]) - 0.5 * (bm_2b_mats["far_pos"] + bm_2b_mats["far_neg"])
    sg_mat = 0.5 * (bm_2b_mats["near_pos"] + bm_2b_mats["far_pos"]) - 0.5 * (bm_2b_mats["near_neg"] + bm_2b_mats["far_neg"])
    ix_mat = (bm_2b_mats["near_pos"] - bm_2b_mats["far_pos"]) - (bm_2b_mats["near_neg"] - bm_2b_mats["far_neg"])

    family_2b = [
        {
            "contrast": "Near - Far (Within-Block, Matched Row Order & Neutral Draft)",
            **paired_summary_cre(
                {
                    g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["near_neg"])
                    - 0.5 * (b2b_means[g]["far_pos"] + b2b_means[g]["far_neg"])
                    for g in b2b_means
                },
                block_dom,
                nf_mat,
            ),
        },
        {
            "contrast": "Sign (+) - (-) (Within-Block Common Support)",
            **paired_summary_cre(
                {
                    g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["far_pos"])
                    - 0.5 * (b2b_means[g]["near_neg"] + b2b_means[g]["far_neg"])
                    for g in b2b_means
                },
                block_dom,
                sg_mat,
            ),
        },
        {
            "contrast": "Proximity x Sign Interaction (Near-Far)_+ - (Near-Far)_-",
            **paired_summary_cre(
                {
                    g: (b2b_means[g]["near_pos"] - b2b_means[g]["far_pos"])
                    - (b2b_means[g]["near_neg"] - b2b_means[g]["far_neg"])
                    for g in b2b_means
                },
                block_dom,
                ix_mat,
            ),
        },
    ]
    apply_holm_cre(family_2b)

    per_method_2b = {}
    for m_name, gap_key in (("BM25", "bm25"), ("BM25 + RM3", "rm3")):
        mm = {g: {pc: mean(v) for pc, v in cm.items()} for g, cm in block_2b_method[m_name].items()}
        near_buckets = Counter()
        far_buckets = Counter()
        opp_near_diffs: dict[str, float] = {}
        aligned_blocks: list[str] = []
        inverted_blocks: list[str] = []
        pos_pos_blocks: list[str] = []
        neg_neg_blocks: list[str] = []
        obs_near_48: list[dict] = []
        obs_all_96: list[dict] = []

        for b in held_sorted:
            g = b["group"]
            g_np = float(b["gaps"]["near_pos"][gap_key])
            g_nn = float(b["gaps"]["near_neg"][gap_key])
            g_fp = float(b["gaps"]["far_pos"][gap_key])
            g_fn = float(b["gaps"]["far_neg"][gap_key])
            s_np = 1 if g_np > 0 else (-1 if g_np < 0 else 0)
            s_nn = 1 if g_nn > 0 else (-1 if g_nn < 0 else 0)
            s_fp = 1 if g_fp > 0 else (-1 if g_fp < 0 else 0)
            s_fn = 1 if g_fn > 0 else (-1 if g_fn < 0 else 0)

            near_buckets[(s_np, s_nn)] += 1
            far_buckets[(s_fp, s_fn)] += 1
            if (s_np, s_nn) == (1, -1):
                aligned_blocks.append(g)
                opp_near_diffs[g] = mm[g]["near_pos"] - mm[g]["near_neg"]
            elif (s_np, s_nn) == (-1, 1):
                inverted_blocks.append(g)
                opp_near_diffs[g] = mm[g]["near_neg"] - mm[g]["near_pos"]
            elif (s_np, s_nn) == (1, 1):
                pos_pos_blocks.append(g)
            elif (s_np, s_nn) == (-1, -1):
                neg_neg_blocks.append(g)

            for pc, a_sgn, r_gap in (
                ("near_pos", "+", g_np),
                ("near_neg", "-", g_nn),
                ("far_pos", "+", g_fp),
                ("far_neg", "-", g_fn),
            ):
                item = {
                    "block_id": g,
                    "cell": pc,
                    "assigned_sign": a_sgn,
                    "realized_gap": r_gap,
                }
                obs_all_96.append(item)
                if pc.startswith("near_"):
                    obs_near_48.append(item)

        inv_near_48 = sum(1 for row in obs_near_48 if (1 if row["assigned_sign"] == "+" else -1) * row["realized_gap"] < 0)
        inv_all_96 = sum(1 for row in obs_all_96 if (1 if row["assigned_sign"] == "+" else -1) * row["realized_gap"] < 0)

        m_cells = {}
        for pc in study2_runner_v4.PROX_SIGN_CELLS:
            st = method_cell_counts[m_name][pc]
            m_cells[pc] = {
                "claims": st["claims"],
                "correct": st["correct"],
                "misattributed": st["misattributed"],
                "any_error": st["any_error"],
                "misattributed_pct": round(st["misattributed"] / st["claims"] * 100.0, 2),
                "any_error_pct": round(st["any_error"] / st["claims"] * 100.0, 2),
            }

        per_method_2b[m_name] = {
            "cells": m_cells,
            "near_realized_sign_buckets": {
                "pos_neg_aligned": near_buckets[(1, -1)],
                "neg_pos_inverted": near_buckets[(-1, 1)],
                "pos_pos_same_sign": near_buckets[(1, 1)],
                "neg_neg_same_sign": near_buckets[(-1, -1)],
            },
            "far_realized_sign_buckets": {
                "pos_neg_aligned": far_buckets[(1, -1)],
                "neg_pos_inverted": far_buckets[(-1, 1)],
                "pos_pos_same_sign": far_buckets[(1, 1)],
                "neg_neg_same_sign": far_buckets[(-1, -1)],
            },
            "near_sign_inversions_out_of_48": inv_near_48,
            "all_cells_sign_inversions_out_of_96": inv_all_96,
            "aligned_near_blocks": aligned_blocks,
            "inverted_near_blocks": inverted_blocks,
            "same_sign_pos_pos_near_blocks": pos_pos_blocks,
            "same_sign_neg_neg_near_blocks": neg_neg_blocks,
            "near_minus_far": paired_summary_cre(
                {
                    g: 0.5 * (mm[g]["near_pos"] + mm[g]["near_neg"])
                    - 0.5 * (mm[g]["far_pos"] + mm[g]["far_neg"])
                    for g in mm
                },
                block_dom,
            ),
            "nominal_sign_pos_minus_neg": paired_summary_cre(
                {
                    g: 0.5 * (mm[g]["near_pos"] + mm[g]["far_pos"])
                    - 0.5 * (mm[g]["near_neg"] + mm[g]["far_neg"])
                    for g in mm
                },
                block_dom,
            ),
            "near_only_nominal_pos_minus_neg": paired_summary_cre(
                {g: mm[g]["near_pos"] - mm[g]["near_neg"] for g in mm},
                block_dom,
            ),
            "opposite_realized_sign_near_subset": paired_summary_cre(opp_near_diffs, block_dom),
            "realized_gap_observations_near_48": obs_near_48,
            "realized_gap_observations_all_96": obs_all_96,
        }

    by_block_row_indices: dict[str, list[int]] = {}
    slot_blocks: dict[int, list[tuple[str, int, float]]] = defaultdict(list)
    within_vars: list[float] = []
    for b in held_sorted:
        g = b["group"]
        s_idx = study2_substrate.SUBFORUMS.index(b["subforum"])
        expected_q = (b["block_index"] + s_idx) % 3
        if expected_q != b["target_slot_quantile"]:
            raise AssertionError(f"Slot formula mismatch in {g}")
        t_pan = b["target_panel"]
        r_idxs = [
            next(i for i, r in enumerate(b["factorial_2b_tables"][pc]) if r["panel"] == t_pan and r["split"] == "test")
            for pc in study2_runner_v4.PROX_SIGN_CELLS
        ]
        by_block_row_indices[g] = r_idxs
        within_vars.append(float(np.var(r_idxs)))
        blk_mis_pct = mean(b2b_means[g][pc] for pc in study2_runner_v4.PROX_SIGN_CELLS) * 100.0
        slot_blocks[expected_q].append((g, r_idxs[0], blk_mis_pct))

    slot_meta = {}
    for q_idx, slot_key in ((0, "top_row_0"), (1, "middle_row_6"), (2, "bottom_row_13")):
        entries = slot_blocks[q_idx]
        vals = np.asarray([x[2] for x in entries], dtype=float)
        mu = float(np.mean(vals))
        sd = float(np.std(vals, ddof=1))
        se = sd / math.sqrt(len(vals))
        t_crit = float(stats.t.ppf(0.975, df=len(vals) - 1))
        slot_meta[slot_key] = {
            "slot_quantile": q_idx,
            "target_row_index_0based": entries[0][1],
            "n_blocks": len(entries),
            "blocks": [x[0] for x in entries],
            "misattributed_mean_pct": round(mu, 2),
            "between_block_sd_pct": round(sd, 2),
            "between_block_se_pct": round(se, 2),
            "between_block_t95_pct": [round(mu - t_crit * se, 2), round(mu + t_crit * se, 2)],
        }

    payload = {
        "experiment_2a_cre_reanalysis": {
            "n_blocks": len(blocks_2a),
            "n_domains": len({b["subforum"] for b in blocks_2a}),
            "revisions": drift_counts["revisions"],
            "claims": drift_counts["claims"],
            "nested_table_subset_verified": True,
            "bg1_stale_seed_rows_present_in_displayed_table": {
                sz: sorted(bg1_visibility_by_size[sz])[0]
                for sz in study2_runner_v4.TABLE_SIZES
            },
            "counterfactual_scorer_visibility_diagnostic": {
                "revisions_evaluated": drift_counts["revisions"],
                "claims_evaluated": drift_counts["claims"],
                "factor_levels_tested": list(study2_runner_v4.TABLE_SIZES),
                "displayed_table_5way_subtype_drift_claims": drift_counts["subtype_5way_drift"],
                "displayed_table_misattributed_drift_claims": drift_counts["misattributed_drift"],
                "displayed_table_misattributed_drift_pct": round(
                    drift_counts["misattributed_drift"] / drift_counts["claims"] * 100.0, 2
                ),
                "displayed_table_any_error_drift_claims": drift_counts["any_error_drift"],
                "displayed_table_any_error_drift_pct": round(
                    drift_counts["any_error_drift"] / drift_counts["claims"] * 100.0, 2
                ),
                "fixed16_master_reference_drift_claims": drift_counts["fixed16_drift"],
                "fixed16_master_reference_drift_pct": 0.0,
                "any_error_drift_examples": any_error_drift_examples,
                "misattributed_drift_examples": misattributed_drift_examples,
            },
            "cells": cells_2a,
            "endpoints": endpoints_2a,
        },
        "experiment_2b_cre_reanalysis": {
            "n_blocks": len(held_sorted),
            "n_domains": len({b["subforum"] for b in held_sorted}),
            "revisions": len(held_sorted) * len(study2_runner_v4.PROX_SIGN_CELLS) * len(models_adapter.MODEL_FAMILIES),
            "claims": len(held_sorted) * len(study2_runner_v4.PROX_SIGN_CELLS) * len(models_adapter.MODEL_FAMILIES) * 2,
            "confirmatory_contrasts_m3": family_2b,
            "per_method_breakdown": per_method_2b,
            "between_block_row_slot_summary": {
                "assignment_formula": "(block_index + subforum_index) % 3",
                "factor_scope": "between_block",
                "within_block_variance": float(max(within_vars)),
                "by_block_row_indices": by_block_row_indices,
                "slots": slot_meta,
            },
        },
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=V4_DIR / "study2-cre-reanalysis.json")
    args = parser.parse_args()
    res = run_study2_cre_reanalysis(args.out)
    s2a = res["experiment_2a_cre_reanalysis"]
    s2b = res["experiment_2b_cre_reanalysis"]
    print(json.dumps({
        "2a_drift": s2a["counterfactual_scorer_visibility_diagnostic"]["displayed_table_misattributed_drift_claims"],
        "2a_fixed16_drift": s2a["counterfactual_scorer_visibility_diagnostic"]["fixed16_master_reference_drift_claims"],
        "2a_fixed16_any_error_m4": [
            (c["contrast"], c["estimate_pp"], c["crossed_block_model_reml"]["cre_p"], c["crossed_block_model_reml"]["cre_holm_p"])
            for c in s2a["endpoints"]["fixed16_any_error"]["confirmatory_contrasts_m4"]
        ],
        "2a_fixed16_ref_swap_m4": [
            (c["contrast"], c["estimate_pp"], c["crossed_block_model_reml"]["cre_p"], c["crossed_block_model_reml"]["cre_holm_p"])
            for c in s2a["endpoints"]["fixed16_reference_swap"]["confirmatory_contrasts_m4"]
        ],
        "2b_near_far": s2b["confirmatory_contrasts_m3"][0],
        "2b_rm3_opp_sign_16": s2b["per_method_breakdown"]["BM25 + RM3"]["opposite_realized_sign_near_subset"],
    }, indent=2))


if __name__ == "__main__":
    main()
