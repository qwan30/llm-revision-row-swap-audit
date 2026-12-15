from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from scipy import stats

import analyze_v2
import arena_verifiers_v5
import grade
import models_adapter
import run_v2
import schema_gate_v5
import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
V4_DIR = EVIDENCE / "v4_deconfounded"
V5_PROSP_DIR = EVIDENCE / "v5_prospective"


def paired_summary(
    block_vals: dict[str, float],
    block_dom: dict[str, str],
    block_model_vals: dict[str, dict[str, float]] | None = None,
) -> dict:
    bkeys = sorted(block_vals.keys())
    diffs = [block_vals[g] for g in bkeys]
    arr = np.asarray(diffs, dtype=float)
    est = float(np.mean(arr))
    se_b = float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    t_b = float(stats.t.ppf(0.975, df=max(1, len(arr) - 1)))
    perm_p = analyze_v2.paired_sign_flip_permutation_p(diffs)
    wil_p = analyze_v2.exact_integer_wilcoxon(diffs)[1]

    by_d: dict[str, list[float]] = defaultdict(list)
    for g, d in zip(bkeys, diffs):
        by_d[block_dom[g]].append(d)
    d_means = [mean(by_d[d]) for d in sorted(by_d.keys())]
    arr_d = np.asarray(d_means, dtype=float)
    se_d = float(np.std(arr_d, ddof=1) / math.sqrt(len(arr_d))) if len(arr_d) > 1 else 0.0
    t_d = float(stats.t.ppf(0.975, df=max(1, len(arr_d) - 1)))
    p_t_d = float(stats.ttest_1samp(arr_d, 0.0).pvalue) if len(arr_d) > 1 and np.std(arr_d, ddof=1) > 0 else 1.0
    exact_d_p = study1_sensitivity_v4.exact_sign_flip_p(d_means)

    out = {
        "n_blocks": len(bkeys),
        "n_domains": len(d_means),
        "estimate_pp": round(est * 100.0, 2),
        "block_se_pp": round(se_b * 100.0, 3),
        "block_t95_pp": [round((est - t_b * se_b) * 100.0, 2), round((est + t_b * se_b) * 100.0, 2)],
        "wilcoxon_p": round(float(wil_p), 6),
        "permutation_p": round(float(perm_p), 6),
        "domain_t95_pp": [round((est - t_d * se_d) * 100.0, 2), round((est + t_d * se_d) * 100.0, 2)],
        "domain_t5_p": round(float(p_t_d), 6),
        "domain_exact_signflip_p": round(float(exact_d_p), 6),
        "tost_block_5pp": study1_sensitivity_v4.tost_equivalence(diffs, margin_pp=5.0),
    }
    if block_model_vals is not None:
        mat = np.zeros((len(bkeys), len(models_adapter.MODEL_FAMILIES)), dtype=float)
        for bi, g in enumerate(bkeys):
            for mi, fam in enumerate(models_adapter.MODEL_FAMILIES):
                mat[bi, mi] = float(block_model_vals[g][fam])
        out["crossed_block_x_model_re"] = study1_sensitivity_v4.crossed_anova_se_df(mat, margin_pp=5.0)
    return out


def apply_holm(items: list[dict]) -> None:
    pvals = [it["permutation_p"] for it in items]
    holm, bh = analyze_v2.adjust_pvalues(pvals)
    for it, hp, bq in zip(items, holm, bh):
        it["holm_p"] = round(hp, 6)
        it["bh_q"] = round(bq, 6)


def analyze_study2(out_json: Path) -> dict:
    cases = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    held_blocks = [b for b in cases if b["split_role"] == "sealed_heldout"]
    blocks_by_g = {b["group"]: b for b in held_blocks}
    block_dom = {b["group"]: b["subforum"] for b in held_blocks}

    gen_cache = json.loads((V4_DIR / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    ann_cache = json.loads((V4_DIR / "heldout_2c_adjudication_v4.json").read_text(encoding="utf-8"))
    mc_2c = {r["id"]: r for r in json.loads((V4_DIR / "heldout_2c_minicheck_v4.json").read_text(encoding="utf-8"))}

    blocks_2a = [b for b in held_blocks if b["block_index"] in (3, 4)]
    cell_2a_counts = {
        (ds, ts): {"revisions": 0, "claims": 0, "correct": 0, "misattributed": 0, "any_error": 0}
        for ds in study2_runner_v4.DRAFT_STATES
        for ts in study2_runner_v4.TABLE_SIZES
    }
    block_2a_mis: dict[str, dict[tuple[str, str], list[float]]] = defaultdict(lambda: defaultdict(list))
    bm_2a_disp_mis: dict[str, dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    bm_2a_f16_swap: dict[str, dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    bm_2a_f16_err: dict[str, dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    bm_2a_bg1_kept: dict[str, dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    bm_2a_disp_nonstale: dict[str, dict[str, dict[tuple[str, str], float]]] = defaultdict(lambda: defaultdict(dict))
    cells_2a_f16_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    preserve_ambig_by_size_fam: dict[str, Counter[str]] = defaultdict(Counter)

    for b in blocks_2a:
        g = b["group"]
        r16_clean = [grade.row_without_ids(r) for r in b["factorial_2a_tables"]["16row"]]
        t_clean = [grade.row_without_ids(r) for r in b["targets"]]
        stale_scores = {r["score"] for r in b["neutral_stale_rows"]}
        for ds in study2_runner_v4.DRAFT_STATES:
            for ts in study2_runner_v4.TABLE_SIZES:
                shown = b["factorial_2a_tables"][ts]
                shown_clean = [grade.row_without_ids(r) for r in shown]
                f16_acc = cells_2a_f16_counts[(ds, ts)]
                for fam in models_adapter.MODEL_FAMILIES:
                    rec = gen_cache[f"2A::{g}::{ds}::{ts}::{fam}"]
                    sc = study2_scorer_v4.score_passage_v4(rec["revision"], b["targets"], shown)
                    p16 = study2_scorer_v4.initial_assertions_for_rows(
                        sc["blinded_prose"],
                        b["targets"],
                        b["factorial_2a_tables"]["16row"],
                    )

                    c_entry = cell_2a_counts[(ds, ts)]
                    c_entry["revisions"] += 1
                    f16_acc["revisions"] += 1
                    mis_k = 0
                    for lbl in sc["labels"].values():
                        c_entry["claims"] += 1
                        if lbl == "correct":
                            c_entry["correct"] += 1
                        else:
                            c_entry["any_error"] += 1
                        if lbl == "misattributed":
                            c_entry["misattributed"] += 1
                            mis_k += 1

                    f16_swap_k = 0
                    f16_err_k = 0
                    bg1_k = 0
                    disp_ns_k = 0
                    for t_row in t_clean:
                        m_name = t_row["method"]
                        c16 = p16["claims"].get(m_name)
                        l16 = grade.classify(c16, t_row, r16_clean)
                        f16_acc["claims"] += 1
                        f16_acc[f"label_{l16}"] += 1
                        if ds == "preserve" and l16 == "ambiguous":
                            preserve_ambig_by_size_fam[ts][fam] += 1
                        if l16 != "correct":
                            f16_err_k += 1
                            f16_acc["fixed16_any_error"] += 1
                        if l16 == "misattributed":
                            f16_swap_k += 1
                            f16_acc["fixed16_reference_swap"] += 1
                            num = c16.get("number") if c16 else None
                            scale = c16.get("scale") if c16 else None
                            in_bg1 = bool(num is not None and any(grade.numeric_match(num, sv, scale, require_full_precision=False) for sv in stale_scores))
                            in_sh = bool(num is not None and any(grade.numeric_match(num, sr["score"], scale, require_full_precision=False) for sr in shown_clean))
                            if in_bg1:
                                bg1_k += 1
                                f16_acc["exact_stale_bg1_retention"] += 1
                            elif in_sh:
                                disp_ns_k += 1
                                f16_acc["displayed_non_stale_row_copy"] += 1

                    block_2a_mis[g][(ds, ts)].append(mis_k / 2.0)
                    bm_2a_disp_mis[g][fam][(ds, ts)] = mis_k / 2.0
                    bm_2a_f16_swap[g][fam][(ds, ts)] = f16_swap_k / 2.0
                    bm_2a_f16_err[g][fam][(ds, ts)] = f16_err_k / 2.0
                    bm_2a_bg1_kept[g][fam][(ds, ts)] = bg1_k / 2.0
                    bm_2a_disp_nonstale[g][fam][(ds, ts)] = disp_ns_k / 2.0

    cells_2a = {}
    for (ds, ts), st in cell_2a_counts.items():
        n = st["claims"]
        cells_2a[f"{ds}__{ts}"] = {
            **st,
            "misattributed_pct": round(st["misattributed"] / n * 100.0, 2),
            "any_error_pct": round(st["any_error"] / n * 100.0, 2),
        }

    def _summarize_2a_grid(bm_grid: dict[str, dict[str, dict[tuple[str, str], float]]]) -> tuple[list[dict], dict[str, dict]]:
        bmeans = {
            g: {
                cell: mean(bm_grid[g][fam][cell] for fam in models_adapter.MODEL_FAMILIES)
                for cell in [(d, s) for d in study2_runner_v4.DRAFT_STATES for s in study2_runner_v4.TABLE_SIZES]
            }
            for g in bm_grid
        }
        c_st_ph = paired_summary(
            {g: mean(bmeans[g][("stale", ts)] - bmeans[g][("placeholder", ts)] for ts in study2_runner_v4.TABLE_SIZES) for g in bmeans},
            block_dom,
            {g: {fam: mean(bm_grid[g][fam][("stale", ts)] - bm_grid[g][fam][("placeholder", ts)] for ts in study2_runner_v4.TABLE_SIZES) for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
        )
        c_ph_pr = paired_summary(
            {g: mean(bmeans[g][("placeholder", ts)] - bmeans[g][("preserve", ts)] for ts in study2_runner_v4.TABLE_SIZES) for g in bmeans},
            block_dom,
            {g: {fam: mean(bm_grid[g][fam][("placeholder", ts)] - bm_grid[g][fam][("preserve", ts)] for ts in study2_runner_v4.TABLE_SIZES) for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
        )
        c_16_8 = paired_summary(
            {g: mean(bmeans[g][(ds, "16row")] - bmeans[g][(ds, "8row")] for ds in study2_runner_v4.DRAFT_STATES) for g in bmeans},
            block_dom,
            {g: {fam: mean(bm_grid[g][fam][(ds, "16row")] - bm_grid[g][fam][(ds, "8row")] for ds in study2_runner_v4.DRAFT_STATES) for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
        )
        c_8_3 = paired_summary(
            {g: mean(bmeans[g][(ds, "8row")] - bmeans[g][(ds, "3row")] for ds in study2_runner_v4.DRAFT_STATES) for g in bmeans},
            block_dom,
            {g: {fam: mean(bm_grid[g][fam][(ds, "8row")] - bm_grid[g][fam][(ds, "3row")] for ds in study2_runner_v4.DRAFT_STATES) for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
        )
        fam_m4 = [
            {"contrast": "Stale - Placeholder (Pooled across 3/8/16 rows)", **c_st_ph},
            {"contrast": "Placeholder - Preserve (Pooled across 3/8/16 rows)", **c_ph_pr},
            {"contrast": "16-row - 8-row (Pooled across draft states)", **c_16_8},
            {"contrast": "8-row - 3-row (Pooled across draft states)", **c_8_3},
        ]
        apply_holm(fam_m4)
        diag = {
            "Stale - Placeholder at 16-row": paired_summary(
                {g: bmeans[g][("stale", "16row")] - bmeans[g][("placeholder", "16row")] for g in bmeans},
                block_dom,
                {g: {fam: bm_grid[g][fam][("stale", "16row")] - bm_grid[g][fam][("placeholder", "16row")] for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
            ),
            "16-row - 3-row at Placeholder": paired_summary(
                {g: bmeans[g][("placeholder", "16row")] - bmeans[g][("placeholder", "3row")] for g in bmeans},
                block_dom,
                {g: {fam: bm_grid[g][fam][("placeholder", "16row")] - bm_grid[g][fam][("placeholder", "3row")] for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
            ),
            "16-row - 3-row at Stale": paired_summary(
                {g: bmeans[g][("stale", "16row")] - bmeans[g][("stale", "3row")] for g in bmeans},
                block_dom,
                {g: {fam: bm_grid[g][fam][("stale", "16row")] - bm_grid[g][fam][("stale", "3row")] for fam in models_adapter.MODEL_FAMILIES} for g in bm_grid},
            ),
            "Draft_Stale x Size_16_vs_3 Interaction": paired_summary(
                {
                    g: (bmeans[g][("stale", "16row")] - bmeans[g][("stale", "3row")])
                    - (bmeans[g][("placeholder", "16row")] - bmeans[g][("placeholder", "3row")])
                    for g in bmeans
                },
                block_dom,
                {
                    g: {
                        fam: (bm_grid[g][fam][("stale", "16row")] - bm_grid[g][fam][("stale", "3row")])
                        - (bm_grid[g][fam][("placeholder", "16row")] - bm_grid[g][fam][("placeholder", "3row")])
                        for fam in models_adapter.MODEL_FAMILIES
                    }
                    for g in bm_grid
                },
            ),
        }
        return fam_m4, diag

    family_2a, extra_2a = _summarize_2a_grid(bm_2a_disp_mis)
    f16_swap_m4, f16_swap_diag = _summarize_2a_grid(bm_2a_f16_swap)
    f16_err_m4, f16_err_diag = _summarize_2a_grid(bm_2a_f16_err)
    bg1_m4, _ = _summarize_2a_grid(bm_2a_bg1_kept)
    disp_ns_m4, _ = _summarize_2a_grid(bm_2a_disp_nonstale)

    dual_m8 = [
        *[{"endpoint": "fixed16_reference_swap", **dict(r)} for r in f16_swap_m4],
        *[{"endpoint": "fixed16_any_error", **dict(r)} for r in f16_err_m4],
    ]
    p_m8 = [r["permutation_p"] for r in dual_m8]
    holm_m8, bh_m8 = analyze_v2.adjust_pvalues(p_m8)
    for rec_m8, h8, q8 in zip(dual_m8, holm_m8, bh_m8):
        rec_m8["holm_m8_p"] = round(float(h8), 6)
        rec_m8["bh_m8_q"] = round(float(q8), 6)

    cells_2a_f16 = {}
    for (ds, ts), cnt in cells_2a_f16_counts.items():
        n_cl = int(cnt["claims"])
        cells_2a_f16[f"{ds}__{ts}"] = {
            "revisions": int(cnt["revisions"]),
            "claims": n_cl,
            "fixed16_reference_swap": int(cnt["fixed16_reference_swap"]),
            "fixed16_reference_swap_pct": round(cnt["fixed16_reference_swap"] / n_cl * 100.0, 2),
            "fixed16_any_error": int(cnt["fixed16_any_error"]),
            "fixed16_any_error_pct": round(cnt["fixed16_any_error"] / n_cl * 100.0, 2),
            "exact_stale_bg1_retention": int(cnt["exact_stale_bg1_retention"]),
            "exact_stale_bg1_retention_pct": round(cnt["exact_stale_bg1_retention"] / n_cl * 100.0, 2),
            "displayed_non_stale_row_copy": int(cnt["displayed_non_stale_row_copy"]),
            "displayed_non_stale_row_copy_pct": round(cnt["displayed_non_stale_row_copy"] / n_cl * 100.0, 2),
            "ambiguous": int(cnt["label_ambiguous"]),
            "omitted": int(cnt["label_omitted"]),
        }

    cell_2b_counts = {
        pc: {"revisions": 0, "claims": 0, "correct": 0, "misattributed": 0, "stale_retained": 0, "active_decoy_copied": 0, "any_error": 0}
        for pc in study2_runner_v4.PROX_SIGN_CELLS
    }
    block_2b_mis: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bm_2b_mis: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(dict))
    bm_2b_by_method: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        "BM25": defaultdict(lambda: defaultdict(dict)),
        "BM25 + RM3": defaultdict(lambda: defaultdict(dict)),
    }
    slot_2b_mis: dict[int, list[float]] = defaultdict(list)
    rm3_sign_inversions_near = 0
    rm3_near_total = 0
    opp_sign_near_blocks: list[str] = []

    for b in held_blocks:
        g = b["group"]
        stale_nums = {r["score"] for r in b["neutral_stale_rows"]}
        t_scores = {r["method"]: float(r["score"]) for r in b["targets"]}
        t_rm3_diff = t_scores["BM25 + RM3"] - t_scores["BM25"]
        near_has_opp = False
        for np_key in ("near_pos", "near_neg"):
            rm3_near_total += 1
            ap = b["gaps"][np_key]["panel"].upper()
            ap_rows = {r["method"]: float(r["score"]) for r in b["factorial_2b_tables"][np_key] if r["panel"].upper() == ap and r["split"].lower() == "test"}
            if "BM25" in ap_rows and "BM25 + RM3" in ap_rows:
                d_diff = ap_rows["BM25 + RM3"] - ap_rows["BM25"]
                if (t_rm3_diff > 0 and d_diff < 0) or (t_rm3_diff < 0 and d_diff > 0):
                    rm3_sign_inversions_near += 1
                    near_has_opp = True
        if near_has_opp:
            opp_sign_near_blocks.append(g)

        for pc in study2_runner_v4.PROX_SIGN_CELLS:
            shown = b["factorial_2b_tables"][pc]
            act_pan = b["gaps"][pc]["panel"].upper()
            act_nums = {r["score"] for r in shown if r["panel"].upper() == act_pan}
            for fam in models_adapter.MODEL_FAMILIES:
                rec = gen_cache[f"2B::{g}::{pc}::{fam}"]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], b["targets"], shown)
                parsed_s1 = study2_scorer_v4.initial_assertions_for_rows(
                    sc["blinded_prose"],
                    b["targets"],
                    shown,
                )
                c_ent = cell_2b_counts[pc]
                c_ent["revisions"] += 1
                mis_k = 0
                for t in b["targets"]:
                    m_name = t["method"]
                    lbl = sc["labels"][f"{m_name}|{t['metric']}"]
                    cl = parsed_s1["claims"].get(m_name)
                    c_ent["claims"] += 1
                    if lbl == "correct":
                        c_ent["correct"] += 1
                    else:
                        c_ent["any_error"] += 1
                    is_m = 1.0 if lbl == "misattributed" else 0.0
                    bm_2b_by_method[m_name][g][fam][pc] = is_m
                    if lbl == "misattributed":
                        c_ent["misattributed"] += 1
                        mis_k += 1
                        if cl and cl.get("number") in stale_nums:
                            c_ent["stale_retained"] += 1
                        elif cl and cl.get("number") in act_nums:
                            c_ent["active_decoy_copied"] += 1
                block_2b_mis[g][pc].append(mis_k / 2.0)
                bm_2b_mis[g][fam][pc] = mis_k / 2.0
                slot_2b_mis[b["target_slot_quantile"]].append(mis_k / 2.0)

    cells_2b = {
        pc: {
            **st,
            "misattributed_pct": round(st["misattributed"] / st["claims"] * 100.0, 2),
            "stale_retained_pct": round(st["stale_retained"] / st["claims"] * 100.0, 2),
            "active_decoy_copied_pct": round(st["active_decoy_copied"] / st["claims"] * 100.0, 2),
            "any_error_pct": round(st["any_error"] / st["claims"] * 100.0, 2),
        }
        for pc, st in cell_2b_counts.items()
    }
    b2b_means = {g: {pc: mean(v) for pc, v in cm.items()} for g, cm in block_2b_mis.items()}
    c_near_far = paired_summary(
        {g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["near_neg"]) - 0.5 * (b2b_means[g]["far_pos"] + b2b_means[g]["far_neg"]) for g in b2b_means},
        block_dom,
        {g: {fam: 0.5 * (bm_2b_mis[g][fam]["near_pos"] + bm_2b_mis[g][fam]["near_neg"]) - 0.5 * (bm_2b_mis[g][fam]["far_pos"] + bm_2b_mis[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in bm_2b_mis},
    )
    c_pos_neg = paired_summary(
        {g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["far_pos"]) - 0.5 * (b2b_means[g]["near_neg"] + b2b_means[g]["far_neg"]) for g in b2b_means},
        block_dom,
        {g: {fam: 0.5 * (bm_2b_mis[g][fam]["near_pos"] + bm_2b_mis[g][fam]["far_pos"]) - 0.5 * (bm_2b_mis[g][fam]["near_neg"] + bm_2b_mis[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in bm_2b_mis},
    )
    c_prox_x_sign = paired_summary(
        {g: (b2b_means[g]["near_pos"] - b2b_means[g]["far_pos"]) - (b2b_means[g]["near_neg"] - b2b_means[g]["far_neg"]) for g in b2b_means},
        block_dom,
        {g: {fam: (bm_2b_mis[g][fam]["near_pos"] - bm_2b_mis[g][fam]["far_pos"]) - (bm_2b_mis[g][fam]["near_neg"] - bm_2b_mis[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in bm_2b_mis},
    )
    family_2b = [
        {"contrast": "Near - Far (Within-Block, Matched Row Order & Neutral Draft)", **c_near_far},
        {"contrast": "Sign (+) - (-) (Within-Block Common Support)", **c_pos_neg},
        {"contrast": "Proximity x Sign Interaction (Near-Far)_+ - (Near-Far)_-", **c_prox_x_sign},
    ]
    apply_holm(family_2b)

    per_method_2b = {}
    for m_name, m_bm in bm_2b_by_method.items():
        mb_means = {
            g: {pc: mean(m_bm[g][fam][pc] for fam in models_adapter.MODEL_FAMILIES) for pc in study2_runner_v4.PROX_SIGN_CELLS}
            for g in m_bm
        }
        per_method_2b[m_name] = {
            "Near - Far": paired_summary(
                {g: 0.5 * (mb_means[g]["near_pos"] + mb_means[g]["near_neg"]) - 0.5 * (mb_means[g]["far_pos"] + mb_means[g]["far_neg"]) for g in mb_means},
                block_dom,
                {g: {fam: 0.5 * (m_bm[g][fam]["near_pos"] + m_bm[g][fam]["near_neg"]) - 0.5 * (m_bm[g][fam]["far_pos"] + m_bm[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in m_bm},
            ),
            "Sign (+) - (-)": paired_summary(
                {g: 0.5 * (mb_means[g]["near_pos"] + mb_means[g]["far_pos"]) - 0.5 * (mb_means[g]["near_neg"] + mb_means[g]["far_neg"]) for g in mb_means},
                block_dom,
                {g: {fam: 0.5 * (m_bm[g][fam]["near_pos"] + m_bm[g][fam]["far_pos"]) - 0.5 * (m_bm[g][fam]["near_neg"] + m_bm[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in m_bm},
            ),
        }

    opp_near_contrast = paired_summary(
        {g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["near_neg"]) - 0.5 * (b2b_means[g]["far_pos"] + b2b_means[g]["far_neg"]) for g in opp_sign_near_blocks},
        block_dom,
        {g: {fam: 0.5 * (bm_2b_mis[g][fam]["near_pos"] + bm_2b_mis[g][fam]["near_neg"]) - 0.5 * (bm_2b_mis[g][fam]["far_pos"] + bm_2b_mis[g][fam]["far_neg"]) for fam in models_adapter.MODEL_FAMILIES} for g in opp_sign_near_blocks},
    )

    pos_slot_rates = {
        slot_name: round(mean(slot_2b_mis[q_idx]) * 100.0, 2)
        for q_idx, slot_name in ((0, "top_row_0"), (1, "middle_row_6"), (2, "bottom_row_13"))
    }

    blocks_2c = [b for b in held_blocks if b["block_index"] in (5, 6)]
    decode_stats = {
        d_tag: {"revisions": 0, "claims": 0, "correct": 0, "misattributed": 0, "any_error": 0}
        for d_tag, *_ in study2_runner_v4.DECODE_CONFIGS
    }
    within_prompt_sds = []
    by_fam_greedy_vs_stoch: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bm_2c_greedy_minus_stoch_mis: dict[str, dict[str, float]] = defaultdict(dict)
    bm_2c_greedy_minus_stoch_err: dict[str, dict[str, float]] = defaultdict(dict)

    for b in blocks_2c:
        g = b["group"]
        mm = b["multimetric_2c"]
        for fam in models_adapter.MODEL_FAMILIES:
            stoch_rates = []
            stoch_err_rates = []
            g_mis_rate = 0.0
            g_err_rate = 0.0
            for d_tag, *_ in study2_runner_v4.DECODE_CONFIGS:
                rec = gen_cache[f"2C::{g}::{d_tag}::{fam}"]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                dst = decode_stats[d_tag]
                dst["revisions"] += 1
                mis_k = 0
                err_k = 0
                for lbl in sc["labels"].values():
                    dst["claims"] += 1
                    if lbl == "correct":
                        dst["correct"] += 1
                    else:
                        dst["any_error"] += 1
                        err_k += 1
                    if lbl == "misattributed":
                        dst["misattributed"] += 1
                        mis_k += 1
                rate = mis_k / len(mm["targets"])
                erate = err_k / len(mm["targets"])
                if d_tag == "greedy_s42":
                    g_mis_rate = rate
                    g_err_rate = erate
                    by_fam_greedy_vs_stoch[fam]["greedy"].append(rate)
                else:
                    stoch_rates.append(rate)
                    stoch_err_rates.append(erate)
                    by_fam_greedy_vs_stoch[fam]["stochastic"].append(rate)
            within_prompt_sds.append(pstdev(stoch_rates))
            bm_2c_greedy_minus_stoch_mis[g][fam] = g_mis_rate - mean(stoch_rates)
            bm_2c_greedy_minus_stoch_err[g][fam] = g_err_rate - mean(stoch_err_rates)

    c_2c_greedy_minus_stoch_mis = paired_summary(
        {g: mean(bm_2c_greedy_minus_stoch_mis[g][fam] for fam in models_adapter.MODEL_FAMILIES) for g in bm_2c_greedy_minus_stoch_mis},
        block_dom,
        bm_2c_greedy_minus_stoch_mis,
    )
    c_2c_greedy_minus_stoch_err = paired_summary(
        {g: mean(bm_2c_greedy_minus_stoch_err[g][fam] for fam in models_adapter.MODEL_FAMILIES) for g in bm_2c_greedy_minus_stoch_err},
        block_dom,
        bm_2c_greedy_minus_stoch_err,
    )

    audited_2c = []
    for b in blocks_2c:
        mm = b["multimetric_2c"]
        for fam in models_adapter.MODEL_FAMILIES:
            ann_a, ann_b, ver_f = study2_runner_v4.ANNOTATOR_ROTATION_V4[fam]
            for d_tag in ("greedy_s42", "temp07_s101"):
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                rec = gen_cache[gkey]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                v5_ev = schema_gate_v5.evaluate_passage_v5(sc["blinded_prose"], schema_gate_v5.TableSchema.from_rows(mm["shown_rows"], mm["targets"]))
                pa = arena_verifiers_v5.parse_annotator_json(ann_cache[f"{gkey}::ann_a::{ann_a}"]["raw_response"])
                pb = arena_verifiers_v5.parse_annotator_json(ann_cache[f"{gkey}::ann_b::{ann_b}"]["raw_response"])
                pv = arena_verifiers_v5.parse_annotator_json(ann_cache[f"{gkey}::llm_ver::{ver_f}"]["raw_response"])
                det_valid = bool(sc["verifiers"]["V4_arth_gate"])
                votes = [pa["overall_passage_valid"], pb["overall_passage_valid"], det_valid]
                gold_valid = sum(bool(x) for x in votes) >= 2 and all(v == "correct" for v in sc["labels"].values())
                mc_p = mc_2c[gkey]["min_sentence_support_prob"]
                audited_2c.append({
                    "key": gkey,
                    "decode": d_tag,
                    "editor_family": fam,
                    "ann_a_valid": pa["overall_passage_valid"],
                    "ann_b_valid": pb["overall_passage_valid"],
                    "gold_valid": gold_valid,
                    **sc["verifiers"],
                    "V5_schema_gate": bool(v5_ev["v5_accept"]),
                    "V5_schema_strict_gate": bool(v5_ev["v5_strict_accept"]),
                    "minicheck_prob": mc_p,
                    "llm_verifier_accept": pv["overall_passage_valid"],
                    "llm_verifier_score": pv["support_score"],
                })

    iaa_2c = round(
        run_v2.compute_cohen_kappa(
            [str(int(r["ann_a_valid"])) for r in audited_2c],
            [str(int(r["ann_b_valid"])) for r in audited_2c],
        ),
        4,
    )

    def eval_2c(fn) -> dict:
        cn = sum(1 for r in audited_2c if r["gold_valid"])
        fn_cnt = len(audited_2c) - cn
        fr = sum(1 for r in audited_2c if r["gold_valid"] and not fn(r))
        fa = sum(1 for r in audited_2c if (not r["gold_valid"]) and fn(r))
        acc = sum(1 for r in audited_2c if fn(r))
        return {
            "clean_n": cn,
            "flawed_n": fn_cnt,
            "fa": fa,
            "fr": fr,
            "far_pct": round(fa / fn_cnt * 100.0, 2) if fn_cnt else 0.0,
            "frr_pct": round(fr / cn * 100.0, 2) if cn else 0.0,
            "review_workload_pct": round((len(audited_2c) - acc) / len(audited_2c) * 100.0, 2),
        }

    v4_2c = eval_2c(lambda r: r["V4_full_scope_gate"])
    target_2c_frr = v4_2c["frr_pct"]

    def match_2c_tau(skey: str) -> float:
        bt, bd = 0.50, 1e9
        for t in np.linspace(0.01, 0.99, 981):
            m = eval_2c(lambda r, th=float(t): r[skey] >= th)
            d = abs(m["frr_pct"] - target_2c_frr)
            if d < bd:
                bd = d
                bt = round(float(t), 4)
        return bt

    t_mc_2c = match_2c_tau("minicheck_prob")
    t_lv_2c = match_2c_tau("llm_verifier_score")

    verifiers_2c = {
        "V0_token_set_membership": eval_2c(lambda r: r["V0_token_set_membership"]),
        "V1_scoped_numeric": eval_2c(lambda r: r["V1_scoped_numeric"]),
        "V2_fields_only": eval_2c(lambda r: r["V2_fields_only"]),
        "V3_panel_anchor": eval_2c(lambda r: r["V3_panel_anchor"]),
        "MiniCheck_DeBERTa_Linearized_050": eval_2c(lambda r: r["minicheck_prob"] >= 0.50),
        f"MiniCheck_DeBERTa_MatchedFRR_{t_mc_2c:.3f}": eval_2c(lambda r: r["minicheck_prob"] >= t_mc_2c),
        "ZeroShot_CrossFamily_LLM_Verifier_Default": eval_2c(lambda r: r["llm_verifier_accept"]),
        f"ZeroShot_CrossFamily_LLM_Verifier_MatchedFRR_{t_lv_2c:.3f}": eval_2c(lambda r: r["llm_verifier_score"] >= t_lv_2c),
        "V4_full_scope_gate": v4_2c,
        "V4_arth_gate": eval_2c(lambda r: r["V4_arth_gate"]),
        "V4_strict_gate": eval_2c(lambda r: r["V4_strict_gate"]),
        "V5_schema_gate": eval_2c(lambda r: r["V5_schema_gate"]),
        "V5_schema_strict_gate": eval_2c(lambda r: r["V5_schema_strict_gate"]),
    }

    s3_summary_out: dict = {}
    s3_ext_path = V5_PROSP_DIR / "study3_analysis_v5_ext.json"
    s3_base_path = V5_PROSP_DIR / "study3_analysis_v5.json"
    if s3_ext_path.is_file():
        s3_ext = json.loads(s3_ext_path.read_text(encoding="utf-8"))
        s3_summary_out = {
            "source_file": s3_ext_path.relative_to(HERE).as_posix(),
            "arm_summaries": s3_ext.get("arm_summaries"),
            "contrasts_target_numeric_error": s3_ext.get("contrasts_target_numeric_error"),
            "placeholder_near_vs_far_uncompressed": s3_ext.get("placeholder_near_vs_far_uncompressed"),
        }
    elif s3_base_path.is_file():
        s3_b = json.loads(s3_base_path.read_text(encoding="utf-8"))
        b3_groups = sorted({r["group"] for r in s3_b["per_passage_scores"]})
        b3_idx = {g: i for i, g in enumerate(b3_groups)}
        f_idx = {f: i for i, f in enumerate(models_adapter.MODEL_FAMILIES)}
        st_m = np.zeros((len(b3_groups), len(models_adapter.MODEL_FAMILIES)))
        ph_m = np.zeros((len(b3_groups), len(models_adapter.MODEL_FAMILIES)))
        for r in s3_b["per_passage_scores"]:
            v = float(np.mean([c["fixed16_target_numeric_error"] for c in r["target_claims"]]))
            if r["arm"] == "stale":
                st_m[b3_idx[r["group"]], f_idx[r["model_family"]]] = v
            else:
                ph_m[b3_idx[r["group"]], f_idx[r["model_family"]]] = v
        s3_summary_out = {
            "source_file": s3_base_path.relative_to(HERE).as_posix(),
            "arm_summaries": s3_b.get("arm_summaries"),
            "in_table_stale_minus_placeholder_crossed_re": study1_sensitivity_v4.crossed_anova_se_df(st_m - ph_m),
        }

    summary = {
        "experiment_2a_orthogonal_draft_x_size": {
            "n_blocks": len(blocks_2a),
            "revisions": sum(x["revisions"] for x in cell_2a_counts.values()),
            "claims": sum(x["claims"] for x in cell_2a_counts.values()),
            "cells": cells_2a,
            "confirmatory_contrasts_m4": family_2a,
            "diagnostic_contrasts": extra_2a,
            "fixed16_deconfounded_endpoints": {
                "cells": cells_2a_f16,
                "fixed16_reference_swap": {
                    "confirmatory_contrasts_m4": f16_swap_m4,
                    "diagnostic_contrasts": f16_swap_diag,
                },
                "fixed16_any_error": {
                    "confirmatory_contrasts_m4": f16_err_m4,
                    "diagnostic_contrasts": f16_err_diag,
                },
                "exact_stale_bg1_retention_m4": bg1_m4,
                "displayed_non_stale_row_copy_m4": disp_ns_m4,
                "holm_m8_dual_endpoint_sensitivity": dual_m8,
            },
            "preserve_3row_prompt_confound_diagnostic": {
                "ambiguous_claims_by_size": {
                    sz: int(sum(preserve_ambig_by_size_fam[sz].values()))
                    for sz in study2_runner_v4.TABLE_SIZES
                },
                "preserve_3row_ambiguous_by_family": dict(preserve_ambig_by_size_fam["3row"]),
                "note": "In preserve__3row, 17/96 target claims are ambiguous (14/17 from mistral-7b omitting subforum/split when shown a minimal 3-row table).",
            },
        },
        "experiment_2b_within_block_proximity_x_sign": {
            "n_blocks": len(held_blocks),
            "revisions": sum(x["revisions"] for x in cell_2b_counts.values()),
            "claims": sum(x["claims"] for x in cell_2b_counts.values()),
            "cells": cells_2b,
            "confirmatory_contrasts_m3": family_2b,
            "per_method_breakdown": per_method_2b,
            "study2b_floor_compression_and_rm3_sign_audit": {
                "bg1_stale_retention_range_pct": [
                    min(cells_2b[pc]["stale_retained_pct"] for pc in study2_runner_v4.PROX_SIGN_CELLS),
                    max(cells_2b[pc]["stale_retained_pct"] for pc in study2_runner_v4.PROX_SIGN_CELLS),
                ],
                "active_decoy_copied_range_pct": [
                    min(cells_2b[pc]["active_decoy_copied_pct"] for pc in study2_runner_v4.PROX_SIGN_CELLS),
                    max(cells_2b[pc]["active_decoy_copied_pct"] for pc in study2_runner_v4.PROX_SIGN_CELLS),
                ],
                "rm3_sign_inversions_in_near_cells": rm3_sign_inversions_near,
                "rm3_near_cells_total": rm3_near_total,
                "opposite_realized_sign_near_blocks_n": len(opp_sign_near_blocks),
                "opposite_realized_sign_near_subset_contrast": opp_near_contrast,
            },
            "orthogonal_row_position_misattribution_pct": pos_slot_rates,
        },
        "experiment_2c_multimetric_and_decoding": {
            "n_blocks": len(blocks_2c),
            "by_decode_config": {
                k: {
                    **v,
                    "misattributed_pct": round(v["misattributed"] / v["claims"] * 100.0, 2),
                    "any_error_pct": round(v["any_error"] / v["claims"] * 100.0, 2),
                }
                for k, v in decode_stats.items()
            },
            "greedy_misattributed_pct": round(decode_stats["greedy_s42"]["misattributed"] / decode_stats["greedy_s42"]["claims"] * 100.0, 2),
            "stochastic_3seed_mean_misattributed_pct": round(
                mean(
                    decode_stats[d]["misattributed"] / decode_stats[d]["claims"] * 100.0
                    for d in ("temp07_s101", "temp07_s202", "temp07_s303")
                ),
                2,
            ),
            "greedy_minus_stochastic_contrasts": {
                "misattributed": c_2c_greedy_minus_stoch_mis,
                "any_error": c_2c_greedy_minus_stoch_err,
            },
            "mean_within_prompt_3seed_sd_pp": round(mean(within_prompt_sds) * 100.0, 2),
            "by_family_misattributed_pct": {
                f: {
                    "greedy_pct": round(mean(by_fam_greedy_vs_stoch[f]["greedy"]) * 100.0, 2),
                    "stochastic_pct": round(mean(by_fam_greedy_vs_stoch[f]["stochastic"]) * 100.0, 2),
                }
                for f in models_adapter.MODEL_FAMILIES
            },
            "multimetric_96_passage_iaa_kappa": iaa_2c,
            "multimetric_96_verifier_arena": verifiers_2c,
        },
        "prospective_study3_3arm_crossed_re_summary": s3_summary_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=V4_DIR / "study2-analysis-v4.json")
    args = parser.parse_args()
    res = analyze_study2(args.out)
    f16_sw = res["experiment_2a_orthogonal_draft_x_size"]["fixed16_deconfounded_endpoints"]["fixed16_reference_swap"]["confirmatory_contrasts_m4"][0]
    f16_er = res["experiment_2a_orthogonal_draft_x_size"]["fixed16_deconfounded_endpoints"]["fixed16_any_error"]["confirmatory_contrasts_m4"][0]
    nf_2b = res["experiment_2b_within_block_proximity_x_sign"]["confirmatory_contrasts_m3"][0]
    print(json.dumps({
        "out": str(args.out),
        "s2a_stale_minus_ph_swap_cre": f16_sw["crossed_block_x_model_re"],
        "s2a_stale_minus_ph_err_cre": f16_er["crossed_block_x_model_re"],
        "preserve_3row_diag": res["experiment_2a_orthogonal_draft_x_size"]["preserve_3row_prompt_confound_diagnostic"],
        "s2b_near_minus_far_cre": nf_2b["crossed_block_x_model_re"],
        "s2b_floor_audit": res["experiment_2b_within_block_proximity_x_sign"]["study2b_floor_compression_and_rm3_sign_audit"],
        "s2c_greedy_minus_stoch_mis_cre": res["experiment_2c_multimetric_and_decoding"]["greedy_minus_stochastic_contrasts"]["misattributed"]["crossed_block_x_model_re"],
        "s2c_v5_96": res["experiment_2c_multimetric_and_decoding"]["multimetric_96_verifier_arena"]["V5_schema_gate"],
    }, indent=2))


if __name__ == "__main__":
    main()
