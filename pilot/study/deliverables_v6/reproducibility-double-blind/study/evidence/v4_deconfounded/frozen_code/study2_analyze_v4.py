from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

import numpy as np
from scipy import stats

import analyze_v2
import arena_external_v4
import grade
import models_adapter
import run_v2
import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4

HERE = Path(__file__).resolve().parent
V4_DIR = HERE / "evidence/v4_deconfounded"


def paired_summary(block_vals: dict[str, float], block_dom: dict[str, str]) -> dict:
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
    exact_d_p = study1_sensitivity_v4.exact_sign_flip_p(d_means)

    return {
        "n_blocks": len(bkeys),
        "n_domains": len(d_means),
        "estimate_pp": round(est * 100.0, 2),
        "block_se_pp": round(se_b * 100.0, 3),
        "block_t95_pp": [round((est - t_b * se_b) * 100.0, 2), round((est + t_b * se_b) * 100.0, 2)],
        "wilcoxon_p": round(float(wil_p), 6),
        "permutation_p": round(float(perm_p), 6),
        "domain_t95_pp": [round((est - t_d * se_d) * 100.0, 2), round((est + t_d * se_d) * 100.0, 2)],
        "domain_exact_signflip_p": round(float(exact_d_p), 6),
        "tost_block_5pp": study1_sensitivity_v4.tost_equivalence(diffs, margin_pp=5.0),
    }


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

    for b in blocks_2a:
        g = b["group"]
        for ds in study2_runner_v4.DRAFT_STATES:
            for ts in study2_runner_v4.TABLE_SIZES:
                shown = b["factorial_2a_tables"][ts]
                for fam in models_adapter.MODEL_FAMILIES:
                    rec = gen_cache[f"2A::{g}::{ds}::{ts}::{fam}"]
                    sc = study2_scorer_v4.score_passage_v4(rec["revision"], b["targets"], shown)
                    c_entry = cell_2a_counts[(ds, ts)]
                    c_entry["revisions"] += 1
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
                    block_2a_mis[g][(ds, ts)].append(mis_k / 2.0)

    cells_2a = {}
    for (ds, ts), st in cell_2a_counts.items():
        n = st["claims"]
        cells_2a[f"{ds}__{ts}"] = {
            **st,
            "misattributed_pct": round(st["misattributed"] / n * 100.0, 2),
            "any_error_pct": round(st["any_error"] / n * 100.0, 2),
        }

    b2a_means = {
        g: {k: mean(v) for k, v in cm.items()}
        for g, cm in block_2a_mis.items()
    }
    c_stale_vs_ph_pooled = paired_summary(
        {
            g: mean(b2a_means[g][("stale", ts)] - b2a_means[g][("placeholder", ts)] for ts in study2_runner_v4.TABLE_SIZES)
            for g in b2a_means
        },
        block_dom,
    )
    c_ph_vs_pres_pooled = paired_summary(
        {
            g: mean(b2a_means[g][("placeholder", ts)] - b2a_means[g][("preserve", ts)] for ts in study2_runner_v4.TABLE_SIZES)
            for g in b2a_means
        },
        block_dom,
    )
    c_16_vs_8_pooled = paired_summary(
        {
            g: mean(b2a_means[g][(ds, "16row")] - b2a_means[g][(ds, "8row")] for ds in study2_runner_v4.DRAFT_STATES)
            for g in b2a_means
        },
        block_dom,
    )
    c_8_vs_3_pooled = paired_summary(
        {
            g: mean(b2a_means[g][(ds, "8row")] - b2a_means[g][(ds, "3row")] for ds in study2_runner_v4.DRAFT_STATES)
            for g in b2a_means
        },
        block_dom,
    )
    family_2a = [
        {"contrast": "Stale - Placeholder (Pooled across 3/8/16 rows)", **c_stale_vs_ph_pooled},
        {"contrast": "Placeholder - Preserve (Pooled across 3/8/16 rows)", **c_ph_vs_pres_pooled},
        {"contrast": "16-row - 8-row (Pooled across draft states)", **c_16_vs_8_pooled},
        {"contrast": "8-row - 3-row (Pooled across draft states)", **c_8_vs_3_pooled},
    ]
    apply_holm(family_2a)

    extra_2a = {
        "Stale - Placeholder at 16-row": paired_summary(
            {g: b2a_means[g][("stale", "16row")] - b2a_means[g][("placeholder", "16row")] for g in b2a_means},
            block_dom,
        ),
        "16-row - 3-row at Placeholder": paired_summary(
            {g: b2a_means[g][("placeholder", "16row")] - b2a_means[g][("placeholder", "3row")] for g in b2a_means},
            block_dom,
        ),
        "16-row - 3-row at Stale": paired_summary(
            {g: b2a_means[g][("stale", "16row")] - b2a_means[g][("stale", "3row")] for g in b2a_means},
            block_dom,
        ),
        "Draft_Stale x Size_16_vs_3 Interaction": paired_summary(
            {
                g: (b2a_means[g][("stale", "16row")] - b2a_means[g][("stale", "3row")])
                - (b2a_means[g][("placeholder", "16row")] - b2a_means[g][("placeholder", "3row")])
                for g in b2a_means
            },
            block_dom,
        ),
    }

    cell_2b_counts = {
        pc: {"revisions": 0, "claims": 0, "correct": 0, "misattributed": 0, "stale_retained": 0, "active_decoy_copied": 0, "any_error": 0}
        for pc in study2_runner_v4.PROX_SIGN_CELLS
    }
    block_2b_mis: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    slot_2b_mis: dict[int, list[float]] = defaultdict(list)

    for b in held_blocks:
        g = b["group"]
        stale_nums = {r["score"] for r in b["neutral_stale_rows"]}
        for pc in study2_runner_v4.PROX_SIGN_CELLS:
            shown = b["factorial_2b_tables"][pc]
            act_pan = b["gaps"][pc]["panel"].upper()
            act_nums = {r["score"] for r in shown if r["panel"].upper() == act_pan}
            for fam in models_adapter.MODEL_FAMILIES:
                rec = gen_cache[f"2B::{g}::{pc}::{fam}"]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], b["targets"], shown)
                aliased_p = study2_scorer_v4._alias_text_to_s1(sc["blinded_prose"])
                parsed_s1 = grade.initial_assertions(
                    aliased_p,
                    study2_scorer_v4._alias_rows_to_s1(b["targets"]),
                    study2_scorer_v4._alias_rows_to_s1(shown),
                )
                c_ent = cell_2b_counts[pc]
                c_ent["revisions"] += 1
                mis_k = 0
                for t in b["targets"]:
                    lbl = sc["labels"][f"{t['method']}|{t['metric']}"]
                    cl = parsed_s1["claims"].get(t["method"])
                    c_ent["claims"] += 1
                    if lbl == "correct":
                        c_ent["correct"] += 1
                    else:
                        c_ent["any_error"] += 1
                    if lbl == "misattributed":
                        c_ent["misattributed"] += 1
                        mis_k += 1
                        if cl and cl.get("number") in stale_nums:
                            c_ent["stale_retained"] += 1
                        elif cl and cl.get("number") in act_nums:
                            c_ent["active_decoy_copied"] += 1
                block_2b_mis[g][pc].append(mis_k / 2.0)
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
    )
    c_pos_neg = paired_summary(
        {g: 0.5 * (b2b_means[g]["near_pos"] + b2b_means[g]["far_pos"]) - 0.5 * (b2b_means[g]["near_neg"] + b2b_means[g]["far_neg"]) for g in b2b_means},
        block_dom,
    )
    c_prox_x_sign = paired_summary(
        {g: (b2b_means[g]["near_pos"] - b2b_means[g]["far_pos"]) - (b2b_means[g]["near_neg"] - b2b_means[g]["far_neg"]) for g in b2b_means},
        block_dom,
    )
    family_2b = [
        {"contrast": "Near - Far (Within-Block, Matched Row Order & Neutral Draft)", **c_near_far},
        {"contrast": "Sign (+) - (-) (Within-Block Common Support)", **c_pos_neg},
        {"contrast": "Proximity x Sign Interaction (Near-Far)_+ - (Near-Far)_-", **c_prox_x_sign},
    ]
    apply_holm(family_2b)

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

    for b in blocks_2c:
        g = b["group"]
        mm = b["multimetric_2c"]
        for fam in models_adapter.MODEL_FAMILIES:
            stoch_rates = []
            for d_tag, *_ in study2_runner_v4.DECODE_CONFIGS:
                rec = gen_cache[f"2C::{g}::{d_tag}::{fam}"]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                dst = decode_stats[d_tag]
                dst["revisions"] += 1
                mis_k = 0
                for lbl in sc["labels"].values():
                    dst["claims"] += 1
                    if lbl == "correct":
                        dst["correct"] += 1
                    else:
                        dst["any_error"] += 1
                    if lbl == "misattributed":
                        dst["misattributed"] += 1
                        mis_k += 1
                rate = mis_k / len(mm["targets"])
                if d_tag == "greedy_s42":
                    by_fam_greedy_vs_stoch[fam]["greedy"].append(rate)
                else:
                    stoch_rates.append(rate)
                    by_fam_greedy_vs_stoch[fam]["stochastic"].append(rate)
            within_prompt_sds.append(pstdev(stoch_rates))

    audited_2c = []
    for b in blocks_2c:
        mm = b["multimetric_2c"]
        for fam in models_adapter.MODEL_FAMILIES:
            ann_a, ann_b, ver_f = study2_runner_v4.ANNOTATOR_ROTATION_V4[fam]
            for d_tag in ("greedy_s42", "temp07_s101"):
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                rec = gen_cache[gkey]
                sc = study2_scorer_v4.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                pa = arena_external_v4.parse_annotator_json(ann_cache[f"{gkey}::ann_a::{ann_a}"]["raw_response"])
                pb = arena_external_v4.parse_annotator_json(ann_cache[f"{gkey}::ann_b::{ann_b}"]["raw_response"])
                pv = arena_external_v4.parse_annotator_json(ann_cache[f"{gkey}::llm_ver::{ver_f}"]["raw_response"])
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
    }

    summary = {
        "experiment_2a_orthogonal_draft_x_size": {
            "n_blocks": len(blocks_2a),
            "revisions": sum(x["revisions"] for x in cell_2a_counts.values()),
            "claims": sum(x["claims"] for x in cell_2a_counts.values()),
            "cells": cells_2a,
            "confirmatory_contrasts_m4": family_2a,
            "diagnostic_contrasts": extra_2a,
        },
        "experiment_2b_within_block_proximity_x_sign": {
            "n_blocks": len(held_blocks),
            "revisions": sum(x["revisions"] for x in cell_2b_counts.values()),
            "claims": sum(x["claims"] for x in cell_2b_counts.values()),
            "cells": cells_2b,
            "confirmatory_contrasts_m3": family_2b,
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
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=V4_DIR / "study2-analysis-v4.json")
    args = parser.parse_args()
    res = analyze_study2(args.out)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
