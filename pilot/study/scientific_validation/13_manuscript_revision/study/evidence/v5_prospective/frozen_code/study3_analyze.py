from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
import random
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import study3_scorer

S3_ROOT = HERE.parent
MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
ARMS = ("stale", "placeholder")


def paired_sign_flip_p(diffs: list[float], n_mc: int = 100000, seed: int = 20261124) -> float:
    arr = np.asarray(diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) == 0:
        return 1.0
    obs = abs(float(np.sum(nz)))
    k = len(nz)
    if k <= 20:
        exceed = sum(
            1
            for signs in itertools.product((-1.0, 1.0), repeat=k)
            if abs(float(np.dot(nz, signs))) >= obs - 1e-12
        )
        return float(exceed / (1 << k))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, k))
    totals = np.abs(signs @ nz)
    return float((np.sum(totals >= obs - 1e-12) + 1) / (n_mc + 1))


def exact_domain_sign_flip_p(domain_diffs: list[float]) -> float:
    arr = np.asarray(domain_diffs, dtype=float)
    nz = arr[np.abs(arr) > 1e-12]
    if len(nz) == 0:
        return 1.0
    obs = abs(float(np.sum(nz)))
    k = len(nz)
    exceed = sum(
        1
        for signs in itertools.product((-1.0, 1.0), repeat=k)
        if abs(float(np.dot(nz, signs))) >= obs - 1e-12
    )
    return float(exceed / (1 << k))


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    indexed = sorted(enumerate(pvals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_i, pv) in enumerate(indexed):
        val = min(1.0, pv * (m - rank))
        running_max = max(running_max, val)
        adj[orig_i] = running_max
    return adj


def summarize_paired_contrast(
    block_arm_means: dict[str, dict[str, float]],
    block_domain: dict[str, str],
) -> dict:
    bkeys = sorted(block_arm_means.keys())
    stale_vals = [block_arm_means[g]["stale"] for g in bkeys]
    ph_vals = [block_arm_means[g]["placeholder"] for g in bkeys]
    diffs = [s - p for s, p in zip(stale_vals, ph_vals)]
    arr = np.asarray(diffs, dtype=float)
    est = float(np.mean(arr))
    sd_b = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    se_b = sd_b / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    t_b = float(stats.t.ppf(0.975, df=max(1, len(arr) - 1)))
    t_stat = est / se_b if se_b > 1e-15 else 0.0
    ttest_p = float(2.0 * stats.t.sf(abs(t_stat), df=max(1, len(arr) - 1))) if se_b > 1e-15 else 1.0
    perm_p = paired_sign_flip_p(diffs)

    by_dom: dict[str, list[float]] = defaultdict(list)
    for g, d in zip(bkeys, diffs):
        by_dom[block_domain[g]].append(d)
    dom_names = sorted(by_dom.keys())
    dom_means = [mean(by_dom[dn]) for dn in dom_names]
    arr_d = np.asarray(dom_means, dtype=float)
    est_d = float(np.mean(arr_d))
    sd_d = float(np.std(arr_d, ddof=1)) if len(arr_d) > 1 else 0.0
    se_d = sd_d / math.sqrt(len(arr_d)) if len(arr_d) > 1 else 0.0
    t_d = float(stats.t.ppf(0.975, df=max(1, len(arr_d) - 1)))
    dom_p = exact_domain_sign_flip_p(dom_means)

    return {
        "contrast": "Stale - Placeholder",
        "n_blocks": len(bkeys),
        "n_domains": len(dom_names),
        "stale_mean_pct": round(float(np.mean(stale_vals)) * 100.0, 2),
        "placeholder_mean_pct": round(float(np.mean(ph_vals)) * 100.0, 2),
        "estimate_pp": round(est * 100.0, 2),
        "paired_block_sd_pp": round(sd_b * 100.0, 2),
        "block_se_pp": round(se_b * 100.0, 3),
        "block_t95_pp": [round((est - t_b * se_b) * 100.0, 2), round((est + t_b * se_b) * 100.0, 2)],
        "paired_ttest_p": round(ttest_p, 6),
        "permutation_p": round(perm_p, 6),
        "domain_mean_pp": round(est_d * 100.0, 2),
        "domain_se_pp": round(se_d * 100.0, 3),
        "domain_t95_pp": [round((est_d - t_d * se_d) * 100.0, 2), round((est_d + t_d * se_d) * 100.0, 2)],
        "domain_exact_signflip_p": round(dom_p, 6),
        "by_domain_diff_pp": {dn: round(mean(by_dom[dn]) * 100.0, 2) for dn in dom_names},
        "positive_diff_blocks": int(sum(1 for d in diffs if d > 1e-12)),
        "zero_diff_blocks": int(sum(1 for d in diffs if abs(d) <= 1e-12)),
        "negative_diff_blocks": int(sum(1 for d in diffs if d < -1e-12)),
    }


def compute_power_justification(
    dev_generations: dict[str, dict],
    cases_obj: dict,
    out_path: Path,
) -> dict:
    dev_blocks = [b for b in cases_obj["blocks"] if b["split_role"] == "train_dev"]
    b_map = {b["group"]: b for b in dev_blocks}
    b_dom = {b["group"]: b["subforum"] for b in dev_blocks}
    arm_vals: dict[str, dict[str, list[int]]] = {
        b["group"]: {"stale": [], "placeholder": []} for b in dev_blocks
    }
    for key, rec in sorted(dev_generations.items()):
        _, g, arm, _ = key.split("::")
        b = b_map[g]
        sc = study3_scorer.score_passage_v5(rec["revision"], b["targets"], b["shown_rows_16"], b["stale_seed_scores"])
        for cl in sc["target_claims"]:
            arm_vals[g][arm].append(int(cl["fixed16_target_numeric_error"]))

    b_means = {
        g: {arm: mean(vals) for arm, vals in av.items()}
        for g, av in arm_vals.items()
    }
    dev_summary = summarize_paired_contrast(b_means, b_dom)
    sigma_dev = max(12.0, float(dev_summary["paired_block_sd_pp"]))
    sigma_prior_s2a = 16.90
    sigma_conservative = max(sigma_dev, sigma_prior_s2a)

    def power_paired_t(n_b: int, delta_pp: float, sd_pp: float, alpha: float = 0.05) -> float:
        df = n_b - 1
        ncp = (delta_pp / sd_pp) * math.sqrt(n_b)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df))
        pwr = float(stats.nct.sf(t_crit, df=df, nc=ncp) + stats.nct.cdf(-t_crit, df=df, nc=ncp))
        return round(pwr, 4)

    grid = {}
    for n_b in (18, 24, 30, 36):
        grid[str(n_b)] = {
            "power_at_10pp_prior_sd": power_paired_t(n_b, 10.0, sigma_prior_s2a),
            "power_at_10pp_dev_sd": power_paired_t(n_b, 10.0, sigma_dev),
            "power_at_10pp_conservative_sd": power_paired_t(n_b, 10.0, sigma_conservative),
            "power_at_15pp_conservative_sd": power_paired_t(n_b, 15.0, sigma_conservative),
        }

    payload = {
        "minimum_practically_meaningful_effect_pp": 10.0,
        "alpha_two_sided": 0.05,
        "selected_heldout_blocks_B": 30,
        "selected_domains_G": 6,
        "blocks_per_domain": 5,
        "scheduled_heldout_revisions": 240,
        "scheduled_heldout_target_claims": 480,
        "train_dev_pilot_summary": dev_summary,
        "sigma_prior_study2a_pp": sigma_prior_s2a,
        "sigma_train_dev_pp": round(sigma_dev, 2),
        "sigma_conservative_used_pp": round(sigma_conservative, 2),
        "power_at_selected_B30_delta10pp": grid["30"]["power_at_10pp_conservative_sd"],
        "power_grid_by_B": grid,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def analyze_heldout_v5(
    cases_path: Path = S3_ROOT / "cases_v5.json",
    raw_path: Path = S3_ROOT / "heldout_raw_generations_v5.json",
    out_path: Path = S3_ROOT / "study3_analysis_v5.json",
) -> dict:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    held_blocks = [b for b in cases["blocks"] if b["split_role"] == "sealed_heldout"]
    b_map = {b["group"]: b for b in held_blocks}
    b_dom = {b["group"]: b["subforum"] for b in held_blocks}
    gens = json.loads(raw_path.read_text(encoding="utf-8"))

    expected_keys = {
        f"S3::{b['group']}::{arm}::{fam}"
        for b in held_blocks
        for arm in ARMS
        for fam in MODEL_FAMILIES
    }
    missing_keys = sorted(expected_keys - set(gens.keys()))
    if missing_keys:
        raise RuntimeError(f"Missing scheduled heldout generations ({len(missing_keys)}): {missing_keys[:5]}")

    ep_err: dict[str, dict[str, list[int]]] = {b["group"]: {"stale": [], "placeholder": []} for b in held_blocks}
    ep_ref: dict[str, dict[str, list[int]]] = {b["group"]: {"stale": [], "placeholder": []} for b in held_blocks}
    ep_seed: dict[str, dict[str, list[int]]] = {b["group"]: {"stale": [], "placeholder": []} for b in held_blocks}

    arm_totals = {
        arm: {"revisions": 0, "claims": 0, "numeric_error": 0, "ref_match": 0, "stale_seed_kept": 0, "label_counts": Counter(), "v0_accept": 0, "v4_accept": 0, "v4_arth_accept": 0, "v4_strict_accept": 0}
        for arm in ARMS
    }
    by_family: dict[str, dict[str, list[int]]] = {fam: {"stale": [], "placeholder": []} for fam in MODEL_FAMILIES}
    by_slot: dict[int, dict[str, list[int]]] = {0: {"stale": [], "placeholder": []}, 6: {"stale": [], "placeholder": []}, 13: {"stale": [], "placeholder": []}}
    per_passage_rows = []

    for key in sorted(expected_keys):
        _, g, arm, fam = key.split("::")
        b = b_map[g]
        rec = gens[key]
        sc = study3_scorer.score_passage_v5(rec["revision"], b["targets"], b["shown_rows_16"], b["stale_seed_scores"])
        arm_totals[arm]["revisions"] += 1
        arm_totals[arm]["v0_accept"] += int(sc["verifiers"]["V0_token_set_membership"])
        arm_totals[arm]["v4_accept"] += int(sc["verifiers"]["V4_full_scope_gate"])
        arm_totals[arm]["v4_arth_accept"] += int(sc["verifiers"]["V4_arth_gate"])
        arm_totals[arm]["v4_strict_accept"] += int(sc["verifiers"]["V4_strict_gate"])

        for cl in sc["target_claims"]:
            ne = int(cl["fixed16_target_numeric_error"])
            rm = int(cl["fixed16_reference_row_match"])
            sk = int(cl["exact_stale_seed_retention"])
            ep_err[g][arm].append(ne)
            ep_ref[g][arm].append(rm)
            ep_seed[g][arm].append(sk)
            arm_totals[arm]["claims"] += 1
            arm_totals[arm]["numeric_error"] += ne
            arm_totals[arm]["ref_match"] += rm
            arm_totals[arm]["stale_seed_kept"] += sk
            arm_totals[arm]["label_counts"][cl["label"]] += 1
            by_family[fam][arm].append(ne)
            by_slot[int(b["target_slot_row_index"])][arm].append(ne)

        per_passage_rows.append({
            "key": key,
            "group": g,
            "subforum": b["subforum"],
            "dataset": b["dataset"],
            "arm": arm,
            "model_family": fam,
            "target_slot_row_index": b["target_slot_row_index"],
            "passage_any_error": sc["passage_any_error"],
            "passage_any_ref_match": sc["passage_any_ref_match"],
            "verifiers": sc["verifiers"],
            "target_claims": sc["target_claims"],
        })

    primary_err = summarize_paired_contrast(
        {g: {a: mean(v) for a, v in av.items()} for g, av in ep_err.items()},
        b_dom,
    )
    sec_ref = summarize_paired_contrast(
        {g: {a: mean(v) for a, v in av.items()} for g, av in ep_ref.items()},
        b_dom,
    )
    sec_seed = summarize_paired_contrast(
        {g: {a: mean(v) for a, v in av.items()} for g, av in ep_seed.items()},
        b_dom,
    )
    sec_holm = holm_adjust([sec_ref["permutation_p"], sec_seed["permutation_p"]])
    sec_ref["holm_m2_p"] = round(sec_holm[0], 6)
    sec_seed["holm_m2_p"] = round(sec_holm[1], 6)

    arm_summary = {}
    for arm, tot in arm_totals.items():
        nc = tot["claims"]
        nr = tot["revisions"]
        arm_summary[arm] = {
            "revisions": nr,
            "claims": nc,
            "numeric_error": tot["numeric_error"],
            "numeric_error_pct": round(tot["numeric_error"] / nc * 100.0, 2),
            "reference_row_match": tot["ref_match"],
            "reference_row_match_pct": round(tot["ref_match"] / nc * 100.0, 2),
            "exact_stale_seed_kept": tot["stale_seed_kept"],
            "exact_stale_seed_kept_pct": round(tot["stale_seed_kept"] / nc * 100.0, 2),
            "label_counts": dict(tot["label_counts"]),
            "v0_accept_pct": round(tot["v0_accept"] / nr * 100.0, 2),
            "v4_accept_pct": round(tot["v4_accept"] / nr * 100.0, 2),
            "v4_arth_accept_pct": round(tot["v4_arth_accept"] / nr * 100.0, 2),
            "v4_strict_accept_pct": round(tot["v4_strict_accept"] / nr * 100.0, 2),
        }

    fam_summary = {
        fam: {
            "stale_error_pct": round(mean(vals["stale"]) * 100.0, 2),
            "placeholder_error_pct": round(mean(vals["placeholder"]) * 100.0, 2),
            "diff_pp": round((mean(vals["stale"]) - mean(vals["placeholder"])) * 100.0, 2),
        }
        for fam, vals in by_family.items()
    }
    slot_summary = {
        f"row_{sl}": {
            "descriptive_between_block_only": True,
            "n_blocks": 10,
            "stale_error_pct": round(mean(vals["stale"]) * 100.0, 2),
            "placeholder_error_pct": round(mean(vals["placeholder"]) * 100.0, 2),
            "diff_pp": round((mean(vals["stale"]) - mean(vals["placeholder"])) * 100.0, 2),
        }
        for sl, vals in sorted(by_slot.items())
    }

    result = {
        "study_id": "study3_v5_prospective_stale_vs_placeholder",
        "split": "sealed_heldout",
        "n_blocks": len(held_blocks),
        "n_domains": 6,
        "scheduled_revisions": 240,
        "observed_revisions": len(expected_keys),
        "missing_revisions": 0,
        "scheduled_claims": 480,
        "arm_summaries": arm_summary,
        "primary_confirmatory_endpoint_m1": {
            "endpoint": "fixed16_target_numeric_error",
            **primary_err,
        },
        "secondary_endpoints_holm_m2": {
            "fixed16_reference_row_match": sec_ref,
            "exact_stale_seed_retention": sec_seed,
        },
        "by_model_family_descriptive": fam_summary,
        "by_target_slot_descriptive_between_block": slot_summary,
        "human_gold_verification_status": "NEEDS_HUMANS",
        "per_passage_scores": per_passage_rows,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, default=S3_ROOT / "cases_v5.json")
    parser.add_argument("--raw", type=Path, default=S3_ROOT / "heldout_raw_generations_v5.json")
    parser.add_argument("--out", type=Path, default=S3_ROOT / "study3_analysis_v5.json")
    args = parser.parse_args()
    res = analyze_heldout_v5(args.cases, args.raw, args.out)
    print(json.dumps({
        "arm_summaries": res["arm_summaries"],
        "primary_m1": res["primary_confirmatory_endpoint_m1"],
        "secondary_m2": res["secondary_endpoints_holm_m2"],
    }, indent=2))


if __name__ == "__main__":
    main()
