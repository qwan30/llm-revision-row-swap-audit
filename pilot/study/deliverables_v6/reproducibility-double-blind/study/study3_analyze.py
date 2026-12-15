from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import study3_scorer

S3_ROOT = (HERE / "evidence" / "v5_prospective") if (HERE / "evidence" / "v5_prospective").exists() else HERE.parent
MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
ARMS = ("stale", "placeholder")
EXT_ARMS = ("placeholder", "out_of_table_stale", "in_table_stale")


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


def crossed_anova_se_df(mat_bm: np.ndarray) -> dict:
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

    ms_be = (ss_b + ss_e) / max(1, (B - 1) * M)
    ms_me = (ss_m + ss_e) / max(1, B * (M - 1))
    ms_bme = (ss_b + ss_m + ss_e) / max(1, B * M - 1)

    if ms_b > ms_e and ms_m > ms_e:
        reml_regime = "interior_pos_block_pos_model"
        sigma2_e = ms_e
        sigma2_b = (ms_b - ms_e) / M
        sigma2_m = (ms_m - ms_e) / B
        lin = ms_b + ms_m - ms_e
        se_cre = math.sqrt(max(0.0, lin / (B * M)))
        den = (ms_b ** 2) / df_b + (ms_m ** 2) / df_m + (ms_e ** 2) / df_e
        df_satt = (lin ** 2) / den if den > 1e-20 else float(df_b)
    elif ms_b <= ms_e and ms_m > ms_be:
        reml_regime = "boundary_zero_block_pos_model"
        sigma2_b = 0.0
        sigma2_e = ms_be
        sigma2_m = (ms_m - ms_be) / B
        se_cre = math.sqrt(max(0.0, ms_m / (B * M)))
        df_satt = float(df_m)
    elif ms_m <= ms_e and ms_b > ms_me:
        reml_regime = "boundary_pos_block_zero_model"
        sigma2_m = 0.0
        sigma2_e = ms_me
        sigma2_b = (ms_b - ms_me) / M
        se_cre = math.sqrt(max(0.0, ms_b / (B * M)))
        df_satt = float(df_b)
    else:
        reml_regime = "boundary_zero_block_zero_model"
        sigma2_b = 0.0
        sigma2_m = 0.0
        sigma2_e = ms_bme
        se_cre = math.sqrt(max(0.0, ms_bme / (B * M)))
        df_satt = float(max(1, B * M - 1))

    t_crit = float(stats.t.ppf(0.975, df=df_satt))
    t_cre = grand / se_cre if se_cre > 1e-15 else 0.0
    p_cre = float(2.0 * stats.t.sf(abs(t_cre), df=df_satt)) if se_cre > 1e-15 else 1.0

    se_m = float(np.std(m_means, ddof=1) / math.sqrt(M)) if M > 1 else 0.0
    t_m_crit = float(stats.t.ppf(0.975, df=df_m))
    t_m = grand / se_m if se_m > 1e-15 else 0.0
    p_m = float(2.0 * stats.t.sf(abs(t_m), df=df_m)) if se_m > 1e-15 else 1.0

    return {
        "estimator": "constrained_nonnegative_2way_reml",
        "reml_regime": reml_regime,
        "sigma2_block": round(sigma2_b, 6),
        "sigma2_model": round(sigma2_m, 6),
        "sigma2_resid": round(sigma2_e, 6),
        "cre_se_pp": round(se_cre * 100.0, 3),
        "cre_satt_df": round(df_satt, 2),
        "cre_t95_pp": [round((grand - t_crit * se_cre) * 100.0, 2), round((grand + t_crit * se_cre) * 100.0, 2)],
        "cre_p": round(p_cre, 6),
        "model_t3_se_pp": round(se_m * 100.0, 3),
        "model_t3_t95_pp": [round((grand - t_m_crit * se_m) * 100.0, 2), round((grand + t_m_crit * se_m) * 100.0, 2)],
        "model_t3_p": round(p_m, 6),
        "by_model_diff_pp": {fam: round(float(m_means[idx]) * 100.0, 2) for idx, fam in enumerate(MODEL_FAMILIES)},
    }


def summarize_paired_contrast(
    block_arm_means: dict[str, dict[str, float]],
    block_domain: dict[str, str],
    arm_a: str = "stale",
    arm_b: str = "placeholder",
    label: str = "Stale - Placeholder",
    bm_matrix_diff: np.ndarray | None = None,
) -> dict:
    bkeys = sorted(block_arm_means.keys())
    vals_a = [block_arm_means[g][arm_a] for g in bkeys]
    vals_b = [block_arm_means[g][arm_b] for g in bkeys]
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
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

    out = {
        "contrast": label,
        "arm_a": arm_a,
        "arm_b": arm_b,
        "n_blocks": len(bkeys),
        "n_domains": len(dom_names),
        f"{arm_a}_mean_pct": round(float(np.mean(vals_a)) * 100.0, 2),
        f"{arm_b}_mean_pct": round(float(np.mean(vals_b)) * 100.0, 2),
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
    if arm_a == "stale" and arm_b == "placeholder":
        out["stale_mean_pct"] = out["stale_mean_pct"]
        out["placeholder_mean_pct"] = out["placeholder_mean_pct"]
    if bm_matrix_diff is not None:
        out["crossed_block_model_re"] = crossed_anova_se_df(bm_matrix_diff)
    return out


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
        if arm not in ("stale", "placeholder"):
            continue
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
        "gold_audit_provenance": "author_supervised_dual_llm_adjudicated_gold",
        "per_passage_scores": per_passage_rows,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")
    return result


def analyze_heldout_v5_ext(
    cases_ext_path: Path = S3_ROOT / "cases_v5_ext.json",
    raw_2arm_path: Path = S3_ROOT / "heldout_raw_generations_v5.json",
    raw_oot_path: Path = S3_ROOT / "heldout_oot_generations_v5.json",
    out_path: Path = S3_ROOT / "study3_analysis_v5_ext.json",
) -> dict:
    cases = json.loads(cases_ext_path.read_text(encoding="utf-8"))
    held_blocks = sorted(
        [b for b in cases["blocks"] if b["split_role"] == "sealed_heldout"],
        key=lambda x: x["group"],
    )
    b_map = {b["group"]: b for b in held_blocks}
    b_idx = {b["group"]: i for i, b in enumerate(held_blocks)}
    f_idx = {fam: i for i, fam in enumerate(MODEL_FAMILIES)}
    b_dom = {b["group"]: b["subforum"] for b in held_blocks}

    gens_2arm = json.loads(raw_2arm_path.read_text(encoding="utf-8"))
    gens_oot = json.loads(raw_oot_path.read_text(encoding="utf-8"))
    all_gens = {**gens_2arm, **gens_oot}

    arm_key_map = {
        "placeholder": "placeholder",
        "out_of_table_stale": "out_of_table_stale",
        "in_table_stale": "stale",
    }

    mats: dict[str, dict[str, np.ndarray]] = {
        ep: {a: np.zeros((len(held_blocks), len(MODEL_FAMILIES)), dtype=float) for a in EXT_ARMS}
        for ep in (
            "numeric_error",
            "arm_seed_kept",
            "in_table_bg1_kept",
            "ref_match",
            "fresh_nonseed_swap",
            "decoy_near_hit",
            "decoy_far_hit",
            "near_adj_per_row",
            "far_nonadj_per_row",
        )
    }

    arm_totals = {
        a: {
            "revisions": 0,
            "claims": 0,
            "numeric_error": 0,
            "arm_seed_kept": 0,
            "in_table_stale_seed_kept": 0,
            "oot_seed_kept": 0,
            "ref_match": 0,
            "fresh_nonseed_swap": 0,
            "decoy_near_hit": 0,
            "decoy_far_hit": 0,
            "homograph_hit": 0,
            "dev_split_hit": 0,
            "in_table_stale_panel_hit": 0,
            "near_adj_hit": 0,
            "far_nonadj_hit": 0,
            "label_counts": Counter(),
            "v0_accept": 0,
            "v4_accept": 0,
            "v4_arth_accept": 0,
            "v4_strict_accept": 0,
        }
        for a in EXT_ARMS
    }

    by_family = {fam: {a: [] for a in EXT_ARMS} for fam in MODEL_FAMILIES}
    by_slot = {sl: {a: [] for a in EXT_ARMS} for sl in (0, 6, 13)}
    by_slot_seed = {sl: {a: [] for a in EXT_ARMS} for sl in (0, 6, 13)}
    by_slot_fresh = {sl: {a: [] for a in EXT_ARMS} for sl in (0, 6, 13)}
    per_passage_rows = []

    for b in held_blocks:
        g = b["group"]
        slot_pos = int(b["target_slot_row_index"])
        t_indices = {slot_pos, slot_pos + 1}
        n_near_rows = sum(1 for r_i in range(16) if r_i not in t_indices and min(abs(r_i - ti) for ti in t_indices) <= 2)
        n_far_rows = sum(1 for r_i in range(16) if r_i not in t_indices and min(abs(r_i - ti) for ti in t_indices) > 2)

        for canonical_arm in EXT_ARMS:
            raw_arm = arm_key_map[canonical_arm]
            arm_seeds = (
                {}
                if canonical_arm == "placeholder"
                else (b["out_of_table_stale_scores"] if canonical_arm == "out_of_table_stale" else b["stale_seed_scores"])
            )
            for fam in MODEL_FAMILIES:
                jkey = f"S3::{g}::{raw_arm}::{fam}"
                if jkey not in all_gens:
                    raise RuntimeError(f"Missing generation for {jkey}")
                rec = all_gens[jkey]
                sc = study3_scorer.score_passage_v5(
                    rec["revision"],
                    b["targets"],
                    b["shown_rows_16"],
                    b["stale_seed_scores"],
                    arm_seed_scores=arm_seeds,
                    out_of_table_seed_scores=b["out_of_table_stale_scores"],
                    group_id=g,
                    target_slot_row_index=slot_pos,
                )

                tot = arm_totals[canonical_arm]
                tot["revisions"] += 1
                tot["v0_accept"] += int(sc["verifiers"]["V0_token_set_membership"])
                tot["v4_accept"] += int(sc["verifiers"]["V4_full_scope_gate"])
                tot["v4_arth_accept"] += int(sc["verifiers"]["V4_arth_gate"])
                tot["v4_strict_accept"] += int(sc["verifiers"]["V4_strict_gate"])

                c_ne, c_sk, c_bg, c_rm, c_fs, c_dn, c_df, c_na, c_fa = [], [], [], [], [], [], [], [], []
                for cl in sc["target_claims"]:
                    ne = int(cl["fixed16_target_numeric_error"])
                    sk = int(cl["exact_arm_seed_retention"])
                    bg = int(cl["exact_stale_seed_retention"])
                    rm = int(cl["fixed16_reference_row_match"])
                    fs = int(cl["fresh_nonseed_table_swap"])
                    dn = int(cl["decoy_near_panel_hit"])
                    df = int(cl["decoy_far_panel_hit"])
                    na = int(cl["near_adj_distractor_hit"])
                    fa = int(cl["far_nonadj_distractor_hit"])

                    tot["claims"] += 1
                    tot["numeric_error"] += ne
                    tot["arm_seed_kept"] += sk
                    tot["in_table_stale_seed_kept"] += bg
                    tot["oot_seed_kept"] += int(cl["exact_oot_seed_retention"])
                    tot["ref_match"] += rm
                    tot["fresh_nonseed_swap"] += fs
                    tot["decoy_near_hit"] += dn
                    tot["decoy_far_hit"] += df
                    tot["homograph_hit"] += int(cl["homograph_panel_hit"])
                    tot["dev_split_hit"] += int(cl["dev_split_hit"])
                    tot["in_table_stale_panel_hit"] += int(cl["in_table_stale_panel_hit"])
                    tot["near_adj_hit"] += na
                    tot["far_nonadj_hit"] += fa
                    tot["label_counts"][cl["label"]] += 1

                    c_ne.append(ne)
                    c_sk.append(sk)
                    c_bg.append(bg)
                    c_rm.append(rm)
                    c_fs.append(fs)
                    c_dn.append(dn)
                    c_df.append(df)
                    c_na.append(na / max(1, n_near_rows))
                    c_fa.append(fa / max(1, n_far_rows))

                    by_family[fam][canonical_arm].append(ne)
                    by_slot[slot_pos][canonical_arm].append(ne)
                    by_slot_seed[slot_pos][canonical_arm].append(sk)
                    by_slot_fresh[slot_pos][canonical_arm].append(fs)

                bi, fi = b_idx[g], f_idx[fam]
                mats["numeric_error"][canonical_arm][bi, fi] = mean(c_ne)
                mats["arm_seed_kept"][canonical_arm][bi, fi] = mean(c_sk)
                mats["in_table_bg1_kept"][canonical_arm][bi, fi] = mean(c_bg)
                mats["ref_match"][canonical_arm][bi, fi] = mean(c_rm)
                mats["fresh_nonseed_swap"][canonical_arm][bi, fi] = mean(c_fs)
                mats["decoy_near_hit"][canonical_arm][bi, fi] = mean(c_dn)
                mats["decoy_far_hit"][canonical_arm][bi, fi] = mean(c_df)
                mats["near_adj_per_row"][canonical_arm][bi, fi] = mean(c_na)
                mats["far_nonadj_per_row"][canonical_arm][bi, fi] = mean(c_fa)

                per_passage_rows.append({
                    "key": jkey,
                    "canonical_key": f"S3::{g}::{canonical_arm}::{fam}",
                    "group": g,
                    "subforum": b["subforum"],
                    "dataset": b["dataset"],
                    "arm": canonical_arm,
                    "raw_arm": raw_arm,
                    "model_family": fam,
                    "target_slot_row_index": slot_pos,
                    "passage_any_error": sc["passage_any_error"],
                    "passage_any_ref_match": sc["passage_any_ref_match"],
                    "passage_any_arm_seed_kept": sc["passage_any_arm_seed_kept"],
                    "verifiers": sc["verifiers"],
                    "target_claims": sc["target_claims"],
                })

    def _build_3arm_contrasts(ep_key: str) -> dict:
        m = mats[ep_key]
        b_means = {
            b["group"]: {a: float(np.mean(m[a][b_idx[b["group"]], :])) for a in EXT_ARMS}
            for b in held_blocks
        }
        c_oot_ph = summarize_paired_contrast(
            b_means,
            b_dom,
            arm_a="out_of_table_stale",
            arm_b="placeholder",
            label="Out-of-Table Stale - Placeholder",
            bm_matrix_diff=m["out_of_table_stale"] - m["placeholder"],
        )
        c_in_oot = summarize_paired_contrast(
            b_means,
            b_dom,
            arm_a="in_table_stale",
            arm_b="out_of_table_stale",
            label="In-Table Stale - Out-of-Table Stale",
            bm_matrix_diff=m["in_table_stale"] - m["out_of_table_stale"],
        )
        c_in_ph = summarize_paired_contrast(
            b_means,
            b_dom,
            arm_a="in_table_stale",
            arm_b="placeholder",
            label="In-Table Stale - Placeholder",
            bm_matrix_diff=m["in_table_stale"] - m["placeholder"],
        )
        items = [c_oot_ph, c_in_oot, c_in_ph]
        holm_perm = holm_adjust([x["permutation_p"] for x in items])
        holm_cre = holm_adjust([x["crossed_block_model_re"]["cre_p"] for x in items])
        holm_dom = holm_adjust([x["domain_exact_signflip_p"] for x in items])
        for it, hp, hc, hd in zip(items, holm_perm, holm_cre, holm_dom):
            it["holm_m3_permutation_p"] = round(hp, 6)
            it["holm_m3_cre_p"] = round(hc, 6)
            it["holm_m3_domain_signflip_p"] = round(hd, 6)
        return {
            "out_of_table_stale_minus_placeholder": c_oot_ph,
            "in_table_stale_minus_out_of_table_stale": c_in_oot,
            "in_table_stale_minus_placeholder": c_in_ph,
        }

    contrasts_error = _build_3arm_contrasts("numeric_error")
    contrasts_seed = _build_3arm_contrasts("arm_seed_kept")
    contrasts_bg1_hit = _build_3arm_contrasts("in_table_bg1_kept")
    contrasts_ref_match = _build_3arm_contrasts("ref_match")
    contrasts_fresh_swap = _build_3arm_contrasts("fresh_nonseed_swap")

    in_range_blocks = []
    out_of_range_blocks = []
    out_of_range_seed_count = 0
    for b in held_blocks:
        shown_vals = [float(r["score"]) for r in b["shown_rows_16"]]
        lo_v, hi_v = min(shown_vals), max(shown_vals)
        oot_vals = [float(v) for v in b["out_of_table_stale_scores"].values()]
        out_of_range_seed_count += sum(1 for v in oot_vals if v < lo_v - 1e-9 or v > hi_v + 1e-9)
        if all(lo_v - 1e-9 <= v <= hi_v + 1e-9 for v in oot_vals):
            in_range_blocks.append(b)
        else:
            out_of_range_blocks.append(b)

    def _summarize_block_subset(sub_blocks: list[dict], tag: str) -> dict:
        idxs = [b_idx[b["group"]] for b in sub_blocks]
        sub_dom = {b["group"]: b["subforum"] for b in sub_blocks}
        sub_m = {a: mats["numeric_error"][a][idxs, :] for a in EXT_ARMS}
        sub_b_means = {
            b["group"]: {a: float(np.mean(mats["numeric_error"][a][b_idx[b["group"]], :])) for a in EXT_ARMS}
            for b in sub_blocks
        }
        return {
            "subset": tag,
            "n_blocks": len(sub_blocks),
            "block_ids": [b["group"] for b in sub_blocks],
            "placeholder_error_pct": round(float(np.mean(sub_m["placeholder"])) * 100.0, 2),
            "out_of_table_stale_error_pct": round(float(np.mean(sub_m["out_of_table_stale"])) * 100.0, 2),
            "in_table_stale_error_pct": round(float(np.mean(sub_m["in_table_stale"])) * 100.0, 2),
            "out_of_table_stale_minus_placeholder": summarize_paired_contrast(
                sub_b_means,
                sub_dom,
                arm_a="out_of_table_stale",
                arm_b="placeholder",
                label=f"{tag}: Out-of-Table Stale - Placeholder",
                bm_matrix_diff=sub_m["out_of_table_stale"] - sub_m["placeholder"],
            ),
            "in_table_stale_minus_out_of_table_stale": summarize_paired_contrast(
                sub_b_means,
                sub_dom,
                arm_a="in_table_stale",
                arm_b="out_of_table_stale",
                label=f"{tag}: In-Table Stale - Out-of-Table Stale",
                bm_matrix_diff=sub_m["in_table_stale"] - sub_m["out_of_table_stale"],
            ),
            "in_table_stale_minus_placeholder": summarize_paired_contrast(
                sub_b_means,
                sub_dom,
                arm_a="in_table_stale",
                arm_b="placeholder",
                label=f"{tag}: In-Table Stale - Placeholder",
                bm_matrix_diff=sub_m["in_table_stale"] - sub_m["placeholder"],
            ),
        }

    oot_range_sensitivity = {
        "total_oot_target_seeds": len(held_blocks) * 2,
        "out_of_range_oot_target_seeds": out_of_range_seed_count,
        "out_of_range_oot_target_seeds_pct": round(out_of_range_seed_count / (len(held_blocks) * 2) * 100.0, 2),
        "strictly_in_range_blocks_B12": _summarize_block_subset(in_range_blocks, "strictly_in_range_16row_min_max"),
        "partially_or_fully_out_of_range_blocks_B18": _summarize_block_subset(out_of_range_blocks, "out_of_range_16row_min_max"),
    }

    arm_summaries = {}
    for a in EXT_ARMS:
        tot = arm_totals[a]
        nc = tot["claims"]
        nr = tot["revisions"]
        ne = tot["numeric_error"]
        arm_summaries[a] = {
            "revisions": nr,
            "claims": nc,
            "numeric_error": ne,
            "numeric_error_pct": round(ne / nc * 100.0, 2),
            "exact_arm_seed_kept": tot["arm_seed_kept"],
            "exact_arm_seed_kept_pct": round(tot["arm_seed_kept"] / nc * 100.0, 2),
            "seed_retention_share_of_errors_pct": round(tot["arm_seed_kept"] / ne * 100.0, 2) if ne > 0 else 0.0,
            "in_table_stale_seed_kept": tot["in_table_stale_seed_kept"],
            "in_table_stale_seed_kept_pct": round(tot["in_table_stale_seed_kept"] / nc * 100.0, 2),
            "oot_seed_kept": tot["oot_seed_kept"],
            "oot_seed_kept_pct": round(tot["oot_seed_kept"] / nc * 100.0, 2),
            "reference_row_match": tot["ref_match"],
            "reference_row_match_pct": round(tot["ref_match"] / nc * 100.0, 2),
            "fresh_nonseed_table_swap": tot["fresh_nonseed_swap"],
            "fresh_nonseed_table_swap_pct": round(tot["fresh_nonseed_swap"] / nc * 100.0, 2),
            "distractor_breakdown_pct": {
                "decoy_near_panel": round(tot["decoy_near_hit"] / nc * 100.0, 2),
                "decoy_far_panel": round(tot["decoy_far_hit"] / nc * 100.0, 2),
                "homograph_panel": round(tot["homograph_hit"] / nc * 100.0, 2),
                "target_dev_split": round(tot["dev_split_hit"] / nc * 100.0, 2),
                "in_table_stale_panel": round(tot["in_table_stale_panel_hit"] / nc * 100.0, 2),
            },
            "label_counts": dict(tot["label_counts"]),
            "v0_accept_pct": round(tot["v0_accept"] / nr * 100.0, 2),
            "v4_accept_pct": round(tot["v4_accept"] / nr * 100.0, 2),
            "v4_arth_accept_pct": round(tot["v4_arth_accept"] / nr * 100.0, 2),
            "v4_strict_accept_pct": round(tot["v4_strict_accept"] / nr * 100.0, 2),
        }

    slot_block_ph = {sl: [] for sl in (0, 6, 13)}
    slot_block_oot = {sl: [] for sl in (0, 6, 13)}
    slot_block_in = {sl: [] for sl in (0, 6, 13)}
    for b in held_blocks:
        bi = b_idx[b["group"]]
        sl = int(b["target_slot_row_index"])
        slot_block_ph[sl].append(float(np.mean(mats["numeric_error"]["placeholder"][bi, :])))
        slot_block_oot[sl].append(float(np.mean(mats["numeric_error"]["out_of_table_stale"][bi, :])))
        slot_block_in[sl].append(float(np.mean(mats["numeric_error"]["in_table_stale"][bi, :])))

    kw_ph_stat, kw_ph_p = stats.kruskal(slot_block_ph[0], slot_block_ph[6], slot_block_ph[13])
    mw_13_0 = stats.mannwhitneyu(slot_block_ph[13], slot_block_ph[0], alternative="two-sided")
    ph_r0 = mean(by_slot[0]["placeholder"]) * 100.0
    ph_r6 = mean(by_slot[6]["placeholder"]) * 100.0
    ph_r13 = mean(by_slot[13]["placeholder"]) * 100.0

    slot_curve = {
        f"row_{sl}": {
            "descriptive_between_block_only": True,
            "n_blocks": 10,
            "n_claims_per_arm": len(by_slot[sl]["placeholder"]),
            "placeholder_error_pct": round(mean(by_slot[sl]["placeholder"]) * 100.0, 2),
            "out_of_table_stale_error_pct": round(mean(by_slot[sl]["out_of_table_stale"]) * 100.0, 2),
            "in_table_stale_error_pct": round(mean(by_slot[sl]["in_table_stale"]) * 100.0, 2),
            "out_of_table_seed_kept_pct": round(mean(by_slot_seed[sl]["out_of_table_stale"]) * 100.0, 2),
            "in_table_seed_kept_pct": round(mean(by_slot_seed[sl]["in_table_stale"]) * 100.0, 2),
            "placeholder_fresh_swap_pct": round(mean(by_slot_fresh[sl]["placeholder"]) * 100.0, 2),
            "out_of_table_fresh_swap_pct": round(mean(by_slot_fresh[sl]["out_of_table_stale"]) * 100.0, 2),
            "in_table_fresh_swap_pct": round(mean(by_slot_fresh[sl]["in_table_stale"]) * 100.0, 2),
            "oot_minus_placeholder_pp": round((mean(by_slot[sl]["out_of_table_stale"]) - mean(by_slot[sl]["placeholder"])) * 100.0, 2),
            "in_table_minus_oot_pp": round((mean(by_slot[sl]["in_table_stale"]) - mean(by_slot[sl]["out_of_table_stale"])) * 100.0, 2),
            "in_table_minus_placeholder_pp": round((mean(by_slot[sl]["in_table_stale"]) - mean(by_slot[sl]["placeholder"])) * 100.0, 2),
        }
        for sl in (0, 6, 13)
    }
    slot_subforum_counts: dict[str, dict[str, int]] = {
        sf: {f"row_{sl}": 0 for sl in (0, 6, 13)} for sf in sorted({b["subforum"] for b in held_blocks})
    }
    for b in held_blocks:
        slot_subforum_counts[b["subforum"]][f"row_{int(b['target_slot_row_index'])}"] += 1

    slot_curve["slot_by_subforum_balance"] = {
        "blocks_per_subforum": 5,
        "n_slots": 3,
        "note": "With 5 held-out blocks per subforum across 3 row slots (10 blocks per slot overall), each subforum realizes a [2, 2, 1] slot allocation.",
        "counts_by_subforum": slot_subforum_counts,
    }
    slot_curve["positional_jump_diagnostics"] = {
        "placeholder_row_0_pct": round(ph_r0, 2),
        "placeholder_row_6_pct": round(ph_r6, 2),
        "placeholder_row_13_pct": round(ph_r13, 2),
        "placeholder_row13_over_row0_ratio": round(ph_r13 / ph_r0, 2) if ph_r0 > 0 else None,
        "placeholder_row13_minus_row0_pp": round(ph_r13 - ph_r0, 2),
        "placeholder_kruskal_3slot_h": round(float(kw_ph_stat), 4),
        "placeholder_kruskal_3slot_p": round(float(kw_ph_p), 6),
        "placeholder_mannwhitney_row13_vs_row0_p": round(float(mw_13_0.pvalue), 6),
    }

    dn_bm25_gaps: list[float] = []
    df_bm25_gaps: list[float] = []
    for b in held_blocks:
        pcodes = study3_scorer.recover_block_panel_codes(b["group"])
        t_bm25 = float(b["targets"][0]["score"])
        row_by_panel = {
            r["panel"]: float(r["score"])
            for r in b["shown_rows_16"]
            if r["split"] == "test" and r["method"] == "BM25"
        }
        dn_bm25_gaps.append(abs(row_by_panel[pcodes["decoy_near"]] - t_bm25))
        df_bm25_gaps.append(abs(row_by_panel[pcodes["decoy_far"]] - t_bm25))
    median_bm25_gaps = {
        "decoy_near": round(float(np.median(dn_bm25_gaps)), 3),
        "decoy_far": round(float(np.median(df_bm25_gaps)), 3),
    }

    def _decoy_analysis_for_arm(arm_name: str) -> dict:
        dn_mat = mats["decoy_near_hit"][arm_name]
        df_mat = mats["decoy_far_hit"][arm_name]
        b_means_nf = {
            b["group"]: {
                "decoy_near": float(np.mean(dn_mat[b_idx[b["group"]], :])),
                "decoy_far": float(np.mean(df_mat[b_idx[b["group"]], :])),
            }
            for b in held_blocks
        }
        nf_contrast = summarize_paired_contrast(
            b_means_nf,
            b_dom,
            arm_a="decoy_near",
            arm_b="decoy_far",
            label=f"{arm_name}: Descriptive Query-Similarity Distractor Sub-Share (decoy_near - decoy_far)",
            bm_matrix_diff=dn_mat - df_mat,
        )

        na_mat = mats["near_adj_per_row"][arm_name]
        fa_mat = mats["far_nonadj_per_row"][arm_name]
        b_means_adj = {
            b["group"]: {
                "phys_near_per_row": float(np.mean(na_mat[b_idx[b["group"]], :])),
                "phys_far_per_row": float(np.mean(fa_mat[b_idx[b["group"]], :])),
            }
            for b in held_blocks
        }
        adj_contrast = summarize_paired_contrast(
            b_means_adj,
            b_dom,
            arm_a="phys_near_per_row",
            arm_b="phys_far_per_row",
            label=f"{arm_name}: Physical Row-Adjacent (<=2 rows) - Non-Adjacent (>2 rows) per row",
            bm_matrix_diff=na_mat - fa_mat,
        )
        return {
            "estimand_type": "descriptive_query_similarity_distractor_subshare",
            "score_proximity_manipulated": False,
            "tost_equivalence_applicable": False,
            "heldout_median_abs_bm25_gap": dict(median_bm25_gaps),
            "total_fresh_nonseed_table_swap_pct": arm_summaries[arm_name]["fresh_nonseed_table_swap_pct"],
            "distractor_role_rates_pct": arm_summaries[arm_name]["distractor_breakdown_pct"],
            "query_similarity_distractor_subshare": nf_contrast,
            "query_similarity_near_minus_far": nf_contrast,
            "physical_row_adjacency_per_row": adj_contrast,
        }

    decoy_by_arm = {a: _decoy_analysis_for_arm(a) for a in EXT_ARMS}

    fam_summary_3arm = {
        fam: {
            "placeholder_error_pct": round(mean(by_family[fam]["placeholder"]) * 100.0, 2),
            "out_of_table_stale_error_pct": round(mean(by_family[fam]["out_of_table_stale"]) * 100.0, 2),
            "in_table_stale_error_pct": round(mean(by_family[fam]["in_table_stale"]) * 100.0, 2),
            "oot_minus_placeholder_pp": round((mean(by_family[fam]["out_of_table_stale"]) - mean(by_family[fam]["placeholder"])) * 100.0, 2),
            "in_table_minus_oot_pp": round((mean(by_family[fam]["in_table_stale"]) - mean(by_family[fam]["out_of_table_stale"])) * 100.0, 2),
            "in_table_minus_placeholder_pp": round((mean(by_family[fam]["in_table_stale"]) - mean(by_family[fam]["placeholder"])) * 100.0, 2),
        }
        for fam in MODEL_FAMILIES
    }

    payload = {
        "study_id": "study3_v5_ext_3arm_deconfounded_anchoring_vs_confirmation",
        "split": "sealed_heldout",
        "two_wave_execution_disclosure": {
            "wave_1_freeze_manifest": "freeze_v5.json",
            "wave_1_arms": ["placeholder", "stale"],
            "wave_1_revisions": 240,
            "wave_1_pilot_negative_control_kind": "measurement_static_scorer_fixture",
            "wave_2_freeze_manifest": "freeze_v5_ext.json",
            "wave_2_added_arm": "out_of_table_stale",
            "wave_2_revisions": 120,
            "wave_2_pilot_controls_kind": "live_llama_server_model_generations",
            "decoding_invariance_note": "All 360 revisions executed under stateless greedy decoding (temperature=0.0, top_k=1, seed=42, cache_prompt=False) on identical 16-row tables and unified instructions.",
        },
        "n_blocks": len(held_blocks),
        "n_domains": 6,
        "n_models": len(MODEL_FAMILIES),
        "arms": list(EXT_ARMS),
        "scheduled_revisions": 360,
        "observed_revisions": len(per_passage_rows),
        "missing_revisions": 0,
        "scheduled_claims": 720,
        "gold_audit_provenance": "author_supervised_dual_llm_adjudicated_gold",
        "arm_summaries": arm_summaries,
        "contrasts_target_numeric_error": contrasts_error,
        "contrasts_exact_seed_retention": contrasts_seed,
        "contrasts_in_table_bg1_hit": contrasts_bg1_hit,
        "contrasts_in_table_reference_match": contrasts_ref_match,
        "contrasts_fresh_nonseed_table_swap": contrasts_fresh_swap,
        "oot_seed_range_subgroup_sensitivity": oot_range_sensitivity,
        "by_model_family": fam_summary_3arm,
        "row_slot_position_curve": slot_curve,
        "decoy_proximity_analysis_by_arm": decoy_by_arm,
        "query_similarity_distractor_subshare_by_arm": decoy_by_arm,
        "placeholder_near_vs_far_uncompressed": decoy_by_arm["placeholder"],
        "placeholder_query_similarity_distractor_subshare": decoy_by_arm["placeholder"],
        "per_passage_scores": per_passage_rows,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("base", "ext", "both"), default="both")
    parser.add_argument("--cases", type=Path, default=S3_ROOT / "cases_v5.json")
    parser.add_argument("--raw", type=Path, default=S3_ROOT / "heldout_raw_generations_v5.json")
    parser.add_argument("--out", type=Path, default=S3_ROOT / "study3_analysis_v5.json")
    parser.add_argument("--cases-ext", type=Path, default=S3_ROOT / "cases_v5_ext.json")
    parser.add_argument("--raw-oot", type=Path, default=S3_ROOT / "heldout_oot_generations_v5.json")
    parser.add_argument("--out-ext", type=Path, default=S3_ROOT / "study3_analysis_v5_ext.json")
    args = parser.parse_args()

    if args.mode in ("base", "both") and args.cases.is_file() and args.raw.is_file():
        if not args.out.is_file():
            analyze_heldout_v5(args.cases, args.raw, args.out)
    if args.mode in ("ext", "both") and args.cases_ext.is_file() and args.raw_oot.is_file():
        res_ext = analyze_heldout_v5_ext(args.cases_ext, args.raw, args.raw_oot, args.out_ext)
        print(json.dumps({
            "arm_summaries": res_ext["arm_summaries"],
            "contrasts_target_numeric_error": res_ext["contrasts_target_numeric_error"],
            "positional_jump": res_ext["row_slot_position_curve"]["positional_jump_diagnostics"],
            "placeholder_query_similarity_distractor_subshare": res_ext["placeholder_query_similarity_distractor_subshare"]["query_similarity_distractor_subshare"],
        }, indent=2))


if __name__ == "__main__":
    main()
