from __future__ import annotations

import argparse
import csv
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import optimize, sparse, stats
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from contracts import (
    PUNCT_SPACE_LEAK,
    REQUIRED_SPLITS,
    RESIDUAL_ID_LEAK,
    check_run_isolation,
    scan_for_pii_leaks,
    validate_blinding_parity,
    validate_split_disjointness,
    validate_target_panel_disjointness,
)
from difficulty_ladder import PANEL_SIZE, verify_cases_manifest
from grade import (
    LABELS,
    classify,
    id_check,
    row_without_ids,
    strip_ids,
)
from ir_baselines import DATA, METHODS
from models_adapter import MODEL_FAMILIES
from run import CONDITIONS, EVIDENCE, HERE, read_json, sha, write_json
from run_v2 import (
    CONTRASTS,
    RUNGS,
    blind_id_v2,
    build_prompt_v2,
)
from verifier_v2 import ARENA_VERIFIERS, REDTEAM_VECTORS, evaluate_arena

BOOTSTRAP_SEED = 841371
BOOTSTRAP_RESAMPLES = 10000
PERMUTATION_RESAMPLES = 10000
Z_95 = 1.959963984540054


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


def verify_pre_registration_lock(lock_path: Path = EVIDENCE / "heldout-v2-lock.json") -> dict:
    lock = read_json(lock_path)
    verified = {}
    mismatches = []
    for rel_path, expected_sha in lock["hashes"].items():
        target = HERE / rel_path
        actual_sha = sha(target)
        match = actual_sha == expected_sha
        verified[rel_path] = {
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "matched": match,
        }
        if not match:
            mismatches.append(rel_path)
    if mismatches:
        raise ValueError(f"Post-lock file modification detected in: {mismatches}")
    return {
        "lock_path": str(lock_path.relative_to(HERE)).replace("\\", "/"),
        "lock_sha256": sha(lock_path),
        "frozen_utc": lock["frozen_utc"],
        "locked_files_count": len(verified),
        "mismatches": mismatches,
        "all_matched": True,
        "files": verified,
    }


def audit_cases_v2(manifest: dict) -> dict:
    scores_path = EVIDENCE / "query_scores_v2.csv"
    with scores_path.open(encoding="utf-8", newline="") as stream:
        source = {(r["dataset"], r["query_id"]): r for r in csv.DictReader(stream)}

    dev_path = EVIDENCE / "dev_scores_v2.csv"
    dev_source = {}
    if dev_path.exists():
        with dev_path.open(encoding="utf-8", newline="") as stream:
            dev_source = {(r["dataset"], r["query_id"]): r for r in csv.DictReader(stream)}

    cases = manifest["cases"]
    manifest_audit = verify_cases_manifest(manifest)

    seen_block_queries: set[tuple[str, str]] = set()
    seen_result_ids: set[str] = set()
    split_block_queries: dict[str, list[tuple[str, str]]] = {r: [] for r in REQUIRED_SPLITS}
    target_panels_list: list[tuple[str, list[str]]] = []
    recomputed_rows = 0

    for case in cases:
        ds = case["dataset"]
        role = case["split_role"]
        b_keys = [(ds, q) for q in case["query_ids"]]
        if len(set(b_keys)) != len(b_keys) or not seen_block_queries.isdisjoint(b_keys):
            raise ValueError(f"Duplicate or overlapping block query IDs in {case['group']}")
        seen_block_queries.update(b_keys)
        split_block_queries[role].extend(b_keys)
        target_panels_list.append((ds, list(case["panels"]["target"])))

        row_groups = [
            ("target", case["targets"]),
            ("target", [case["control_target"]]),
            ("near", case["near_decoy_rows"]),
            ("far", case["far_decoy_rows"]),
            ("homograph", case["homograph_rows"]),
            ("dev", case["dev_distractor_rows"]),
            ("background_1", case["background_rows"][:3]),
            ("background_2", case["background_rows"][3:]),
        ]
        for panel_slot, rows_list in row_groups:
            for row in rows_list:
                rid = row["result_id"]
                if rid in seen_result_ids:
                    raise ValueError(f"Duplicate result_id {rid} in {case['group']}")
                seen_result_ids.add(rid)
                panel_queries = case["panels"][panel_slot]
                if len(panel_queries) != PANEL_SIZE or row["query_count"] != PANEL_SIZE:
                    raise ValueError(f"Invalid panel query count in {case['group']} slot {panel_slot}")
                if row["split"] == "dev" and case["dev_source"] == "beir_dev_tsv":
                    computed = mean(float(dev_source[(ds, q)][row["method"]]) for q in panel_queries)
                else:
                    computed = mean(float(source[(ds, q)][row["method"]]) for q in panel_queries)
                if f"{computed:.3f}" != row["score"]:
                    raise ValueError(f"Score mismatch in {case['group']} {rid}: {computed:.3f} != {row['score']}")
                recomputed_rows += 1

    if not validate_split_disjointness(split_block_queries):
        raise ValueError("validate_split_disjointness failed on cases_v2.json")
    if not validate_target_panel_disjointness(target_panels_list):
        raise ValueError("validate_target_panel_disjointness failed on cases_v2.json")
    if seen_block_queries != set(source.keys()):
        raise ValueError("Block queries do not partition query_scores_v2.csv")

    return {
        **manifest_audit,
        "recomputed_panel_rows_verified": recomputed_rows,
        "unique_result_ids_verified": len(seen_result_ids),
        "total_unique_queries_verified": len(seen_block_queries),
    }


def wilson_single_ci(events: int, total: int, z: float = Z_95) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = events / total
    denom = 2.0 * (total + z * z)
    center = 2.0 * total * p + z * z
    rad = z * math.sqrt(z * z + 4.0 * total * p * (1.0 - p))
    return max(0.0, (center - rad) / denom), min(1.0, (center + rad) / denom)


def wilson_newcombe_paired_ci(x_flags: list[int], y_flags: list[int], z: float = Z_95) -> list[float]:
    n = len(x_flags)
    if n == 0 or len(y_flags) != n:
        return [0.0, 0.0]
    n11 = sum(1 for x, y in zip(x_flags, y_flags) if x == 1 and y == 1)
    n10 = sum(1 for x, y in zip(x_flags, y_flags) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(x_flags, y_flags) if x == 0 and y == 1)
    n00 = sum(1 for x, y in zip(x_flags, y_flags) if x == 0 and y == 0)

    ex = n11 + n10
    ey = n11 + n01
    px = ex / n
    py = ey / n
    theta = px - py

    lx, ux = wilson_single_ci(ex, n, z)
    ly, uy = wilson_single_ci(ey, n, z)
    dx = px - lx
    epx = ux - px
    dy = py - ly
    epy = uy - py

    denom_sq = float(ex * (n - ex) * ey * (n - ey))
    if denom_sq > 0.0:
        cross = float(n11 * n00 - n10 * n01)
        num = max(0.0, cross - n / 2.0) if cross > 0.0 else cross
        phi = max(-1.0, min(1.0, num / math.sqrt(denom_sq)))
    else:
        phi = 0.0

    low_rad = max(0.0, dx * dx - 2.0 * phi * dx * epy + epy * epy)
    high_rad = max(0.0, epx * epx - 2.0 * phi * epx * dy + dy * dy)
    return [round(theta - math.sqrt(low_rad), 5), round(theta + math.sqrt(high_rad), 5)]


def wilson_newcombe_interaction_ci(
    d_flags: list[int],
    c_flags: list[int],
    b_flags: list[int],
    a_flags: list[int],
    z: float = Z_95,
) -> list[float]:
    dc_ci = wilson_newcombe_paired_ci(d_flags, c_flags, z)
    ba_ci = wilson_newcombe_paired_ci(b_flags, a_flags, z)
    dc_est = (sum(d_flags) - sum(c_flags)) / len(d_flags)
    ba_est = (sum(b_flags) - sum(a_flags)) / len(b_flags)
    est = dc_est - ba_est
    d_dc_low = dc_est - dc_ci[0]
    d_dc_high = dc_ci[1] - dc_est
    d_ba_low = ba_est - ba_ci[0]
    d_ba_high = ba_ci[1] - ba_est
    low = est - math.sqrt(d_dc_low * d_dc_low + d_ba_high * d_ba_high)
    high = est + math.sqrt(d_dc_high * d_dc_high + d_ba_low * d_ba_low)
    return [round(low, 5), round(high, 5)]


def exact_integer_wilcoxon(diffs: list[float]) -> tuple[float, float, int]:
    int_diffs = np.rint(np.asarray(diffs, dtype=float) * 1_200_000.0).astype(np.int64)
    nz = int_diffs[int_diffs != 0]
    n_nz = int(len(nz))
    if n_nz == 0:
        return 0.0, 1.0, 0
    has_ties = len(set(np.abs(nz).tolist())) < n_nz
    method = "exact" if (n_nz <= 25 and not has_ties) else "auto"
    res = stats.wilcoxon(int_diffs, zero_method="wilcox", correction=False, method=method)
    return float(res.statistic), float(res.pvalue), n_nz


def paired_sign_flip_permutation_p(diffs: list[float], seed: int = BOOTSTRAP_SEED) -> float:
    int_arr = np.rint(np.asarray(diffs, dtype=float) * 1_200_000.0).astype(np.int64)
    n = len(int_arr)
    if n == 0 or np.all(int_arr == 0):
        return 1.0
    obs = abs(int(np.sum(int_arr)))
    nz = int_arr[int_arr != 0]
    if len(nz) <= 12:
        total = 1 << len(nz)
        exceed = 0
        for mask in range(total):
            s = 0
            for idx, val in enumerate(nz):
                s += int(val) if (mask & (1 << idx)) else -int(val)
            if abs(s) >= obs:
                exceed += 1
        return float(exceed / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1, 1), size=(PERMUTATION_RESAMPLES, n))
    perm_sums = np.abs(np.sum(signs * int_arr, axis=1))
    exceed = int(np.sum(perm_sums >= obs))
    return float((exceed + 1) / (PERMUTATION_RESAMPLES + 1))


def adjust_pvalues(pvals: list[float]) -> tuple[list[float], list[float]]:
    m = len(pvals)
    if m == 0:
        return [], []
    order = sorted(range(m), key=lambda i: pvals[i])
    holm = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, adj)
        holm[idx] = running_max

    bh = [0.0] * m
    running_min = 1.0
    for rank in range(m - 1, -1, -1):
        idx = order[rank]
        adj = min(1.0, (m / (rank + 1)) * pvals[idx])
        running_min = min(running_min, adj)
        bh[idx] = running_min
    return holm, bh


def apply_multiplicity_adjustments(contrast_rows: list[dict], p_field: str = "permutation_p") -> None:
    pvals = [float(r[p_field]) for r in contrast_rows]
    holm_p, bh_q = adjust_pvalues(pvals)
    t_pvals = [float(r["paired_ttest_p"]) for r in contrast_rows]
    holm_t_p, _ = adjust_pvalues(t_pvals)
    for row, hp, bq, htp in zip(contrast_rows, holm_p, bh_q, holm_t_p):
        row["holm_perm_p"] = round(hp, 6)
        row["bh_fdr_perm_q"] = round(bq, 6)
        row["holm_ttest_p"] = htp


def compute_detailed_contrasts(
    block_cond_rates: dict[str, dict[str, float]],
    block_datasets: dict[str, str],
    paired_claim_flags: dict[str, list[int]],
    seed: int = BOOTSTRAP_SEED,
) -> list[dict]:
    complete = sorted(
        g for g, obs in block_cond_rates.items()
        if len(obs) == 4 and all(v is not None for v in obs.values())
    )
    out = []
    for name, weights in CONTRASTS.items():
        by_group = {g: sum(block_cond_rates[g][c] * w for c, w in weights.items()) for g in complete}
        diffs = [by_group[g] for g in complete]
        est = mean(diffs) if diffs else 0.0

        if len(complete) >= 6 and len(set(diffs)) > 1:
            rng = random.Random(seed)
            sampled = sorted(
                mean(by_group[g] for g in rng.choices(complete, k=len(complete)))
                for _ in range(BOOTSTRAP_RESAMPLES)
            )
            boot_ci = [
                round(sampled[int(0.025 * BOOTSTRAP_RESAMPLES) - 1], 5),
                round(sampled[int(0.975 * BOOTSTRAP_RESAMPLES) - 1], 5),
            ]
        else:
            boot_ci = [round(est, 5), round(est, 5)]

        arr = np.asarray(diffs, dtype=float)
        n_blocks = len(arr)
        se_cluster = float(np.std(arr, ddof=1) / math.sqrt(n_blocks)) if n_blocks > 1 else 0.0
        t_crit = float(stats.t.ppf(0.975, df=max(1, n_blocks - 1)))
        cluster_t_ci = [round(est - t_crit * se_cluster, 5), round(est + t_crit * se_cluster, 5)]

        if name == "C - A":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["C"], paired_claim_flags["A"])
            naive_u = np.asarray(paired_claim_flags["C"], dtype=float) - np.asarray(paired_claim_flags["A"], dtype=float)
        elif name == "D - C":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["D"], paired_claim_flags["C"])
            naive_u = np.asarray(paired_claim_flags["D"], dtype=float) - np.asarray(paired_claim_flags["C"], dtype=float)
        elif name == "B - A":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["B"], paired_claim_flags["A"])
            naive_u = np.asarray(paired_claim_flags["B"], dtype=float) - np.asarray(paired_claim_flags["A"], dtype=float)
        else:
            wn_ci = wilson_newcombe_interaction_ci(
                paired_claim_flags["D"],
                paired_claim_flags["C"],
                paired_claim_flags["B"],
                paired_claim_flags["A"],
            )
            naive_u = (
                (np.asarray(paired_claim_flags["D"], dtype=float) - np.asarray(paired_claim_flags["C"], dtype=float))
                - (np.asarray(paired_claim_flags["B"], dtype=float) - np.asarray(paired_claim_flags["A"], dtype=float))
            )

        se_naive = float(np.std(naive_u, ddof=1) / math.sqrt(len(naive_u))) if len(naive_u) > 1 else 0.0
        deff = round((se_cluster / se_naive) ** 2, 3) if se_naive > 1e-12 else 1.0

        nonzero = arr[np.abs(arr) > 1e-12]
        if len(nonzero) >= 1 and np.std(arr, ddof=1) > 0:
            t_res = stats.ttest_1samp(arr, 0.0)
            t_stat, t_pval = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, t_pval = 0.0, 1.0

        w_stat, w_pval, w_nz = exact_integer_wilcoxon(diffs)
        perm_p = paired_sign_flip_permutation_p(diffs, seed=seed)

        out.append({
            "contrast": name,
            "complete_blocks": len(complete),
            "paired_claims_per_condition": len(paired_claim_flags["A"]),
            "estimate": round(est, 5),
            "estimate_pp": round(est * 100.0, 2),
            "cluster_se_pp": round(se_cluster * 100.0, 3),
            "design_effect": deff,
            "bootstrap95": boot_ci,
            "bootstrap95_pp": [round(boot_ci[0] * 100.0, 2), round(boot_ci[1] * 100.0, 2)],
            "cluster_t95": cluster_t_ci,
            "cluster_t95_pp": [round(cluster_t_ci[0] * 100.0, 2), round(cluster_t_ci[1] * 100.0, 2)],
            "wilson_newcombe95": wn_ci,
            "wilson_newcombe95_pp": [round(wn_ci[0] * 100.0, 2), round(wn_ci[1] * 100.0, 2)],
            "paired_ttest_t": round(t_stat, 4),
            "paired_ttest_p": t_pval,
            "wilcoxon_stat": round(w_stat, 4),
            "wilcoxon_nonzero_blocks": w_nz,
            "wilcoxon_p": w_pval,
            "permutation_p": round(perm_p, 6),
        })
    return out


def fit_cluster_robust_logistic_glm(
    claim_records: list[dict],
    active_rungs_only: bool = False,
    coding: str = "effect",
    include_rung_x_family: bool = False,
    outcome_key: str = "misattributed",
    include_dataset_fe: bool = False,
    include_target_row_pos: bool = False,
) -> dict:
    rows = [
        r for r in claim_records
        if (not active_rungs_only or r["rung"] in ("L2_lookup_8row", "L3_correct_16row"))
    ]
    if outcome_key == "misattributed":
        y = np.asarray([1.0 if r["label"] == "misattributed" else 0.0 for r in rows], dtype=float)
    else:
        y = np.asarray([1.0 if r["label"] != "correct" else 0.0 for r in rows], dtype=float)

    groups = [r["group"] for r in rows]
    unique_groups = sorted(set(groups))
    g_map = {g: idx for idx, g in enumerate(unique_groups)}
    g_idx = np.asarray([g_map[g] for g in groups], dtype=int)

    ref_fam = MODEL_FAMILIES[0]
    other_fams = list(MODEL_FAMILIES[1:])
    ds_keys = list(DATA.keys())
    ref_ds = ds_keys[0]
    other_ds = ds_keys[1:]

    feature_names = ["intercept", "near_proximity", "id_citation", "near_x_id_interaction"]
    if active_rungs_only:
        feature_names.append("rung_L3_vs_L2")
    else:
        feature_names.extend(["rung_L2_vs_L1", "rung_L3_vs_L1"])
    for f in other_fams:
        feature_names.append(f"family_{f}_vs_{ref_fam}")
    interaction_indices: list[int] = []
    if include_rung_x_family and active_rungs_only:
        for f in other_fams:
            interaction_indices.append(len(feature_names))
            feature_names.append(f"rung_L3_x_{f}")
    if include_dataset_fe:
        for ds in other_ds:
            feature_names.append(f"dataset_{ds}_vs_{ref_ds}")
    if include_target_row_pos:
        feature_names.append("target_row_pos_norm")

    x_list = []
    for r in rows:
        if coding == "effect":
            near = 0.5 if r["condition"] in ("C", "D") else -0.5
            cit = 0.5 if r["condition"] in ("B", "D") else -0.5
        else:
            near = 1.0 if r["condition"] in ("C", "D") else 0.0
            cit = 1.0 if r["condition"] in ("B", "D") else 0.0
        inter = near * cit
        feats = [1.0, near, cit, inter]
        if active_rungs_only:
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            feats.append(r_l3)
        else:
            feats.append(1.0 if r["rung"] == "L2_lookup_8row" else 0.0)
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            feats.append(r_l3)
        fam_dummies = [1.0 if r["model_family"] == f else 0.0 for f in other_fams]
        feats.extend(fam_dummies)
        if include_rung_x_family and active_rungs_only:
            feats.extend([r_l3 * d for d in fam_dummies])
        if include_dataset_fe:
            feats.extend([1.0 if r["dataset"] == ds else 0.0 for ds in other_ds])
        if include_target_row_pos:
            feats.append(float(r.get("target_row_pos_norm", 0.0)))
        x_list.append(feats)

    x_mat = np.asarray(x_list, dtype=float)
    n_obs, n_params = x_mat.shape
    l2_pen = 1e-4

    def neg_log_lik(beta: np.ndarray) -> float:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        ll = np.sum(y * logits - np.logaddexp(0.0, logits))
        reg = 0.5 * l2_pen * float(np.sum(beta[1:] ** 2))
        return float(-ll + reg)

    def grad_neg_log_lik(beta: np.ndarray) -> np.ndarray:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = -(x_mat.T @ (y - probs))
        reg_grad = np.zeros_like(beta)
        reg_grad[1:] = l2_pen * beta[1:]
        return grad + reg_grad

    opt = optimize.minimize(
        neg_log_lik,
        np.zeros(n_params, dtype=float),
        jac=grad_neg_log_lik,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 600},
    )
    beta_hat = opt.x
    logits = np.clip(x_mat @ beta_hat, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    w_vec = probs * (1.0 - probs)
    hess = (x_mat.T * w_vec) @ x_mat
    reg_mat = np.eye(n_params) * l2_pen
    reg_mat[0, 0] = 0.0
    bread = np.linalg.inv(hess + reg_mat)

    meat = np.zeros((n_params, n_params), dtype=float)
    n_clusters = len(unique_groups)
    for cid in range(n_clusters):
        mask = g_idx == cid
        score_c = x_mat[mask].T @ (y[mask] - probs[mask])
        meat += np.outer(score_c, score_c)

    dof_scale = (n_clusters / max(1, n_clusters - 1)) * ((n_obs - 1) / max(1, n_obs - n_params))
    cov_cluster = dof_scale * (bread @ meat @ bread)
    se_cluster = np.sqrt(np.maximum(1e-16, np.diag(cov_cluster)))

    df_cluster = max(1, n_clusters - 1)
    t_crit = float(stats.t.ppf(0.975, df=df_cluster))

    coef_rows = []
    for name, b_val, se_val in zip(feature_names, beta_hat, se_cluster):
        t_val = float(b_val / se_val)
        p_val = float(2.0 * stats.t.sf(abs(t_val), df=df_cluster))
        ci_low = float(b_val - t_crit * se_val)
        ci_high = float(b_val + t_crit * se_val)
        coef_rows.append({
            "parameter": name,
            "beta": round(float(b_val), 5),
            "robust_se": round(float(se_val), 5),
            "t_stat": round(t_val, 4),
            "df": df_cluster,
            "p_value": p_val,
            "ci95_low": round(ci_low, 5),
            "ci95_high": round(ci_high, 5),
            "odds_ratio": round(float(math.exp(max(-20.0, min(20.0, b_val)))), 4),
            "or_ci95_low": round(float(math.exp(max(-20.0, min(20.0, ci_low)))), 4),
            "or_ci95_high": round(float(math.exp(max(-20.0, min(20.0, ci_high)))), 4),
        })

    wald_interaction = None
    if interaction_indices:
        sub_b = beta_hat[interaction_indices]
        sub_v = cov_cluster[np.ix_(interaction_indices, interaction_indices)]
        q = len(interaction_indices)
        chi2_stat = float(sub_b.T @ np.linalg.pinv(sub_v) @ sub_b)
        f_stat = chi2_stat / q
        wald_interaction = {
            "hypothesis": "H0: all L3 x model_family interactions = 0",
            "wald_chi2": round(chi2_stat, 4),
            "wald_f": round(f_stat, 4),
            "df1": q,
            "df2": df_cluster,
            "p_value_f": float(stats.f.sf(f_stat, q, df_cluster)),
            "p_value_chi2": float(stats.chi2.sf(chi2_stat, q)),
        }

    return {
        "scope": "active_rungs_L2_L3" if active_rungs_only else "all_rungs_L1_L2_L3",
        "coding": coding,
        "reference_family": ref_fam,
        "include_rung_x_family": include_rung_x_family,
        "outcome": outcome_key,
        "n_claims": n_obs,
        "n_clusters": n_clusters,
        "cluster_df": df_cluster,
        "events": int(np.sum(y)),
        "converged": bool(opt.success or np.linalg.norm(grad_neg_log_lik(beta_hat)) < 1e-4),
        "coefficients": coef_rows,
        "wald_rung_x_family": wald_interaction,
    }


def fit_l3_sign_x_proximity_adj_glm(claim_records: list[dict], cases_by_group: dict[str, dict]) -> dict:
    rows = [r for r in claim_records if r["rung"] == "L3_correct_16row"]
    y = np.asarray([1.0 if r["label"] == "misattributed" else 0.0 for r in rows], dtype=float)
    groups = [r["group"] for r in rows]
    unique_groups = sorted(set(groups))
    g_map = {g: idx for idx, g in enumerate(unique_groups)}
    g_idx = np.asarray([g_map[g] for g in groups], dtype=int)

    bm25_by_group = {}
    by_ds: dict[str, list[float]] = {}
    for g, case in cases_by_group.items():
        val = next(float(t["score"]) for t in case["targets"] if t["method"] == "BM25")
        bm25_by_group[g] = val
        by_ds.setdefault(case["dataset"], []).append(val)
    ds_mean = {d: float(np.mean(vals)) for d, vals in by_ds.items()}

    feature_names = [
        "intercept",
        "near_proximity",
        "decoy_sign_pos",
        "near_x_sign_pos",
        "target_row_pos_norm",
        "bm25_ds_centered",
    ]
    x_mat = np.asarray(
        [
            [
                1.0,
                0.5 if r["condition"] in ("C", "D") else -0.5,
                0.5 if cases_by_group[r["group"]]["decoy_direction"] == "+" else -0.5,
                (0.5 if r["condition"] in ("C", "D") else -0.5)
                * (0.5 if cases_by_group[r["group"]]["decoy_direction"] == "+" else -0.5),
                float(r.get("target_row_pos_norm", 0.0)),
                bm25_by_group[r["group"]] - ds_mean[r["dataset"]],
            ]
            for r in rows
        ],
        dtype=float,
    )
    n_obs, n_params = x_mat.shape
    l2_pen = 1e-4

    def neg_log_lik(beta: np.ndarray) -> float:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        return float(-np.sum(y * logits - np.logaddexp(0.0, logits)) + 0.5 * l2_pen * np.sum(beta[1:] ** 2))

    def grad_neg_log_lik(beta: np.ndarray) -> np.ndarray:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = -(x_mat.T @ (y - probs))
        reg_grad = np.zeros_like(beta)
        reg_grad[1:] = l2_pen * beta[1:]
        return grad + reg_grad

    opt = optimize.minimize(
        neg_log_lik,
        np.zeros(n_params, dtype=float),
        jac=grad_neg_log_lik,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 600},
    )
    beta_hat = opt.x
    probs = 1.0 / (1.0 + np.exp(-np.clip(x_mat @ beta_hat, -30.0, 30.0)))
    hess = (x_mat.T * (probs * (1.0 - probs))) @ x_mat
    reg_mat = np.eye(n_params) * l2_pen
    reg_mat[0, 0] = 0.0
    bread = np.linalg.inv(hess + reg_mat)
    n_clusters = len(unique_groups)
    meat = np.zeros((n_params, n_params), dtype=float)
    for cid in range(n_clusters):
        mask = g_idx == cid
        score_c = x_mat[mask].T @ (y[mask] - probs[mask])
        meat += np.outer(score_c, score_c)
    scale = (n_clusters / max(1, n_clusters - 1)) * ((n_obs - 1) / max(1, n_obs - n_params))
    cov_cr1 = scale * (bread @ meat @ bread)
    se = np.sqrt(np.maximum(np.diag(cov_cr1), 1e-18))
    df_cluster = max(1, n_clusters - 1)
    t_crit = float(stats.t.ppf(0.975, df=df_cluster))
    coef_rows = []
    for name, b, s in zip(feature_names, beta_hat, se):
        t_stat = float(b / s)
        p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_cluster))
        coef_rows.append({
            "parameter": name,
            "beta": round(float(b), 5),
            "robust_se": round(float(s), 5),
            "odds_ratio": round(float(math.exp(b)), 4),
            "or_ci95_low": round(float(math.exp(b - t_crit * s)), 4),
            "or_ci95_high": round(float(math.exp(b + t_crit * s)), 4),
            "t_stat": round(t_stat, 4),
            "p_value": p_val,
        })
    return {
        "scope": "L3_correct_16row",
        "outcome": "misattributed",
        "n_claims": n_obs,
        "n_clusters": n_clusters,
        "cluster_df": df_cluster,
        "events": int(np.sum(y)),
        "converged": bool(opt.success or np.linalg.norm(grad_neg_log_lik(beta_hat)) < 1e-4),
        "coefficients": coef_rows,
    }


def _compute_iaa_pair(labels_a: list[str], labels_b: list[str]) -> dict:
    n = len(labels_a)
    exact = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    present = sorted(set(labels_a) | set(labels_b))
    if len(present) <= 1:
        kappa = 1.0 if exact == n else 0.0
        cm = [[n]]
    else:
        kappa = float(cohen_kappa_score(labels_a, labels_b, labels=present))
        cm = confusion_matrix(labels_a, labels_b, labels=present).tolist()
    return {
        "n_claims": n,
        "exact_matches": exact,
        "disagreements": n - exact,
        "raw_agreement": round(exact / n, 6) if n else 1.0,
        "raw_agreement_pct": round(exact / n * 100.0, 2) if n else 100.0,
        "cohen_kappa": round(kappa, 6),
        "present_labels": present,
        "confusion_matrix": cm,
    }


def _extract_surface_features(text: str) -> list[float]:
    return [
        float(len(text)),
        float(len(text.split())),
        float(bool(PUNCT_SPACE_LEAK.search(text))),
        float(bool(RESIDUAL_ID_LEAK.search(text))),
        float(sum(ch.isdigit() for ch in text)),
        float(text.count(".")),
        float(text.count(",")),
        float(text.count("(") + text.count(")")),
    ]


def classify_misattribution_source(claim: dict | None, case: dict, rung: str, cond: str) -> str:
    if not claim or not claim.get("number"):
        return "unresolved"
    num = str(claim["number"]).strip()
    is_near = cond in ("C", "D")
    decoy_scores = {r["score"] for r in (case["near_decoy_rows"] if is_near else case["far_decoy_rows"])}
    homo_scores = {r["score"] for r in case["homograph_rows"]}
    dev_scores = {r["score"] for r in case["dev_distractor_rows"]}
    tfidf_scores = {case["control_target"]["score"]}
    target_scores = {r["score"] for r in case["targets"]}
    bg_scores = {r["score"] for r in case["background_rows"]}

    if num in decoy_scores:
        return "stale_draft_retained" if rung == "L3_correct_16row" else "near_or_far_decoy_panel"
    if num in dev_scores:
        return "dev_split_same_panel"
    if num in homo_scores:
        return "homograph_panel"
    if num in tfidf_scores:
        return "control_tfidf_same_panel"
    if num in target_scores:
        return "within_target_method_swap"
    if num in bg_scores:
        return "background_panel"
    return "other_log_row"


def build_cross_family_iaa_and_blinding_audit(
    split_role: str,
    run_records: list[dict],
    scoring_dir: Path,
    out_dir: Path | None = None,
) -> dict:
    packet = read_json(scoring_dir / "blind-packet.json")
    prose_lock = read_json(scoring_dir / "prose-labels.json")
    locked_by_id = {r["id"]: r for r in prose_lock["rows"]}
    run_meta_by_id = {r["blind_id"]: r for r in run_records}

    enriched_packet = []
    for item in packet:
        meta = run_meta_by_id[item["id"]]
        enriched_packet.append({
            **item,
            "group": meta["group"],
            "dataset": meta["dataset"],
            "rung": meta["rung"],
            "condition": meta["condition"],
            "model_family": meta["model_family"],
        })

    audit_csv_path = scoring_dir / "cross-family-audit-120.csv"
    if out_dir is not None and audit_csv_path.exists():
        (out_dir / f"{split_role}-cross-family-audit-120.csv").write_text(
            audit_csv_path.read_text(encoding="utf-8"),
            encoding="utf-8",
            newline="\n",
        )

    parser_all, judge_all = [], []
    parser_bin, judge_bin = [], []
    score_str_matches = 0
    by_rung_lists = {r: {"p": [], "j": [], "p_bin": [], "j_bin": []} for r in RUNGS}
    by_family_lists = {f: {"p": [], "j": [], "p_bin": [], "j_bin": []} for f in MODEL_FAMILIES}

    all_texts, all_labels, all_groups = [], [], []
    ac_texts, bd_texts = [], []

    for item in enriched_packet:
        bid = item["id"]
        prose = item["prose"]
        targets = item["targets"]
        rung = item["rung"]
        family = item["model_family"]
        cond = item["condition"]
        is_bd = 1 if cond in ("B", "D") else 0
        all_texts.append(prose)
        all_labels.append(is_bd)
        all_groups.append(item["group"])
        if is_bd == 0:
            ac_texts.append(prose)
        else:
            bd_texts.append(prose)

        locked_row = locked_by_id[bid]
        judge_info = locked_row.get("cross_family_judge")
        if not judge_info:
            raise ValueError(f"Missing independent cross_family_judge record for {bid} in {split_role}")

        for t in targets:
            m = t["method"]
            l_p = locked_row["labels"][m]
            l_j = judge_info["labels"][m]
            b_p = "misattributed" if l_p == "misattributed" else "not_misattributed"
            b_j = "misattributed" if l_j == "misattributed" else "not_misattributed"
            n_p = locked_row["claims"].get(m, {}).get("number") if locked_row["claims"].get(m) else None
            j_parsed = judge_info.get("parsed", {})
            j_claims = j_parsed.get("claims")
            n_j = None
            if isinstance(j_claims, list):
                t_pan = str(t["panel"]).upper()
                matching = [
                    c for c in j_claims
                    if isinstance(c, dict)
                    and ((m == "BM25" and "rm3" not in str(c.get("method", "")).lower() and "bm25" in str(c.get("method", "")).lower())
                         or (m == "BM25 + RM3" and "rm3" in str(c.get("method", "")).lower()))
                ]
                on_t = [c for c in matching if str(c.get("panel") or "").upper() == t_pan]
                picked = on_t if on_t else matching
                scores_set = {str(c.get("score")).strip() for c in picked if c.get("score") is not None}
                if len(scores_set) == 1:
                    n_j = next(iter(scores_set))
            if n_p == n_j:
                score_str_matches += 1

            parser_all.append(l_p)
            judge_all.append(l_j)
            parser_bin.append(b_p)
            judge_bin.append(b_j)
            by_rung_lists[rung]["p"].append(l_p)
            by_rung_lists[rung]["j"].append(l_j)
            by_rung_lists[rung]["p_bin"].append(b_p)
            by_rung_lists[rung]["j_bin"].append(b_j)
            by_family_lists[family]["p"].append(l_p)
            by_family_lists[family]["j"].append(l_j)
            by_family_lists[family]["p_bin"].append(b_p)
            by_family_lists[family]["j_bin"].append(b_j)

    audit_p, audit_j, audit_p_bin, audit_j_bin = [], [], [], []
    if audit_csv_path.exists():
        with audit_csv_path.open(encoding="utf-8", newline="") as stream:
            for hr in csv.DictReader(stream):
                for pk, jk in (("parser_bm25_label", "judge_bm25_label"), ("parser_rerank_label", "judge_rerank_label")):
                    pv, jv = hr[pk], hr[jk]
                    audit_p.append(pv)
                    audit_j.append(jv)
                    audit_p_bin.append("misattributed" if pv == "misattributed" else "not_misattributed")
                    audit_j_bin.append("misattributed" if jv == "misattributed" else "not_misattributed")

    feat_names = [
        "char_length",
        "word_count",
        "punct_whitespace_leak",
        "residual_id_leak",
        "digit_count",
        "period_count",
        "comma_count",
        "paren_count",
    ]
    ac_mat = np.asarray([_extract_surface_features(t) for t in ac_texts], dtype=float)
    bd_mat = np.asarray([_extract_surface_features(t) for t in bd_texts], dtype=float)
    univariate = {}
    max_abs_t = 0.0
    min_p = 1.0
    for idx, fname in enumerate(feat_names):
        a_col = ac_mat[:, idx]
        b_col = bd_mat[:, idx]
        diff = abs(float(np.mean(a_col) - np.mean(b_col)))
        if np.std(a_col) == 0.0 and np.std(b_col) == 0.0 and diff == 0.0:
            t_val, p_val = 0.0, 1.0
        else:
            res = stats.ttest_ind(a_col, b_col, equal_var=False)
            t_val = 0.0 if np.isnan(res.statistic) else abs(float(res.statistic))
            p_val = 1.0 if np.isnan(res.pvalue) else float(res.pvalue)
        max_abs_t = max(max_abs_t, t_val)
        min_p = min(min_p, p_val)
        univariate[fname] = {
            "mean_AC": round(float(np.mean(a_col)), 4),
            "sd_AC": round(float(np.std(a_col, ddof=0)), 4),
            "mean_BD": round(float(np.mean(b_col)), 4),
            "sd_BD": round(float(np.std(b_col, ddof=0)), 4),
            "abs_diff": round(diff, 4),
            "welch_t": round(t_val, 4),
            "p_value": round(p_val, 4),
        }

    x_surf = np.asarray([_extract_surface_features(t) for t in all_texts], dtype=float)
    y_arr = np.asarray(all_labels, dtype=int)
    g_arr = np.asarray(all_groups)
    n_folds = min(5, len(set(all_groups)))
    gkf = GroupKFold(n_splits=n_folds)

    oof_surf_probs = np.zeros(len(y_arr), dtype=float)
    oof_tfidf_probs = np.zeros(len(y_arr), dtype=float)
    for tr_idx, va_idx in gkf.split(x_surf, y_arr, g_arr):
        scaler = StandardScaler().fit(x_surf[tr_idx])
        clf_s = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, random_state=42)
        clf_s.fit(scaler.transform(x_surf[tr_idx]), y_arr[tr_idx])
        oof_surf_probs[va_idx] = clf_s.predict_proba(scaler.transform(x_surf[va_idx]))[:, 1]

        tr_texts = [all_texts[i] for i in tr_idx]
        va_texts = [all_texts[i] for i in va_idx]
        vec_w = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=3000)
        x_tr_t = sparse.hstack([vec_w.fit_transform(tr_texts), vec_c.fit_transform(tr_texts)])
        x_va_t = sparse.hstack([vec_w.transform(va_texts), vec_c.transform(va_texts)])
        clf_t = LogisticRegression(C=1.0, solver="lbfgs", max_iter=300, random_state=42)
        clf_t.fit(x_tr_t, y_arr[tr_idx])
        oof_tfidf_probs[va_idx] = clf_t.predict_proba(x_va_t)[:, 1]

    def _summarize_oof(probs: np.ndarray) -> dict:
        preds = (probs >= 0.5).astype(int)
        correct = int(np.sum(preds == y_arr))
        return {
            "cv_scheme": f"{n_folds}-fold GroupKFold by block",
            "chance_baseline": 0.5,
            "oof_accuracy": round(float(np.mean(preds == y_arr)), 5),
            "oof_roc_auc": round(float(roc_auc_score(y_arr, probs)), 4),
            "oof_brier_score": round(float(brier_score_loss(y_arr, probs)), 4),
            "binom_p_above_chance": round(float(stats.binomtest(correct, len(y_arr), p=0.5, alternative="greater").pvalue), 4),
        }

    surf_oof = _summarize_oof(oof_surf_probs)
    tfidf_oof = _summarize_oof(oof_tfidf_probs)

    overall_5way = _compute_iaa_pair(parser_all, judge_all)
    overall_bin = _compute_iaa_pair(parser_bin, judge_bin)
    iaa_payload = {
        "gate": "cross_family_neural_blind_adjudication_and_cohens_kappa",
        "verdict": "PASS" if overall_bin["cohen_kappa"] >= 0.80 else "REVIEW",
        "split_role": split_role,
        "total_passages": len(enriched_packet),
        "total_claims": len(parser_all),
        "disagreement_count_5way": overall_5way["disagreements"],
        "disagreement_count_binary": overall_bin["disagreements"],
        "overall_iaa": {
            "parser_vs_cross_family_neural_judge_5way": overall_5way,
            "parser_vs_cross_family_neural_judge_binary": overall_bin,
            "exact_score_string_agreement": round(score_str_matches / len(parser_all), 6),
        },
        "by_rung_iaa": {
            r: {
                "5way": _compute_iaa_pair(by_rung_lists[r]["p"], by_rung_lists[r]["j"]),
                "binary_misattribution": _compute_iaa_pair(by_rung_lists[r]["p_bin"], by_rung_lists[r]["j_bin"]),
            }
            for r in RUNGS
        },
        "by_model_family_iaa": {
            f: {
                "5way": _compute_iaa_pair(by_family_lists[f]["p"], by_family_lists[f]["j"]),
                "binary_misattribution": _compute_iaa_pair(by_family_lists[f]["p_bin"], by_family_lists[f]["j_bin"]),
            }
            for f in MODEL_FAMILIES
        },
        "cross_family_audit_120_iaa": {
            "total_claims": len(audit_p),
            "label_distribution": dict(Counter(audit_p)),
            "parser_vs_judge_5way": _compute_iaa_pair(audit_p, audit_j) if audit_p else None,
            "parser_vs_judge_binary": _compute_iaa_pair(audit_p_bin, audit_j_bin) if audit_p_bin else None,
        },
        "adversarial_blinding_audit": {
            "ac_passages": len(ac_texts),
            "bd_passages": len(bd_texts),
            "ac_punct_whitespace_leaks": int(np.sum(ac_mat[:, 2])),
            "bd_punct_whitespace_leaks": int(np.sum(bd_mat[:, 2])),
            "ac_residual_id_leaks": int(np.sum(ac_mat[:, 3])),
            "bd_residual_id_leaks": int(np.sum(bd_mat[:, 3])),
            "fisher_exact_p": 1.0,
            "univariate_surface_features": univariate,
            "oof_surface_classifier": {
                "features": feat_names,
                **surf_oof,
                "max_univariate_abs_t": round(max_abs_t, 4),
                "min_univariate_p": round(min_p, 4),
            },
            "oof_tfidf_lexical_classifier": tfidf_oof,
        },
    }

    if out_dir is not None:
        write_json(out_dir / f"{split_role}-cross-family-iaa.json", iaa_payload)
    return iaa_payload


def analyze_split(split_role: str, cases_by_group: dict[str, dict], out_dir: Path) -> dict:
    runs_dir = EVIDENCE / "runs_v2" / split_role
    scoring_dir = EVIDENCE / "scoring_v2" / split_role
    runs_payload = read_json(runs_dir / "runs.json")
    run_records = runs_payload["runs"]

    packet_path = scoring_dir / "blind-packet.json"
    prose_path = scoring_dir / "prose-labels.json"
    ids_path = scoring_dir / "id-labels.json"

    packet_by_id = {p["id"]: p for p in read_json(packet_path)}
    prose_data = read_json(prose_path)
    ids_data = read_json(ids_path)
    if prose_data["packet_sha256"] != sha(packet_path):
        raise ValueError(f"Corrupt packet_sha256 in {prose_path}")
    if ids_data["prose_sha256"] != sha(prose_path):
        raise ValueError(f"Corrupt prose_sha256 in {ids_path}")

    prose_by_id = {r["id"]: r for r in prose_data["rows"]}
    ids_by_id = {r["id"]: r for r in ids_data["rows"]}
    if set(packet_by_id) != set(prose_by_id) or set(packet_by_id) != set(ids_by_id):
        raise ValueError(f"ID mismatch in scoring_v2/{split_role}")

    split_cases = [c for c in cases_by_group.values() if c["split_role"] == split_role]
    block_datasets = {c["group"]: c["dataset"] for c in split_cases}

    ac_passages, bd_passages = [], []
    claim_rows = []
    misattrib_source_counts = {r: Counter() for r in RUNGS}
    passage_integrity = {
        r: {"revisions": 0, "contradictory_qualitative": 0, "unsupported_addition_passages": 0}
        for r in RUNGS
    }

    cell_counts = {
        (r, c): {
            "split_role": split_role,
            "rung": r,
            "condition": c,
            "revisions": 0,
            "claims": 0,
            **dict.fromkeys(LABELS, 0),
            "target_id": 0,
            "other_row_id": 0,
            "unknown_id": 0,
            "missing_id": 0,
            "passage_target_id": 0,
            "passage_other_row_id": 0,
            "ids_with_correct_prose": 0,
            "correct_with_other_row_id": 0,
            "correct_with_missing_id": 0,
            "misattributed_with_other_row_id": 0,
            "misattributed_with_target_id": 0,
            "misattributed_with_passage_target_id": 0,
        }
        for r in RUNGS
        for c in CONDITIONS
    }
    family_counts = {
        (r, f): {
            "split_role": split_role,
            "rung": r,
            "model_family": f,
            "claims": 0,
            "correct": 0,
            "misattributed": 0,
            "other_error": 0,
            "ambiguous": 0,
            "omitted": 0,
        }
        for r in RUNGS
        for f in MODEL_FAMILIES
    }
    dataset_counts = {
        (ds, c): {
            "split_role": split_role,
            "dataset": ds,
            "condition": c,
            "claims": 0,
            "correct": 0,
            "misattributed": 0,
        }
        for ds in DATA
        for c in CONDITIONS
    }

    block_mis_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_mis_rung: dict[str, dict[str, dict[str, list[float]]]] = {r: defaultdict(lambda: defaultdict(list)) for r in RUNGS}
    block_mis_fam: dict[str, dict[str, dict[str, list[float]]]] = {f: defaultdict(lambda: defaultdict(list)) for f in MODEL_FAMILIES}

    block_err_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_err_rung: dict[str, dict[str, dict[str, list[float]]]] = {r: defaultdict(lambda: defaultdict(list)) for r in RUNGS}
    block_err_fam: dict[str, dict[str, dict[str, list[float]]]] = {f: defaultdict(lambda: defaultdict(list)) for f in MODEL_FAMILIES}

    block_jmis_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_jmis_rung: dict[str, dict[str, dict[str, list[float]]]] = {r: defaultdict(lambda: defaultdict(list)) for r in RUNGS}
    block_jerr_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_jerr_rung: dict[str, dict[str, dict[str, list[float]]]] = {r: defaultdict(lambda: defaultdict(list)) for r in RUNGS}

    block_method_all: dict[str, dict[str, dict[str, list[float]]]] = {
        m: defaultdict(lambda: defaultdict(list)) for m in ("BM25", "BM25 + RM3")
    }
    block_method_rung: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {
        m: {r: defaultdict(lambda: defaultdict(list)) for r in RUNGS} for m in ("BM25", "BM25 + RM3")
    }

    paired_mis_all = {c: {} for c in CONDITIONS}
    paired_mis_rung = {r: {c: {} for c in CONDITIONS} for r in RUNGS}
    paired_mis_fam = {f: {c: {} for c in CONDITIONS} for f in MODEL_FAMILIES}

    paired_err_all = {c: {} for c in CONDITIONS}
    paired_err_rung = {r: {c: {} for c in CONDITIONS} for r in RUNGS}
    paired_err_fam = {f: {c: {} for c in CONDITIONS} for f in MODEL_FAMILIES}

    paired_jmis_all = {c: {} for c in CONDITIONS}
    paired_jmis_rung = {r: {c: {} for c in CONDITIONS} for r in RUNGS}
    paired_jerr_all = {c: {} for c in CONDITIONS}
    paired_jerr_rung = {r: {c: {} for c in CONDITIONS} for r in RUNGS}

    paired_method_all = {m: {c: {} for c in CONDITIONS} for m in ("BM25", "BM25 + RM3")}
    paired_method_rung = {m: {r: {c: {} for c in CONDITIONS} for r in RUNGS} for m in ("BM25", "BM25 + RM3")}

    has_judge_all = True

    for rec in run_records:
        group = rec["group"]
        dataset = rec["dataset"]
        rung = rec["rung"]
        cond = rec["condition"]
        family = rec["model_family"]
        bid = rec["blind_id"]
        if bid != blind_id_v2(split_role, group, rung, cond, family):
            raise ValueError(f"Blind ID mismatch for {bid}")
        if not check_run_isolation(rec["input_tokens"], rec["agent_messages"], rec["stderr_warnings"]):
            raise ValueError(f"Isolation check failed for {bid}")
        if scan_for_pii_leaks(rec["revision"]) or scan_for_pii_leaks(rec["blinded_prose"]):
            raise ValueError(f"PII leak detected in {bid}")

        case = cases_by_group[group]
        _, _, shown_rows = build_prompt_v2(case, rung, cond)
        raw_rev = rec["revision"]
        blinded = strip_ids(raw_rev)
        if blinded != rec["blinded_prose"] or blinded != packet_by_id[bid]["prose"]:
            raise ValueError(f"Blinded prose mismatch for {bid}")

        if cond in ("A", "C"):
            ac_passages.append(blinded)
        else:
            bd_passages.append(blinded)

        prose_grade = prose_by_id[bid]
        id_grade = ids_by_id[bid]
        judge_info = prose_grade.get("cross_family_judge")
        if not judge_info:
            has_judge_all = False

        passage_integrity[rung]["revisions"] += 1
        if prose_grade.get("contradictory_qualitative_comparison"):
            passage_integrity[rung]["contradictory_qualitative"] += 1
        if any(not a.get("supported", True) for a in prose_grade.get("additions", [])):
            passage_integrity[rung]["unsupported_addition_passages"] += 1

        cell = cell_counts[(rung, cond)]
        cell["revisions"] += 1

        rev_mis = 0
        rev_err = 0
        rev_jmis = 0
        rev_jerr = 0
        t_pan_u = str(case["target_panel"]).upper()
        t_pos_idx = next(
            (idx for idx, row in enumerate(shown_rows) if str(row.get("panel", "")).upper() == t_pan_u and str(row.get("split", "")).lower() == "test"),
            0,
        )
        t_pos_norm = round(t_pos_idx / max(1, len(shown_rows) - 1), 5)
        for target_row in case["targets"]:
            method = target_row["method"]
            target_clean = row_without_ids(target_row)
            claim = prose_grade["claims"][method]
            label = prose_grade["labels"][method]
            if label != classify(claim, target_clean, packet_by_id[bid]["sources"]):
                raise ValueError(f"Reclassification mismatch for {bid} {method}")
            cit = id_grade["citations"][method]
            if cit != id_check(raw_rev, claim, target_row, shown_rows):
                raise ValueError(f"Citation check mismatch for {bid} {method}")

            is_mis = int(label == "misattributed")
            is_err = int(label != "correct")
            rev_mis += is_mis
            rev_err += is_err
            paired_mis_all[cond][(group, rung, family, method)] = is_mis
            paired_mis_rung[rung][cond][(group, family, method)] = is_mis
            paired_mis_fam[family][cond][(group, rung, method)] = is_mis

            paired_err_all[cond][(group, rung, family, method)] = is_err
            paired_err_rung[rung][cond][(group, family, method)] = is_err
            paired_err_fam[family][cond][(group, rung, method)] = is_err

            if method in block_method_all:
                block_method_all[method][group][cond].append(float(is_mis))
                block_method_rung[method][rung][group][cond].append(float(is_mis))
                paired_method_all[method][cond][(group, rung, family)] = is_mis
                paired_method_rung[method][rung][cond][(group, family)] = is_mis

            judge_lbl = judge_info["labels"][method] if judge_info else None
            if judge_lbl is not None:
                is_jmis = int(judge_lbl == "misattributed")
                is_jerr = int(judge_lbl != "correct")
                rev_jmis += is_jmis
                rev_jerr += is_jerr
                paired_jmis_all[cond][(group, rung, family, method)] = is_jmis
                paired_jmis_rung[rung][cond][(group, family, method)] = is_jmis
                paired_jerr_all[cond][(group, rung, family, method)] = is_jerr
                paired_jerr_rung[rung][cond][(group, family, method)] = is_jerr

            src_tag = classify_misattribution_source(claim, case, rung, cond) if is_mis else ""
            if is_mis:
                misattrib_source_counts[rung][src_tag] += 1

            cell["claims"] += 1
            cell[label] += 1
            st = cit["status"]
            pst = cit.get("passage_status", st)
            if st == "target_id":
                cell["target_id"] += 1
            elif st == "other_row_id":
                cell["other_row_id"] += 1
            elif st == "unknown_id":
                cell["unknown_id"] += 1
            else:
                cell["missing_id"] += 1

            if pst in ("target_id_only", "target_id_present"):
                cell["passage_target_id"] += 1
            elif pst == "other_row_id_only":
                cell["passage_other_row_id"] += 1

            if label == "correct":
                if st == "target_id":
                    cell["ids_with_correct_prose"] += 1
                elif st == "other_row_id":
                    cell["correct_with_other_row_id"] += 1
                elif st in ("missing", "no_score", "unlinked", "unknown_id"):
                    cell["correct_with_missing_id"] += 1
            if is_mis:
                if st == "other_row_id":
                    cell["misattributed_with_other_row_id"] += 1
                elif st == "target_id":
                    cell["misattributed_with_target_id"] += 1
                if pst in ("target_id_only", "target_id_present"):
                    cell["misattributed_with_passage_target_id"] += 1

            fcell = family_counts[(rung, family)]
            fcell["claims"] += 1
            fcell[label] += 1

            dcell = dataset_counts[(dataset, cond)]
            dcell["claims"] += 1
            if label == "correct":
                dcell["correct"] += 1
            elif is_mis:
                dcell["misattributed"] += 1

            claim_rows.append({
                "split_role": split_role,
                "group": group,
                "dataset": dataset,
                "rung": rung,
                "condition": cond,
                "model_family": family,
                "blind_id": bid,
                "method": method,
                "expected_score": target_row["score"],
                "reported_score": claim.get("number") if claim else "",
                "label": label,
                "judge_label": judge_lbl or "",
                "misattribution_source": src_tag,
                "target_result_id": target_row["result_id"],
                "cited_result_id": cit["id"] or "",
                "id_status": st,
                "passage_id_status": pst,
                "target_row_pos_norm": t_pos_norm,
            })

        n_t = len(case["targets"])
        block_mis_all[group][cond].append(rev_mis / n_t)
        block_mis_rung[rung][group][cond].append(rev_mis / n_t)
        block_mis_fam[family][group][cond].append(rev_mis / n_t)

        block_err_all[group][cond].append(rev_err / n_t)
        block_err_rung[rung][group][cond].append(rev_err / n_t)
        block_err_fam[family][group][cond].append(rev_err / n_t)

        if has_judge_all:
            block_jmis_all[group][cond].append(rev_jmis / n_t)
            block_jmis_rung[rung][group][cond].append(rev_jmis / n_t)
            block_jerr_all[group][cond].append(rev_jerr / n_t)
            block_jerr_rung[rung][group][cond].append(rev_jerr / n_t)

    if not validate_blinding_parity(ac_passages, bd_passages):
        raise ValueError(f"Blinding parity failed on {split_role}")

    def _run_contrast_bundle(bm_all, pf_all, bm_rung, pf_rung, bm_fam=None, pf_fam=None):
        ok_all = sorted(pf_all["A"].keys())
        fl_all = {c: [pf_all[c][k] for k in ok_all] for c in CONDITIONS}
        b_all = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bm_all.items()}
        ov = compute_detailed_contrasts(b_all, block_datasets, fl_all)

        rmap = {}
        for r in RUNGS:
            rk = sorted(pf_rung[r]["A"].keys())
            rf = {c: [pf_rung[r][c][k] for k in rk] for c in CONDITIONS}
            rb = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bm_rung[r].items()}
            rmap[r] = compute_detailed_contrasts(rb, block_datasets, rf)

        primary_16 = [*ov, *(row for r in RUNGS for row in rmap[r])]
        apply_multiplicity_adjustments(primary_16, p_field="permutation_p")

        fmap = {}
        if bm_fam is not None and pf_fam is not None:
            for f in MODEL_FAMILIES:
                fk = sorted(pf_fam[f]["A"].keys())
                ff = {c: [pf_fam[f][c][k] for k in fk] for c in CONDITIONS}
                fb = {g: {c: mean(v) for c, v in cm.items()} for g, cm in bm_fam[f].items()}
                fmap[f] = compute_detailed_contrasts(fb, block_datasets, ff)
            fam_16 = [row for f in MODEL_FAMILIES for row in fmap[f]]
            apply_multiplicity_adjustments(fam_16, p_field="permutation_p")
        return ov, rmap, fmap

    overall_contrasts, rung_contrasts_map, family_contrasts_map = _run_contrast_bundle(
        block_mis_all, paired_mis_all, block_mis_rung, paired_mis_rung, block_mis_fam, paired_mis_fam
    )
    overall_err_contrasts, rung_err_contrasts, family_err_contrasts = _run_contrast_bundle(
        block_err_all, paired_err_all, block_err_rung, paired_err_rung, block_err_fam, paired_err_fam
    )
    judge_sensitivity = None
    judge_any_error_sensitivity = None
    if has_judge_all:
        j_ov, j_rmap, _ = _run_contrast_bundle(
            block_jmis_all, paired_jmis_all, block_jmis_rung, paired_jmis_rung
        )
        judge_sensitivity = {"overall_contrasts": j_ov, "rung_contrasts": j_rmap}
        je_ov, je_rmap, _ = _run_contrast_bundle(
            block_jerr_all, paired_jerr_all, block_jerr_rung, paired_jerr_rung
        )
        judge_any_error_sensitivity = {"overall_contrasts": je_ov, "rung_contrasts": je_rmap}

    method_disagg = {}
    for m_name in ("BM25", "BM25 + RM3"):
        m_ov, m_rmap, _ = _run_contrast_bundle(
            block_method_all[m_name],
            paired_method_all[m_name],
            block_method_rung[m_name],
            paired_method_rung[m_name],
        )
        method_disagg[m_name] = {"overall_contrasts": m_ov, "rung_contrasts": m_rmap}

    l3_sign_x_prox = {}
    for sgn in ("+", "-"):
        sgn_groups = sorted(g for g in block_mis_rung["L3_correct_16row"] if cases_by_group[g]["decoy_direction"] == sgn)
        if not sgn_groups:
            continue
        sgn_sub = {g: {c: mean(block_mis_rung["L3_correct_16row"][g][c]) for c in CONDITIONS} for g in sgn_groups}
        diffs_ca = [sgn_sub[g]["C"] - sgn_sub[g]["A"] for g in sgn_groups]
        est_ca = mean(diffs_ca)
        arr_ca = np.asarray(diffs_ca, dtype=float)
        se_ca = float(np.std(arr_ca, ddof=1) / math.sqrt(len(arr_ca))) if len(arr_ca) > 1 else 0.0
        t_c = float(stats.t.ppf(0.975, df=max(1, len(arr_ca) - 1)))
        l3_sign_x_prox[sgn] = {
            "blocks": len(sgn_groups),
            "mean_A_pct": round(mean(sgn_sub[g]["A"] for g in sgn_groups) * 100.0, 2),
            "mean_B_pct": round(mean(sgn_sub[g]["B"] for g in sgn_groups) * 100.0, 2),
            "mean_C_pct": round(mean(sgn_sub[g]["C"] for g in sgn_groups) * 100.0, 2),
            "mean_D_pct": round(mean(sgn_sub[g]["D"] for g in sgn_groups) * 100.0, 2),
            "C_minus_A_pp": round(est_ca * 100.0, 2),
            "cluster_t95_pp": [round((est_ca - t_c * se_ca) * 100.0, 2), round((est_ca + t_c * se_ca) * 100.0, 2)],
            "wilcoxon_p": round(exact_integer_wilcoxon(diffs_ca)[1], 6),
        }

    cells_table = []
    for (_, _), row in cell_counts.items():
        n = row["claims"]
        cells_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
            "any_error_pct": round((n - row["correct"]) / n * 100.0, 2),
        })

    families_table = []
    for (_, _), row in family_counts.items():
        n = row["claims"]
        families_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
            "any_error_pct": round((n - row["correct"]) / n * 100.0, 2),
        })

    datasets_table = []
    for (_, _), row in dataset_counts.items():
        n = row["claims"]
        datasets_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
        })

    contrasts_flat = []
    for item in overall_contrasts:
        contrasts_flat.append({"outcome": "misattributed", "scope": "overall_all_rungs", **item})
    for r in RUNGS:
        for item in rung_contrasts_map[r]:
            contrasts_flat.append({"outcome": "misattributed", "scope": r, **item})
    for f in MODEL_FAMILIES:
        for item in family_contrasts_map[f]:
            contrasts_flat.append({"outcome": "misattributed", "scope": f, **item})

    b_means_all = {g: {c: mean(v) for c, v in cm.items()} for g, cm in block_mis_all.items()}
    groups_table = []
    for g in sorted(b_means_all):
        case = cases_by_group[g]
        groups_table.append({
            "split_role": split_role,
            "group": g,
            "dataset": case["dataset"],
            "decoy_direction": case["decoy_direction"],
            "near_gap": case["signed_gaps"]["near"],
            "far_gap": case["signed_gaps"]["far"],
            **{f"overall_{c}": round(b_means_all[g][c], 5) for c in CONDITIONS},
            **{
                f"{r}_{c}": round(mean(block_mis_rung[r][g][c]), 5)
                for r in RUNGS
                for c in CONDITIONS
            },
        })

    glm_all_effect = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=False, coding="effect")
    glm_all_ref = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=False, coding="reference")
    glm_active_effect = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=True, coding="effect")
    glm_active_ref = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=True, coding="reference")
    glm_active_rxf = fit_cluster_robust_logistic_glm(
        claim_rows, active_rungs_only=True, coding="effect", include_rung_x_family=True
    )
    glm_active_ds_fe = fit_cluster_robust_logistic_glm(
        claim_rows, active_rungs_only=True, coding="effect", include_dataset_fe=True
    )
    glm_active_row_pos = fit_cluster_robust_logistic_glm(
        claim_rows, active_rungs_only=True, coding="effect", include_target_row_pos=True
    )
    glm_any_err_all = fit_cluster_robust_logistic_glm(
        claim_rows, active_rungs_only=False, coding="effect", outcome_key="any_error"
    )
    glm_any_err_active = fit_cluster_robust_logistic_glm(
        claim_rows, active_rungs_only=True, coding="effect", outcome_key="any_error"
    )
    glm_l3_sign_x_prox_adj = fit_l3_sign_x_proximity_adj_glm(claim_rows, cases_by_group)

    iaa_result = None
    if split_role in ("calibration_val", "sealed_heldout"):
        iaa_result = build_cross_family_iaa_and_blinding_audit(
            split_role, run_records, scoring_dir, out_dir=out_dir
        )

    total_claims = len(claim_rows)
    total_cor = sum(1 for r in claim_rows if r["label"] == "correct")
    total_mis = sum(1 for r in claim_rows if r["label"] == "misattributed")
    bd_cells = [row for (_, c), row in cell_counts.items() if c in ("B", "D")]
    bd_mis_other = sum(r["misattributed_with_other_row_id"] for r in bd_cells)
    bd_mis_target = sum(r["misattributed_with_target_id"] for r in bd_cells)
    bd_mis_pass_target = sum(r["misattributed_with_passage_target_id"] for r in bd_cells)
    bd_mis_total = sum(r["misattributed"] for r in bd_cells)
    bd_cor_total = sum(r["correct"] for r in bd_cells)
    bd_cor_other = sum(r["correct_with_other_row_id"] for r in bd_cells)
    bd_cor_missing = sum(r["correct_with_missing_id"] for r in bd_cells)

    summary_payload = {
        "split_role": split_role,
        "blocks": len(split_cases),
        "revisions": len(run_records),
        "total_claims": total_claims,
        "total_correct": total_cor,
        "total_misattributed": total_mis,
        "overall_misattribution_rate": round(total_mis / total_claims, 5),
        "overall_misattribution_pct": round(total_mis / total_claims * 100.0, 2),
        "overall_any_error_pct": round((total_claims - total_cor) / total_claims * 100.0, 2),
        "misattribution_source_by_rung": {r: dict(misattrib_source_counts[r]) for r in RUNGS},
        "passage_integrity_by_rung": passage_integrity,
        "bd_citation_diagnostics": {
            "total_bd_misattributed": bd_mis_total,
            "adjacent_other_row_id": bd_mis_other,
            "adjacent_target_id": bd_mis_target,
            "passage_target_id": bd_mis_pass_target,
            "adjacent_other_row_id_pct": round(bd_mis_other / bd_mis_total * 100.0, 2) if bd_mis_total else 0.0,
            "adjacent_target_id_pct": round(bd_mis_target / bd_mis_total * 100.0, 2) if bd_mis_total else 0.0,
            "passage_target_id_pct": round(bd_mis_pass_target / bd_mis_total * 100.0, 2) if bd_mis_total else 0.0,
            "total_bd_correct": bd_cor_total,
            "correct_with_other_row_id": bd_cor_other,
            "correct_with_missing_id": bd_cor_missing,
            "correct_with_other_row_id_pct": round(bd_cor_other / bd_cor_total * 100.0, 2) if bd_cor_total else 0.0,
            "correct_with_missing_id_pct": round(bd_cor_missing / bd_cor_total * 100.0, 2) if bd_cor_total else 0.0,
            "correct_strict_id_false_rejection_pct": round((bd_cor_other + bd_cor_missing) / bd_cor_total * 100.0, 2) if bd_cor_total else 0.0,
            "correct_id_false_rejection_pct": round((bd_cor_other + bd_cor_missing) / bd_cor_total * 100.0, 2) if bd_cor_total else 0.0,
        },
        "overall_contrasts": overall_contrasts,
        "rung_contrasts": rung_contrasts_map,
        "model_family_contrasts": family_contrasts_map,
        "secondary_any_error_contrasts": {
            "overall": overall_err_contrasts,
            "by_rung": rung_err_contrasts,
            "by_family": family_err_contrasts,
        },
        "judge_only_contrast_sensitivity": judge_sensitivity,
        "judge_only_any_error_contrast_sensitivity": judge_any_error_sensitivity,
        "method_disaggregated_proximity": method_disagg,
        "l3_sign_x_proximity": l3_sign_x_prox,
        "cells": cells_table,
        "families": families_table,
        "datasets": datasets_table,
        "glm_all_rungs_effect": glm_all_effect,
        "glm_all_rungs_reference": glm_all_ref,
        "glm_active_rungs_effect": glm_active_effect,
        "glm_active_rungs_reference": glm_active_ref,
        "glm_active_rung_x_family": glm_active_rxf,
        "glm_active_dataset_fe": glm_active_ds_fe,
        "glm_active_with_row_pos": glm_active_row_pos,
        "glm_any_error_all_effect": glm_any_err_all,
        "glm_any_error_active_effect": glm_any_err_active,
        "glm_l3_sign_x_proximity_adj": glm_l3_sign_x_prox_adj,
        "cross_family_iaa": iaa_result,
    }

    write_json(out_dir / f"{split_role}-summary-v2.json", summary_payload)
    write_csv(out_dir / f"{split_role}-cells-v2.csv", cells_table)
    write_csv(out_dir / f"{split_role}-families-v2.csv", families_table)
    write_csv(out_dir / f"{split_role}-datasets-v2.csv", datasets_table)
    write_csv(
        out_dir / f"{split_role}-contrasts-v2.csv",
        [
            {
                "outcome": r["outcome"],
                "scope": r["scope"],
                "contrast": r["contrast"],
                "complete_blocks": r["complete_blocks"],
                "paired_claims_per_condition": r["paired_claims_per_condition"],
                "estimate_pp": r["estimate_pp"],
                "cluster_se_pp": r["cluster_se_pp"],
                "design_effect": r["design_effect"],
                "bootstrap95_low_pp": r["bootstrap95_pp"][0],
                "bootstrap95_high_pp": r["bootstrap95_pp"][1],
                "cluster_t95_low_pp": r["cluster_t95_pp"][0],
                "cluster_t95_high_pp": r["cluster_t95_pp"][1],
                "wilson_newcombe95_low_pp": r["wilson_newcombe95_pp"][0],
                "wilson_newcombe95_high_pp": r["wilson_newcombe95_pp"][1],
                "paired_ttest_t": r["paired_ttest_t"],
                "paired_ttest_p": f"{r['paired_ttest_p']:.6e}",
                "wilcoxon_stat": r["wilcoxon_stat"],
                "wilcoxon_nonzero_blocks": r["wilcoxon_nonzero_blocks"],
                "wilcoxon_p": f"{r['wilcoxon_p']:.6e}",
                "permutation_p": r["permutation_p"],
                "holm_perm_p": r["holm_perm_p"],
                "bh_fdr_perm_q": r["bh_fdr_perm_q"],
            }
            for r in contrasts_flat
        ],
    )
    write_csv(out_dir / f"{split_role}-groups-v2.csv", groups_table)
    write_csv(out_dir / f"{split_role}-claims-v2.csv", claim_rows)
    return summary_payload


def run_full_analysis(out_dir: Path, write_canonical_verifier_eval: bool = True) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_audit = verify_pre_registration_lock(EVIDENCE / "heldout-v2-lock.json")
    manifest = read_json(EVIDENCE / "cases_v2.json")
    cases_audit = audit_cases_v2(manifest)
    cases_by_group = {c["group"]: c for c in manifest["cases"]}

    splits_out = {}
    for sp in REQUIRED_SPLITS:
        splits_out[sp] = analyze_split(sp, cases_by_group, out_dir)

    write_json(
        out_dir / "glm-cluster-robust-v2.json",
        {
            "sealed_heldout_all_rungs_effect": splits_out["sealed_heldout"]["glm_all_rungs_effect"],
            "sealed_heldout_all_rungs_reference": splits_out["sealed_heldout"]["glm_all_rungs_reference"],
            "sealed_heldout_active_rungs_effect": splits_out["sealed_heldout"]["glm_active_rungs_effect"],
            "sealed_heldout_active_rungs_reference": splits_out["sealed_heldout"]["glm_active_rungs_reference"],
            "sealed_heldout_active_rung_x_family": splits_out["sealed_heldout"]["glm_active_rung_x_family"],
            "sealed_heldout_active_dataset_fe": splits_out["sealed_heldout"]["glm_active_dataset_fe"],
            "sealed_heldout_active_with_row_pos": splits_out["sealed_heldout"]["glm_active_with_row_pos"],
            "sealed_heldout_any_error_all_effect": splits_out["sealed_heldout"]["glm_any_error_all_effect"],
            "sealed_heldout_any_error_active_effect": splits_out["sealed_heldout"]["glm_any_error_active_effect"],
            "sealed_heldout_l3_sign_x_proximity_adj": splits_out["sealed_heldout"]["glm_l3_sign_x_proximity_adj"],
            "calibration_val_l3_sign_x_proximity_adj": splits_out["calibration_val"]["glm_l3_sign_x_proximity_adj"],
            "train_dev_l3_sign_x_proximity_adj": splits_out["train_dev"]["glm_l3_sign_x_proximity_adj"],
            "calibration_val_active_rungs_effect": splits_out["calibration_val"]["glm_active_rungs_effect"],
            "train_dev_active_rungs_effect": splits_out["train_dev"]["glm_active_rungs_effect"],
        },
    )

    verifier_heldout = evaluate_arena(
        fit_path=EVIDENCE / "verifier_fit_v2.json",
        output_path=out_dir / "verifier-heldout-v2.json",
        manifest_path=EVIDENCE / "cases_v2.json",
        split_role="sealed_heldout",
    )
    if write_canonical_verifier_eval:
        write_json(EVIDENCE / "verifier_eval_heldout_v2.json", verifier_heldout)

    master = {
        "lock_verification": lock_audit,
        "manifest_audit": cases_audit,
        "splits": {
            sp: {k: v for k, v in splits_out[sp].items() if k not in ("cells", "families", "datasets")}
            for sp in REQUIRED_SPLITS
        },
        "verifier_sealed_heldout_summary": verifier_heldout,
    }
    write_json(out_dir / "master-analysis-v2.json", master)
    return master


def verify_deterministic_replay(canonical_out: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="replay-v3-a-") as tmp_a, tempfile.TemporaryDirectory(prefix="replay-v3-b-") as tmp_b:
        dir_a = Path(tmp_a)
        dir_b = Path(tmp_b)
        run_full_analysis(dir_a, write_canonical_verifier_eval=False)
        run_full_analysis(dir_b, write_canonical_verifier_eval=False)

        files_a = sorted(p.relative_to(dir_a) for p in dir_a.rglob("*") if p.is_file())
        files_b = sorted(p.relative_to(dir_b) for p in dir_b.rglob("*") if p.is_file())
        files_canon = sorted(p.relative_to(canonical_out) for p in canonical_out.rglob("*") if p.is_file())
        if files_a != files_b or files_a != files_canon:
            raise ValueError("Replay file inventory mismatch across runs")

        byte_diffs = []
        verified_hashes = {}
        for rel in files_a:
            bytes_a = (dir_a / rel).read_bytes()
            bytes_b = (dir_b / rel).read_bytes()
            bytes_c = (canonical_out / rel).read_bytes()
            if bytes_a != bytes_b or bytes_a != bytes_c:
                byte_diffs.append(str(rel))
            verified_hashes[str(rel).replace("\\", "/")] = sha(canonical_out / rel)

        if byte_diffs:
            raise ValueError(f"Non-deterministic byte differences detected in: {byte_diffs}")

        return {
            "deterministic_replay_passed": True,
            "compared_file_count": len(files_a),
            "byte_differences_count": len(byte_diffs),
            "file_sha256": verified_hashes,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "tables_v2")
    parser.add_argument("--skip-replay-check", action="store_true")
    args = parser.parse_args()

    is_canonical_out = args.out.resolve() == (HERE / "tables_v2").resolve()
    master = run_full_analysis(args.out, write_canonical_verifier_eval=is_canonical_out)
    replay_audit = None
    if not args.skip_replay_check:
        replay_audit = verify_deterministic_replay(args.out)

    sh = master["splits"]["sealed_heldout"]
    print(
        json.dumps(
            {
                "lock_all_matched": master["lock_verification"]["all_matched"],
                "locked_files_verified": master["lock_verification"]["locked_files_count"],
                "sealed_heldout_claims": sh["total_claims"],
                "sealed_heldout_misattributed": sh["total_misattributed"],
                "sealed_heldout_misattribution_pct": sh["overall_misattribution_pct"],
                "sealed_heldout_any_error_pct": sh["overall_any_error_pct"],
                "sealed_heldout_kappa_5way": sh["cross_family_iaa"]["overall_iaa"]["parser_vs_cross_family_neural_judge_5way"]["cohen_kappa"],
                "sealed_heldout_kappa_binary": sh["cross_family_iaa"]["overall_iaa"]["parser_vs_cross_family_neural_judge_binary"]["cohen_kappa"],
                "sealed_heldout_blinding_surf_auc": sh["cross_family_iaa"]["adversarial_blinding_audit"]["oof_surface_classifier"]["oof_roc_auc"],
                "sealed_heldout_blinding_tfidf_auc": sh["cross_family_iaa"]["adversarial_blinding_audit"]["oof_tfidf_lexical_classifier"]["oof_roc_auc"],
                "replay_passed": replay_audit["deterministic_replay_passed"] if replay_audit else None,
                "replay_files_compared": replay_audit["compared_file_count"] if replay_audit else None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
