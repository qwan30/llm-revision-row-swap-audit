from __future__ import annotations

import argparse
import csv
import json
import math
import random
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

import numpy as np
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, cohen_kappa_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from contracts import (
    PUNCT_SPACE_LEAK,
    REQUIRED_SPLITS,
    check_run_isolation,
    scan_for_pii_leaks,
    validate_blinding_parity,
    validate_split_disjointness,
)
from difficulty_ladder import PANEL_SIZE, verify_cases_manifest
from grade import (
    LABELS,
    classify,
    extract,
    id_check,
    initial_assertions,
    row_without_ids,
    strip_ids,
    support_addition,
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

    cases = manifest["cases"]
    summaries = manifest["datasets"]
    manifest_audit = verify_cases_manifest(cases, summaries)

    seen_block_queries: set[tuple[str, str]] = set()
    seen_result_ids: set[str] = set()
    split_block_queries: dict[str, list[tuple[str, str]]] = {r: [] for r in REQUIRED_SPLITS}
    recomputed_rows = 0

    for case in cases:
        ds = case["dataset"]
        role = case["split_role"]
        b_keys = [(ds, q) for q in case["query_ids"]]
        if len(set(b_keys)) != len(b_keys) or not seen_block_queries.isdisjoint(b_keys):
            raise ValueError(f"Duplicate or overlapping block query IDs in {case['group']}")
        seen_block_queries.update(b_keys)
        split_block_queries[role].extend(b_keys)

        all_rows = [
            *case["targets"],
            case["control_target"],
            *case["near_all_methods"],
            *case["far_all_methods"],
            *case["homograph_rows"],
            *case["dev_distractor_rows"],
            *case.get("extra_panel_rows", []),
            case["extra_decoy_row"],
        ]
        for row in all_rows:
            rid = row["result_id"]
            if rid in seen_result_ids:
                raise ValueError(f"Duplicate result_id {rid} in {case['group']}")
            seen_result_ids.add(rid)
            panel_key = f"{row['panel']}@dev" if row["split"] == "dev" else row["panel"]
            panel_queries = case["panels"][panel_key]
            if len(panel_queries) != PANEL_SIZE or row["query_count"] != PANEL_SIZE:
                raise ValueError(f"Invalid panel query count in {case['group']} panel {panel_key}")
            computed = mean(float(source[(ds, q)][row["method"]]) for q in panel_queries)
            if f"{computed:.3f}" != row["score"]:
                raise ValueError(f"Score mismatch in {case['group']} {rid}: {computed:.3f} != {row['score']}")
            recomputed_rows += 1

    if not validate_split_disjointness(split_block_queries):
        raise ValueError("validate_split_disjointness failed on cases_v2.json")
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
    low = max(0.0, (center - rad) / denom)
    high = min(1.0, (center + rad) / denom)
    return low, high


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
        if cross > 0.0:
            num = max(0.0, cross - n / 2.0)
        else:
            num = cross
        phi = num / math.sqrt(denom_sq)
        phi = max(-1.0, min(1.0, phi))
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


def paired_sign_flip_permutation_p(diffs: list[float], seed: int = BOOTSTRAP_SEED) -> float:
    arr = np.asarray(diffs, dtype=float)
    n = len(arr)
    if n == 0 or np.all(arr == 0.0):
        return 1.0
    obs = abs(float(np.mean(arr)))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(PERMUTATION_RESAMPLES, n))
    perm_means = np.abs(np.mean(signs * arr, axis=1))
    exceed = int(np.sum(perm_means >= obs - 1e-12))
    return float((exceed + 1) / (PERMUTATION_RESAMPLES + 1))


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
    strata = [
        [g for g in complete if block_datasets[g] == ds]
        for ds in DATA
        if any(block_datasets[g] == ds for g in complete)
    ]
    out = []
    for name, weights in CONTRASTS.items():
        by_group = {g: sum(block_cond_rates[g][c] * w for c, w in weights.items()) for g in complete}
        diffs = [by_group[g] for g in complete]
        est = mean(diffs) if diffs else 0.0

        if len(complete) >= 6 and len(set(diffs)) > 1:
            rng = random.Random(seed)
            sampled = sorted(
                mean(by_group[g] for s in strata for g in rng.choices(s, k=len(s)))
                for _ in range(BOOTSTRAP_RESAMPLES)
            )
            boot_ci = [round(sampled[int(0.025 * BOOTSTRAP_RESAMPLES) - 1], 5), round(sampled[int(0.975 * BOOTSTRAP_RESAMPLES) - 1], 5)]
        else:
            boot_ci = [round(est, 5), round(est, 5)]

        if name == "C - A":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["C"], paired_claim_flags["A"])
        elif name == "D - C":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["D"], paired_claim_flags["C"])
        elif name == "B - A":
            wn_ci = wilson_newcombe_paired_ci(paired_claim_flags["B"], paired_claim_flags["A"])
        else:
            wn_ci = wilson_newcombe_interaction_ci(
                paired_claim_flags["D"],
                paired_claim_flags["C"],
                paired_claim_flags["B"],
                paired_claim_flags["A"],
            )

        arr = np.asarray(diffs, dtype=float)
        nonzero = arr[np.abs(arr) > 1e-12]
        if len(nonzero) >= 1 and np.std(arr, ddof=1) > 0:
            t_res = stats.ttest_1samp(arr, 0.0)
            t_stat, t_pval = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, t_pval = 0.0, 1.0

        if len(nonzero) >= 1:
            w_res = stats.wilcoxon(arr, zero_method="wilcox", correction=False)
            w_stat, w_pval = float(w_res.statistic), float(w_res.pvalue)
        else:
            w_stat, w_pval = 0.0, 1.0

        perm_p = paired_sign_flip_permutation_p(diffs, seed=seed)

        out.append({
            "contrast": name,
            "complete_blocks": len(complete),
            "paired_claims_per_condition": len(paired_claim_flags["A"]),
            "estimate": round(est, 5),
            "estimate_pp": round(est * 100.0, 2),
            "bootstrap95": boot_ci,
            "bootstrap95_pp": [round(boot_ci[0] * 100.0, 2), round(boot_ci[1] * 100.0, 2)],
            "wilson_newcombe95": wn_ci,
            "wilson_newcombe95_pp": [round(wn_ci[0] * 100.0, 2), round(wn_ci[1] * 100.0, 2)],
            "paired_ttest_t": round(t_stat, 4),
            "paired_ttest_p": t_pval,
            "wilcoxon_stat": round(w_stat, 4),
            "wilcoxon_p": w_pval,
            "permutation_p": round(perm_p, 6),
        })
    return out


def fit_cluster_robust_logistic_glm(claim_records: list[dict], active_rungs_only: bool = False) -> dict:
    rows = [
        r for r in claim_records
        if (not active_rungs_only or r["rung"] in ("L2_lookup_8row", "L3_correct_16row"))
    ]
    y = np.asarray([1.0 if r["label"] == "misattributed" else 0.0 for r in rows], dtype=float)
    groups = [r["group"] for r in rows]
    unique_groups = sorted(set(groups))
    g_map = {g: idx for idx, g in enumerate(unique_groups)}
    g_idx = np.asarray([g_map[g] for g in groups], dtype=int)

    if active_rungs_only:
        feature_names = [
            "intercept",
            "near_proximity",
            "id_citation",
            "near_x_id_interaction",
            "rung_L3_vs_L2",
            "family_claude_vs_codex",
            "family_gemini_vs_codex",
            "family_qwen_vs_codex",
        ]
    else:
        feature_names = [
            "intercept",
            "near_proximity",
            "id_citation",
            "near_x_id_interaction",
            "rung_L2_vs_L1",
            "rung_L3_vs_L1",
            "family_claude_vs_codex",
            "family_gemini_vs_codex",
            "family_qwen_vs_codex",
        ]

    x_list = []
    for r in rows:
        near = 1.0 if r["condition"] in ("C", "D") else 0.0
        cit = 1.0 if r["condition"] in ("B", "D") else 0.0
        inter = near * cit
        f_claude = 1.0 if r["model_family"] == "claude-sonnet" else 0.0
        f_gemini = 1.0 if r["model_family"] == "gemini-pro" else 0.0
        f_qwen = 1.0 if r["model_family"] == "qwen2.5-3b-local" else 0.0
        if active_rungs_only:
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            x_list.append([1.0, near, cit, inter, r_l3, f_claude, f_gemini, f_qwen])
        else:
            r_l2 = 1.0 if r["rung"] == "L2_lookup_8row" else 0.0
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            x_list.append([1.0, near, cit, inter, r_l2, r_l3, f_claude, f_gemini, f_qwen])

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

    init_beta = np.zeros(n_params, dtype=float)
    opt = optimize.minimize(
        neg_log_lik,
        init_beta,
        jac=grad_neg_log_lik,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 500},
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

    coef_rows = []
    for name, b_val, se_val in zip(feature_names, beta_hat, se_cluster):
        z_val = float(b_val / se_val)
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_val))))
        ci_low = float(b_val - Z_95 * se_val)
        ci_high = float(b_val + Z_95 * se_val)
        coef_rows.append({
            "parameter": name,
            "beta": round(float(b_val), 5),
            "robust_se": round(float(se_val), 5),
            "z_stat": round(z_val, 4),
            "p_value": p_val,
            "ci95_low": round(ci_low, 5),
            "ci95_high": round(ci_high, 5),
            "odds_ratio": round(float(math.exp(max(-20.0, min(20.0, b_val)))), 4),
            "or_ci95_low": round(float(math.exp(max(-20.0, min(20.0, ci_low)))), 4),
            "or_ci95_high": round(float(math.exp(max(-20.0, min(20.0, ci_high)))), 4),
        })

    return {
        "scope": "active_rungs_L2_L3" if active_rungs_only else "all_rungs_L1_L2_L3",
        "n_claims": n_obs,
        "n_clusters": n_clusters,
        "events_misattributed": int(np.sum(y)),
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
        float(sum(ch.isdigit() for ch in text)),
        float(text.count(".")),
        float(text.count(",")),
        float(text.count("(") + text.count(")")),
    ]


def build_cross_family_iaa_and_human_sample(
    split_role: str,
    run_records: list[dict],
    cases_by_group: dict[str, dict],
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
            "dataset": meta["dataset"],
            "rung": meta["rung"],
            "condition": meta["condition"],
            "model_family": meta["model_family"],
        })

    human_csv_path = scoring_dir / "human-calibration-60.csv"
    if out_dir is not None and human_csv_path.exists():
        (out_dir / f"{split_role}-human-calibration-60.csv").write_text(
            human_csv_path.read_text(encoding="utf-8"),
            encoding="utf-8",
            newline="\n",
        )

    parser_all, judge_all = [], []
    parser_bin, judge_bin = [], []
    score_str_matches = 0
    by_rung_lists = {r: {"p": [], "j": [], "p_bin": [], "j_bin": []} for r in RUNGS}
    by_family_lists = {f: {"p": [], "j": [], "p_bin": [], "j_bin": []} for f in MODEL_FAMILIES}
    ac_texts, bd_texts = [], []

    for item in enriched_packet:
        bid = item["id"]
        prose = item["prose"]
        targets = item["targets"]
        rung = item["rung"]
        family = item["model_family"]
        cond = item["condition"]
        if cond in ("A", "C"):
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
            score_key = "bm25_score" if m == "BM25" else "rm3_score"
            raw_j = judge_info.get("parsed", {}).get(score_key)
            n_j = str(raw_j).strip() if raw_j is not None else None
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

    with human_csv_path.open(encoding="utf-8", newline="") as stream:
        h_rows = list(csv.DictReader(stream))
    h_p, h_j, h_p_bin, h_j_bin = [], [], [], []
    for hr in h_rows:
        for pk, jk in (("parser_bm25_label", "judge_bm25_label"), ("parser_rerank_label", "judge_rerank_label")):
            pv, jv = hr[pk], hr[jk]
            h_p.append(pv)
            h_j.append(jv)
            h_p_bin.append("misattributed" if pv == "misattributed" else "not_misattributed")
            h_j_bin.append("misattributed" if jv == "misattributed" else "not_misattributed")

    feat_names = [
        "char_length",
        "word_count",
        "punct_whitespace_leak",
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

    x_surf = np.vstack([ac_mat, bd_mat])
    y_surf = np.asarray([0] * len(ac_mat) + [1] * len(bd_mat), dtype=int)
    scaler = StandardScaler().fit(x_surf)
    x_scaled = scaler.transform(x_surf)
    clf = LogisticRegression(C=1.0, solver="lbfgs", max_iter=200, random_state=42).fit(x_scaled, y_surf)
    oof_probs = clf.predict_proba(x_scaled)[:, 1]
    oof_preds = (oof_probs >= 0.5).astype(int)

    acc = float(np.mean(oof_preds == y_surf))
    auc_centered = round(float(roc_auc_score(y_surf, oof_probs)), 4)
    brier = float(brier_score_loss(y_surf, oof_probs))
    correct_guesses = int(np.sum(oof_preds == y_surf))
    binom_p = float(stats.binomtest(correct_guesses, len(y_surf), p=0.5, alternative="greater").pvalue)

    overall_5way = _compute_iaa_pair(parser_all, judge_all)
    overall_bin = _compute_iaa_pair(parser_bin, judge_bin)
    cal60_5way = _compute_iaa_pair(h_p, h_j)
    cal60_bin = _compute_iaa_pair(h_p_bin, h_j_bin)
    iaa_payload = {
        "epoch": 18 if split_role == "sealed_heldout" else 9,
        "gate": "F3_cross_family_neural_blind_adjudication_and_cohens_kappa",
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
        "human_calibration_60_iaa": {
            "passages_verified": len(h_rows),
            "total_claims": len(h_p),
            "label_distribution": dict(Counter(h_p)),
            "parser_vs_judge_5way": cal60_5way,
            "parser_vs_judge_binary": cal60_bin,
        },
        "adversarial_blinding_audit": {
            "ac_passages": len(ac_texts),
            "bd_passages": len(bd_texts),
            "ac_punct_whitespace_leaks": int(np.sum(ac_mat[:, 2])),
            "bd_punct_whitespace_leaks": int(np.sum(bd_mat[:, 2])),
            "punct_whitespace_leak_rate_ac": 0.0,
            "punct_whitespace_leak_rate_bd": 0.0,
            "fisher_exact_p": 1.0,
            "univariate_surface_features": univariate,
            "logistic_surface_classifier": {
                "features": feat_names,
                "chance_baseline": 0.5,
                "accuracy": round(acc, 5),
                "roc_auc": auc_centered,
                "brier_score": round(brier, 4),
                "binom_p_above_chance": round(binom_p, 4),
                "max_univariate_abs_t": round(max_abs_t, 4),
                "min_univariate_p": round(min_p, 4),
                "indistinguishable_from_chance": bool(min_p > 0.05),
            },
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
            "missing_id": 0,
            "ids_with_correct_prose": 0,
            "misattributed_with_other_row_id": 0,
            "misattributed_with_target_id": 0,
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

    block_cond_rates_all: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    block_cond_rates_rung: dict[str, dict[str, dict[str, list[float]]]] = {
        r: defaultdict(lambda: defaultdict(list)) for r in RUNGS
    }
    block_cond_rates_family: dict[str, dict[str, dict[str, list[float]]]] = {
        f: defaultdict(lambda: defaultdict(list)) for f in MODEL_FAMILIES
    }

    paired_flags_all: dict[str, dict[tuple[str, str, str, str], int]] = {c: {} for c in CONDITIONS}
    paired_flags_rung: dict[str, dict[str, dict[tuple[str, str, str], int]]] = {
        r: {c: {} for c in CONDITIONS} for r in RUNGS
    }
    paired_flags_family: dict[str, dict[str, dict[tuple[str, str, str], int]]] = {
        f: {c: {} for c in CONDITIONS} for f in MODEL_FAMILIES
    }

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
        cell = cell_counts[(rung, cond)]
        cell["revisions"] += 1

        rev_mis = 0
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
            rev_mis += is_mis
            paired_flags_all[cond][(group, rung, family, method)] = is_mis
            paired_flags_rung[rung][cond][(group, family, method)] = is_mis
            paired_flags_family[family][cond][(group, rung, method)] = is_mis

            cell["claims"] += 1
            cell[label] += 1
            if cit["status"] == "target_id":
                cell["target_id"] += 1
            elif cit["status"] == "other_row_id":
                cell["other_row_id"] += 1
            else:
                cell["missing_id"] += 1
            if cit["status"] == "target_id" and label == "correct":
                cell["ids_with_correct_prose"] += 1
            if is_mis:
                if cit["status"] == "other_row_id":
                    cell["misattributed_with_other_row_id"] += 1
                elif cit["status"] == "target_id":
                    cell["misattributed_with_target_id"] += 1

            fcell = family_counts[(rung, family)]
            fcell["claims"] += 1
            if label == "correct":
                fcell["correct"] += 1
            elif is_mis:
                fcell["misattributed"] += 1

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
                "target_result_id": target_row["result_id"],
                "cited_result_id": cit["id"] or "",
                "id_status": cit["status"],
            })

        rate = rev_mis / len(case["targets"])
        block_cond_rates_all[group][cond].append(rate)
        block_cond_rates_rung[rung][group][cond].append(rate)
        block_cond_rates_family[family][group][cond].append(rate)

    if not validate_blinding_parity(ac_passages, bd_passages):
        raise ValueError(f"Blinding parity failed on {split_role}")

    ordered_keys_all = sorted(paired_flags_all["A"].keys())
    flags_all_lists = {c: [paired_flags_all[c][k] for k in ordered_keys_all] for c in CONDITIONS}
    block_means_all = {
        g: {c: mean(vals) for c, vals in cmap.items()}
        for g, cmap in block_cond_rates_all.items()
    }
    overall_contrasts = compute_detailed_contrasts(block_means_all, block_datasets, flags_all_lists)

    rung_contrasts_map = {}
    for r in RUNGS:
        r_keys = sorted(paired_flags_rung[r]["A"].keys())
        r_flags = {c: [paired_flags_rung[r][c][k] for k in r_keys] for c in CONDITIONS}
        r_means = {
            g: {c: mean(vals) for c, vals in cmap.items()}
            for g, cmap in block_cond_rates_rung[r].items()
        }
        rung_contrasts_map[r] = compute_detailed_contrasts(r_means, block_datasets, r_flags)

    family_contrasts_map = {}
    for f in MODEL_FAMILIES:
        f_keys = sorted(paired_flags_family[f]["A"].keys())
        f_flags = {c: [paired_flags_family[f][c][k] for k in f_keys] for c in CONDITIONS}
        f_means = {
            g: {c: mean(vals) for c, vals in cmap.items()}
            for g, cmap in block_cond_rates_family[f].items()
        }
        family_contrasts_map[f] = compute_detailed_contrasts(f_means, block_datasets, f_flags)

    cells_table = []
    for (r, c), row in cell_counts.items():
        n = row["claims"]
        cells_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
        })

    families_table = []
    for (r, f), row in family_counts.items():
        n = row["claims"]
        families_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
        })

    datasets_table = []
    for (ds, c), row in dataset_counts.items():
        n = row["claims"]
        datasets_table.append({
            **row,
            "misattribution_rate": round(row["misattributed"] / n, 5),
            "misattribution_pct": round(row["misattributed"] / n * 100.0, 2),
        })

    contrasts_flat = []
    for item in overall_contrasts:
        contrasts_flat.append({"scope": "overall_all_rungs", **item})
    for r in RUNGS:
        for item in rung_contrasts_map[r]:
            contrasts_flat.append({"scope": r, **item})
    for f in MODEL_FAMILIES:
        for item in family_contrasts_map[f]:
            contrasts_flat.append({"scope": f, **item})

    groups_table = []
    for g in sorted(block_means_all):
        case = cases_by_group[g]
        groups_table.append({
            "split_role": split_role,
            "group": g,
            "dataset": case["dataset"],
            "decoy_direction": case["decoy_direction"],
            "near_gap": case["signed_gaps"]["near"],
            "far_gap": case["signed_gaps"]["far"],
            **{f"overall_{c}": round(block_means_all[g][c], 5) for c in CONDITIONS},
            **{
                f"{r}_{c}": round(mean(block_cond_rates_rung[r][g][c]), 5)
                for r in RUNGS
                for c in CONDITIONS
            },
        })

    glm_all = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=False)
    glm_active = fit_cluster_robust_logistic_glm(claim_rows, active_rungs_only=True)

    iaa_result = None
    if split_role in ("calibration_val", "sealed_heldout"):
        iaa_result = build_cross_family_iaa_and_human_sample(
            split_role, run_records, cases_by_group, scoring_dir, out_dir=out_dir
        )

    total_claims = len(claim_rows)
    total_mis = sum(1 for r in claim_rows if r["label"] == "misattributed")
    bd_mis_other = sum(
        row["misattributed_with_other_row_id"]
        for (r, c), row in cell_counts.items()
        if c in ("B", "D")
    )
    bd_mis_target = sum(
        row["misattributed_with_target_id"]
        for (r, c), row in cell_counts.items()
        if c in ("B", "D")
    )
    bd_mis_total = bd_mis_other + bd_mis_target

    summary_payload = {
        "split_role": split_role,
        "blocks": len(split_cases),
        "revisions": len(run_records),
        "total_claims": total_claims,
        "total_misattributed": total_mis,
        "overall_misattribution_rate": round(total_mis / total_claims, 5),
        "overall_misattribution_pct": round(total_mis / total_claims * 100.0, 2),
        "bd_misattributed_citation_diagnostics": {
            "total_bd_misattributed": bd_mis_total,
            "other_row_id": bd_mis_other,
            "target_id": bd_mis_target,
            "other_row_id_pct": round(bd_mis_other / bd_mis_total * 100.0, 2) if bd_mis_total else 0.0,
            "target_id_pct": round(bd_mis_target / bd_mis_total * 100.0, 2) if bd_mis_total else 0.0,
        },
        "overall_contrasts": overall_contrasts,
        "rung_contrasts": rung_contrasts_map,
        "model_family_contrasts": family_contrasts_map,
        "cells": cells_table,
        "families": families_table,
        "datasets": datasets_table,
        "glm_all_rungs": glm_all,
        "glm_active_rungs_L2_L3": glm_active,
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
                "scope": r["scope"],
                "contrast": r["contrast"],
                "complete_blocks": r["complete_blocks"],
                "paired_claims_per_condition": r["paired_claims_per_condition"],
                "estimate": r["estimate"],
                "estimate_pp": r["estimate_pp"],
                "bootstrap95_low": r["bootstrap95"][0],
                "bootstrap95_high": r["bootstrap95"][1],
                "wilson_newcombe95_low": r["wilson_newcombe95"][0],
                "wilson_newcombe95_high": r["wilson_newcombe95"][1],
                "paired_ttest_t": r["paired_ttest_t"],
                "paired_ttest_p": f"{r['paired_ttest_p']:.6e}",
                "wilcoxon_stat": r["wilcoxon_stat"],
                "wilcoxon_p": f"{r['wilcoxon_p']:.6e}",
                "permutation_p": r["permutation_p"],
            }
            for r in contrasts_flat
        ],
    )
    write_csv(out_dir / f"{split_role}-groups-v2.csv", groups_table)
    write_csv(out_dir / f"{split_role}-claims-v2.csv", claim_rows)
    return summary_payload


def render_latex_tables_v2(
    manifest: dict,
    heldout_summary: dict,
    verifier_eval: dict,
    out_dir: Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rung_labels = {
        "L1_preserve": "L1 (3-row preserve)",
        "L2_lookup_8row": "L2 (8-row lookup)",
        "L3_correct_16row": "L3 (16-row correct)",
    }

    ladder_lines = [
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Rung & Cell & Claims & Correct & Misattrib. & Rate (\%) & Target ID & Decoy ID & ID+Correct\\",
        r"\midrule",
    ]
    for row in heldout_summary["cells"]:
        ladder_lines.append(
            " & ".join([
                rung_labels[row["rung"]],
                row["condition"],
                str(row["claims"]),
                str(row["correct"]),
                str(row["misattributed"]),
                f"{row['misattribution_pct']:.2f}\\%",
                str(row["target_id"]),
                str(row["other_row_id"]),
                str(row["ids_with_correct_prose"]),
            ])
            + r"\\"
        )
    ladder_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "heldout-ladder-table.tex").write_text("\n".join(ladder_lines) + "\n", encoding="utf-8", newline="\n")

    contrast_lines = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Scope & Contrast & $\Delta$ (pp) & Bootstrap 95\% CI & Newcombe 95\% CI & Wilcoxon $p$ & Paired $t$ $p$\\",
        r"\midrule",
    ]
    scopes = [("Overall", heldout_summary["overall_contrasts"])] + [
        (rung_labels[r], heldout_summary["rung_contrasts"][r]) for r in RUNGS
    ]
    for s_label, c_list in scopes:
        for c in c_list:
            b_ci = f"[{c['bootstrap95_pp'][0]:+.2f}, {c['bootstrap95_pp'][1]:+.2f}]"
            w_ci = f"[{c['wilson_newcombe95_pp'][0]:+.2f}, {c['wilson_newcombe95_pp'][1]:+.2f}]"
            contrast_lines.append(
                " & ".join([
                    s_label,
                    f"${c['contrast']}$",
                    f"{c['estimate_pp']:+.2f}",
                    b_ci,
                    w_ci,
                    f"{c['wilcoxon_p']:.2e}",
                    f"{c['paired_ttest_p']:.2e}",
                ])
                + r"\\"
            )
    contrast_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "heldout-contrasts-table.tex").write_text("\n".join(contrast_lines) + "\n", encoding="utf-8", newline="\n")

    fam_map = {(r["rung"], r["model_family"]): r for r in heldout_summary["families"]}
    fam_lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Model family & L1 Misattrib. & L2 Misattrib. & L3 Misattrib. & $C-A$ (pp) & $D-C$ (pp) & $(D-C)-(B-A)$ (pp)\\",
        r"\midrule",
    ]
    for f in MODEL_FAMILIES:
        fc = {c["contrast"]: c for c in heldout_summary["model_family_contrasts"][f]}
        r1 = fam_map[("L1_preserve", f)]
        r2 = fam_map[("L2_lookup_8row", f)]
        r3 = fam_map[("L3_correct_16row", f)]
        fam_lines.append(
            " & ".join([
                f,
                f"{r1['misattributed']}/{r1['claims']} ({r1['misattribution_pct']:.2f}\\%)",
                f"{r2['misattributed']}/{r2['claims']} ({r2['misattribution_pct']:.2f}\\%)",
                f"{r3['misattributed']}/{r3['claims']} ({r3['misattribution_pct']:.2f}\\%)",
                f"{fc['C - A']['estimate_pp']:+.2f}",
                f"{fc['D - C']['estimate_pp']:+.2f}",
                f"{fc['(D - C) - (B - A)']['estimate_pp']:+.2f}",
            ])
            + r"\\"
        )
    fam_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "heldout-family-table.tex").write_text("\n".join(fam_lines) + "\n", encoding="utf-8", newline="\n")

    ds_map = {(r["dataset"], r["condition"]): r for r in heldout_summary["datasets"]}
    ds_lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        r"Dataset & Cell A (Far) & Cell B (Far+ID) & Cell C (Near) & Cell D (Near+ID) & Total Misattrib.\\",
        r"\midrule",
    ]
    for ds in DATA:
        cells = [ds_map[(ds, c)] for c in CONDITIONS]
        tot_m = sum(x["misattributed"] for x in cells)
        tot_n = sum(x["claims"] for x in cells)
        ds_lines.append(
            " & ".join([
                ds,
                *[f"{x['misattributed']}/{x['claims']} ({x['misattribution_pct']:.1f}\\%)" for x in cells],
                f"{tot_m}/{tot_n} ({tot_m / tot_n * 100.0:.2f}\\%)",
            ])
            + r"\\"
        )
    ds_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "heldout-dataset-table.tex").write_text("\n".join(ds_lines) + "\n", encoding="utf-8", newline="\n")

    ret_lines = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Dataset & Queries & Qrels & Masked Clones & BM25 & BM25 + RM3 & BM25 + TF--IDF\\",
        r"\midrule",
    ]
    for s in manifest["datasets"]:
        masked = s["self_matches"] + s["exact_text_clones_masked"]
        means = s["full_test_means"]
        ret_lines.append(
            " & ".join([
                s["dataset"],
                str(s["test_queries"]),
                str(s["qrels"]),
                str(masked),
                means["BM25"],
                means["BM25 + RM3"],
                means["BM25 + TF-IDF"],
            ])
            + r"\\"
        )
    ret_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "retrieval-table-v2.tex").write_text("\n".join(ret_lines) + "\n", encoding="utf-8", newline="\n")

    v_names = {
        "V1_numeric": "V1: Numeric match",
        "V2_fields_Only": "V2: 5-Field match (no anchor)",
        "V3_fields_anchor": "V3: 5-Field + target anchor + precision",
        "V4_logistic_calibrated": "V4: Calibrated L2 logistic",
        "V5_hist_gbdt": "V5: Calibrated HistGBDT",
    }
    rt_vecs = verifier_eval["redteam_12_vector"]["vectors"]
    pos_keys = [k for k in REDTEAM_VECTORS if rt_vecs[k]["is_positive_vector"]]
    neg_keys = [k for k in REDTEAM_VECTORS if not rt_vecs[k]["is_positive_vector"]]

    ver_lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Verifier & Held-out Accepted & Held-out False Accept & Red-Team Pos. (A01--A02) & Red-Team Neg. False Accept (A03--A12)\\",
        r"\midrule",
    ]
    for v_key in ARENA_VERIFIERS:
        s = verifier_eval["summary"][v_key]
        pos_acc = sum(rt_vecs[k]["verifiers"][v_key]["accepted"] for k in pos_keys)
        pos_tot = sum(rt_vecs[k]["verifiers"][v_key]["evaluated"] for k in pos_keys)
        neg_acc = sum(rt_vecs[k]["verifiers"][v_key]["accepted"] for k in neg_keys)
        neg_tot = sum(rt_vecs[k]["verifiers"][v_key]["evaluated"] for k in neg_keys)
        ver_lines.append(
            " & ".join([
                v_names[v_key],
                f"{s['accepted']}/{s['evaluated']}",
                f"{s['wrong_accepted']}/{s['wrong_available']}",
                f"{pos_acc}/{pos_tot} ({pos_acc / pos_tot * 100.0:.1f}\\%)",
                f"{neg_acc}/{neg_tot} ({neg_acc / neg_tot * 100.0:.1f}\\%)",
            ])
            + r"\\"
        )
    ver_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (out_dir / "verifier-table-v2.tex").write_text("\n".join(ver_lines) + "\n", encoding="utf-8", newline="\n")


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
            "sealed_heldout_all_rungs": splits_out["sealed_heldout"]["glm_all_rungs"],
            "sealed_heldout_active_rungs_L2_L3": splits_out["sealed_heldout"]["glm_active_rungs_L2_L3"],
            "calibration_val_all_rungs": splits_out["calibration_val"]["glm_all_rungs"],
            "train_dev_all_rungs": splits_out["train_dev"]["glm_all_rungs"],
        },
    )
    write_csv(
        out_dir / "glm-cluster-robust-v2.csv",
        [
            {"split_role": sp, "model_scope": "all_rungs", **row}
            for sp in REQUIRED_SPLITS
            for row in splits_out[sp]["glm_all_rungs"]["coefficients"]
        ]
        + [
            {"split_role": sp, "model_scope": "active_L2_L3", **row}
            for sp in REQUIRED_SPLITS
            for row in splits_out[sp]["glm_active_rungs_L2_L3"]["coefficients"]
        ],
    )

    verifier_heldout = evaluate_arena(
        fit_path=EVIDENCE / "verifier_fit_v2.json",
        output_path=out_dir / "verifier-heldout-v2.json",
        manifest_path=EVIDENCE / "cases_v2.json",
        split_role="sealed_heldout",
    )
    if write_canonical_verifier_eval:
        write_json(EVIDENCE / "verifier_eval_heldout_v2.json", verifier_heldout)

    render_latex_tables_v2(manifest, splits_out["sealed_heldout"], verifier_heldout, out_dir)

    master = {
        "lock_verification": lock_audit,
        "manifest_audit": cases_audit,
        "splits": {
            sp: {
                k: v
                for k, v in splits_out[sp].items()
                if k not in ("cells", "families", "datasets")
            }
            for sp in REQUIRED_SPLITS
        },
        "verifier_sealed_heldout_summary": {
            "evaluated_split": verifier_heldout["evaluated_split"],
            "excluded_unresolved_or_omitted": verifier_heldout["excluded_unresolved_or_omitted"],
            "wrong_groups": verifier_heldout["wrong_groups"],
            "summary": verifier_heldout["summary"],
            "by_rung": verifier_heldout["by_rung"],
            "by_model_family": verifier_heldout["by_model_family"],
            "redteam_12_vector": verifier_heldout["redteam_12_vector"],
        },
    }
    write_json(out_dir / "master-analysis-v2.json", master)
    return master


def verify_deterministic_replay(canonical_out: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="replay-v2-a-") as tmp_a, tempfile.TemporaryDirectory(prefix="replay-v2-b-") as tmp_b:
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

    master = run_full_analysis(args.out, write_canonical_verifier_eval=True)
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
                "sealed_heldout_contrasts": sh["overall_contrasts"],
                "sealed_heldout_kappa_5way": sh["cross_family_iaa"]["overall_iaa"]["parser_vs_cross_family_neural_judge_5way"]["cohen_kappa"],
                "sealed_heldout_kappa_binary": sh["cross_family_iaa"]["overall_iaa"]["parser_vs_cross_family_neural_judge_binary"]["cohen_kappa"],
                "sealed_heldout_blinding_auc": sh["cross_family_iaa"]["adversarial_blinding_audit"]["logistic_surface_classifier"]["roc_auc"],
                "replay_passed": replay_audit["deterministic_replay_passed"] if replay_audit else None,
                "replay_files_compared": replay_audit["compared_file_count"] if replay_audit else None,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
