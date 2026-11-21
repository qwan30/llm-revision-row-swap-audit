from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize, stats

from models_adapter import MODEL_FAMILIES
from run import EVIDENCE, HERE, write_json


def fit_cluster_glm_real_families(claim_rows: list[dict], active_rungs_only: bool = False) -> dict:
    rows = [r for r in claim_rows if (not active_rungs_only or r["rung"] != "L1_preserve")]
    y = np.asarray([1.0 if r["label"] == "misattributed" else 0.0 for r in rows], dtype=float)
    groups = [r["group"] for r in rows]
    unique_groups = sorted(set(groups))
    base_fam = MODEL_FAMILIES[0]
    other_fams = MODEL_FAMILIES[1:]

    if active_rungs_only:
        feature_names = [
            "intercept",
            "near_proximity",
            "id_citation",
            "near_x_id_interaction",
            "rung_L3_vs_L2",
            *(f"family_{f}_vs_{base_fam}" for f in other_fams),
        ]
    else:
        feature_names = [
            "intercept",
            "near_proximity",
            "id_citation",
            "near_x_id_interaction",
            "rung_L2_vs_L1",
            "rung_L3_vs_L1",
            *(f"family_{f}_vs_{base_fam}" for f in other_fams),
        ]

    x_list = []
    for r in rows:
        near = 1.0 if r["condition"] in ("C", "D") else 0.0
        cit = 1.0 if r["condition"] in ("B", "D") else 0.0
        inter = near * cit
        fam_dummies = [1.0 if r["model_family"] == f else 0.0 for f in other_fams]
        if active_rungs_only:
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            x_list.append([1.0, near, cit, inter, r_l3, *fam_dummies])
        else:
            r_l2 = 1.0 if r["rung"] == "L2_lookup_8row" else 0.0
            r_l3 = 1.0 if r["rung"] == "L3_correct_16row" else 0.0
            x_list.append([1.0, near, cit, inter, r_l2, r_l3, *fam_dummies])

    x_mat = np.asarray(x_list, dtype=float)
    n_obs, n_params = x_mat.shape
    l2_pen = 1e-4

    def neg_log_lik(beta: np.ndarray) -> float:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        ll = np.sum(y * logits - np.logaddexp(0.0, logits))
        return float(-ll + 0.5 * l2_pen * float(np.sum(beta[1:] ** 2)))

    def grad_neg_log_lik(beta: np.ndarray) -> np.ndarray:
        logits = np.clip(x_mat @ beta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        grad = -(x_mat.T @ (y - probs))
        reg = np.zeros_like(beta)
        reg[1:] = l2_pen * beta[1:]
        return grad + reg

    opt = optimize.minimize(
        neg_log_lik,
        np.zeros(n_params, dtype=float),
        jac=grad_neg_log_lik,
        method="BFGS",
        options={"gtol": 1e-8, "maxiter": 500},
    )
    beta_hat = opt.x
    logits = np.clip(x_mat @ beta_hat, -30.0, 30.0)
    probs = 1.0 / (1.0 + np.exp(-logits))
    hess = (x_mat.T * (probs * (1.0 - probs))) @ x_mat
    reg_mat = np.eye(n_params) * l2_pen
    reg_mat[0, 0] = 0.0
    bread = np.linalg.inv(hess + reg_mat)

    meat = np.zeros((n_params, n_params), dtype=float)
    n_clusters = len(unique_groups)
    for g in unique_groups:
        idx = [i for i, grp in enumerate(groups) if grp == g]
        score_g = x_mat[idx].T @ (y[idx] - probs[idx])
        meat += np.outer(score_g, score_g)

    dfc = (n_clusters / max(1, n_clusters - 1)) * ((n_obs - 1) / max(1, n_obs - n_params))
    cov = dfc * (bread @ meat @ bread)
    ses = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    z95 = 1.959963984540054

    coef_rows = []
    for name, b_val, se_val in zip(feature_names, beta_hat.tolist(), ses.tolist()):
        z_val = b_val / se_val if se_val > 0 else 0.0
        p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(z_val))))
        ci_low = b_val - z95 * se_val
        ci_high = b_val + z95 * se_val
        coef_rows.append({
            "parameter": name,
            "beta": round(b_val, 5),
            "robust_se": round(se_val, 5),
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
        "reference_family": base_fam,
        "n_claims": n_obs,
        "n_clusters": n_clusters,
        "events_misattributed": int(np.sum(y)),
        "converged": bool(opt.success or np.linalg.norm(grad_neg_log_lik(beta_hat)) < 1e-4),
        "coefficients": coef_rows,
    }


def main() -> None:
    tables_dir = HERE / "tables_v2"
    out = {}
    for sp in ("train_dev", "calibration_val", "sealed_heldout"):
        runs = json.loads((EVIDENCE / f"runs_v2/{sp}/runs.json").read_text(encoding="utf-8"))["runs"]
        rows = [
            {
                "group": r["group"],
                "rung": r["rung"],
                "condition": r["condition"],
                "model_family": r["model_family"],
                "label": lbl,
            }
            for r in runs
            for lbl in r["labels"].values()
        ]
        out[f"{sp}_all_rungs"] = fit_cluster_glm_real_families(rows, active_rungs_only=False)
        out[f"{sp}_active_L2_L3"] = fit_cluster_glm_real_families(rows, active_rungs_only=True)
    write_json(tables_dir / "glm-cluster-robust-real-families.json", out)
    print(json.dumps(out["sealed_heldout_all_rungs"], indent=2))


if __name__ == "__main__":
    main()
