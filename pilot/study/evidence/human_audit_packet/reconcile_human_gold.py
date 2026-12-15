from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

from scipy import stats
from sklearn.metrics import cohen_kappa_score


def compute_stratified_ht_ratio(
    units: list[dict],
    num_ind: dict[str, int],
    den_ind: dict[str, int],
) -> dict:
    by_cell: dict[str, list[dict]] = defaultdict(list)
    for u in units:
        by_cell[str(u["cell_id"])].append(u)

    w_num = math.fsum(float(u["ht_weight_w_c"]) * num_ind[u["blind_id"]] for u in units)
    w_den = math.fsum(float(u["ht_weight_w_c"]) * den_ind[u["blind_id"]] for u in units)
    if w_den <= 1e-12:
        return {"rate_pct": 0.0, "se_pct": 0.0, "ci95_pct": [0.0, 0.0], "design_df": 0}

    ratio = w_num / w_den
    var_total = 0.0
    design_df = 0
    for cid, c_units in sorted(by_cell.items()):
        n_c = len(c_units)
        n_pop_c = float(c_units[0]["population_N_c"])
        fpc_c = max(0.0, 1.0 - (n_c / n_pop_c)) if n_pop_c > 0 else 0.0
        if n_c <= 1 or fpc_c <= 1e-12:
            continue
        design_df += n_c - 1
        z_vals = [
            (num_ind[u["blind_id"]] - ratio * den_ind[u["blind_id"]]) / w_den
            for u in c_units
        ]
        mean_z = math.fsum(z_vals) / n_c
        s2_z = math.fsum((z - mean_z) ** 2 for z in z_vals) / (n_c - 1.0)
        var_total += (n_pop_c * n_pop_c) * fpc_c * (s2_z / n_c)

    se_pct = math.sqrt(max(0.0, var_total)) * 100.0
    rate_pct = ratio * 100.0
    df_eff = max(1, design_df)
    t_crit = float(stats.t.ppf(0.975, df=df_eff)) if design_df > 0 else 1.959964
    return {
        "rate_pct": round(rate_pct, 2),
        "se_pct": round(se_pct, 2),
        "ci95_pct": [round(max(0.0, rate_pct - t_crit * se_pct), 2), round(min(100.0, rate_pct + t_crit * se_pct), 2)],
        "design_df": design_df,
    }


def evaluate_verifier_ht(
    units: list[dict],
    gold_map: dict[str, bool],
    accept_map: dict[str, bool],
) -> dict:
    flawed_ind = {u["blind_id"]: int(not gold_map[u["blind_id"]]) for u in units}
    clean_ind = {u["blind_id"]: int(gold_map[u["blind_id"]]) for u in units}
    fa_ind = {u["blind_id"]: int((not gold_map[u["blind_id"]]) and accept_map[u["blind_id"]]) for u in units}
    fr_ind = {u["blind_id"]: int(gold_map[u["blind_id"]] and (not accept_map[u["blind_id"]])) for u in units}

    far_res = compute_stratified_ht_ratio(units, fa_ind, flawed_ind)
    frr_res = compute_stratified_ht_ratio(units, fr_ind, clean_ind)
    return {
        "ht_far_pct": far_res["rate_pct"],
        "ht_far_se_fpc_pct": far_res["se_pct"],
        "ht_far_ci95_fpc_pct": far_res["ci95_pct"],
        "ht_frr_pct": frr_res["rate_pct"],
        "ht_frr_se_fpc_pct": frr_res["se_pct"],
        "ht_frr_ci95_fpc_pct": frr_res["ci95_pct"],
        "design_df": far_res["design_df"],
    }


def kap_safe(a: list[int], b: list[int]) -> float:
    if len(set(a) | set(b)) <= 1:
        return 1.0 if a == b else 0.0
    return round(float(cohen_kappa_score(a, b)), 4)


def main() -> None:
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Reconcile blind two-annotator human replication sheets with stratified HT FAR/FRR and FPC.")
    p.add_argument("--a1", type=Path, required=True)
    p.add_argument("--a2", type=Path, required=True)
    p.add_argument("--adjudicated", type=Path, required=False)
    p.add_argument("--manifest", type=Path, default=here / "sampling_manifest_blind.json")
    p.add_argument("--cohort", choices=("study3", "study1", "study2c"), default="study3")
    p.add_argument("--unblinding-key", type=Path, default=here.parent / "gold_v5" / "human_packet_unblinding_key_v5.json")
    p.add_argument("--verifier-decisions", type=Path, required=False)
    p.add_argument("--out", type=Path, default=here / "human_gold_reconciled.json")
    args = p.parse_args()

    m_all = json.loads(args.manifest.read_text(encoding="utf-8"))
    m = m_all["cohorts"][args.cohort] if "cohorts" in m_all else m_all

    with args.a1.open("r", encoding="utf-8") as f1:
        dr1 = csv.DictReader(f1)
        if dr1.fieldnames and "source_table_rows" not in dr1.fieldnames and "source_table_16rows" not in dr1.fieldnames:
            raise ValueError("Expected source_table_rows or source_table_16rows column in annotator sheet")
        r1 = {r["blind_id"]: r for r in dr1}
    with args.a2.open("r", encoding="utf-8") as f2:
        dr2 = csv.DictReader(f2)
        if dr2.fieldnames and "source_table_rows" not in dr2.fieldnames and "source_table_16rows" not in dr2.fieldnames:
            raise ValueError("Expected source_table_rows or source_table_16rows column in annotator sheet")
        r2 = {r["blind_id"]: r for r in dr2}
    adj = {}
    if args.adjudicated and args.adjudicated.is_file():
        with args.adjudicated.open("r", encoding="utf-8") as fa:
            adj = {r["blind_id"]: r for r in csv.DictReader(fa)}

    units = sorted(m["sampled_units"], key=lambda x: x["blind_id"])
    ids = [u["blind_id"] for u in units]
    y1 = [int(r1[i]["factual_full_passage_valid"]) for i in ids]
    y2 = [int(r2[i]["factual_full_passage_valid"]) for i in ids]
    s1 = [int(r1[i]["strict_target_only_valid"]) for i in ids]
    s2 = [int(r2[i]["strict_target_only_valid"]) for i in ids]

    disagreements = [i for idx, i in enumerate(ids) if y1[idx] != y2[idx] or s1[idx] != s2[idx]]
    if disagreements and not adj:
        raise RuntimeError(f"Unadjudicated disagreements ({len(disagreements)}): provide --adjudicated CSV")

    gold_factual: dict[str, bool] = {}
    gold_strict: dict[str, bool] = {}
    for i in ids:
        src = adj[i] if i in disagreements else r1[i]
        gold_factual[i] = bool(int(src["factual_full_passage_valid"]))
        gold_strict[i] = bool(int(src["strict_target_only_valid"]))

    w_clean = math.fsum(float(u["ht_weight_w_c"]) for u in units if gold_factual[u["blind_id"]])
    w_flawed = math.fsum(float(u["ht_weight_w_c"]) for u in units if not gold_factual[u["blind_id"]])

    verifier_ht: dict[str, dict] = {}
    if args.verifier_decisions and args.verifier_decisions.is_file():
        v_raw = json.loads(args.verifier_decisions.read_text(encoding="utf-8"))
        for v_name, v_map in sorted(v_raw.items()):
            if all(i in v_map for i in ids):
                verifier_ht[v_name] = {
                    "factual_gold": evaluate_verifier_ht(units, gold_factual, {i: bool(v_map[i]) for i in ids}),
                    "strict_gold": evaluate_verifier_ht(units, gold_strict, {i: bool(v_map[i]) for i in ids}),
                }
    elif args.unblinding_key and args.unblinding_key.is_file():
        ukey = json.loads(args.unblinding_key.read_text(encoding="utf-8"))
        c_key = ukey.get("cohorts", {}).get(args.cohort, {})
        gate_maps = c_key.get("precomputed_verifier_decisions_by_blind_id", {})
        for v_name, v_map in sorted(gate_maps.items()):
            if all(i in v_map for i in ids):
                verifier_ht[v_name] = {
                    "factual_gold": evaluate_verifier_ht(units, gold_factual, {i: bool(v_map[i]) for i in ids}),
                    "strict_gold": evaluate_verifier_ht(units, gold_strict, {i: bool(v_map[i]) for i in ids}),
                }

    out = {
        "provenance": "independent_blind_dual_human_replication",
        "cohort": args.cohort,
        "n_sampled": len(ids),
        "target_population_N": m["target_population_N"],
        "fpc_applied": True,
        "ht_estimated_clean_N": round(w_clean, 2),
        "ht_estimated_flawed_N": round(w_flawed, 2),
        "raw_agreement_factual_pct": round(sum(a == b for a, b in zip(y1, y2)) / len(ids) * 100.0, 2),
        "cohen_kappa_factual": kap_safe(y1, y2),
        "raw_agreement_strict_pct": round(sum(a == b for a, b in zip(s1, s2)) / len(ids) * 100.0, 2),
        "cohen_kappa_strict": kap_safe(s1, s2),
        "disagreement_count": len(disagreements),
        "disagreement_ids": disagreements,
        "stratified_horvitz_thompson_verifier_arena": verifier_ht,
        "gold_factual_labels": gold_factual,
        "gold_strict_labels": gold_strict,
    }
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_labels")}, indent=2))


if __name__ == "__main__":
    main()
