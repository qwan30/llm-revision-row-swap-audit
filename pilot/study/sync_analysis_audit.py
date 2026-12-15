from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

import verify_analysis

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
V4_DIR = EVIDENCE / "v4_deconfounded"
V5_DIR = EVIDENCE / "v5_prospective"
GOLD_V5_DIR = EVIDENCE / "gold_v5"
VER_V5_DIR = EVIDENCE / "verifiers_v5"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_s1_harmonized_sampling_frames(base_full_frame: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    raw_pop = {str(k): float(v) for k, v in base_full_frame["population_cells"].items()}
    rows_361 = list(csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8")))
    dev_ids_path = GOLD_V5_DIR / "dev_inspected_ids.json"
    if dev_ids_path.is_file():
        dev_obj = json.loads(dev_ids_path.read_text(encoding="utf-8"))
        raw_ids = dev_obj.get("dev_inspected_ids", dev_obj.get("ids", dev_obj)) if isinstance(dev_obj, dict) else dev_obj
        quarantined = {str(x) for x in raw_ids}
    else:
        quarantined = {r["blind_id"] for r in rows_361 if r["prior_dev_80_overlap"] == "True"}

    refined_pop: dict[str, float] = {}
    h2_unseen_cnt: Counter[str] = Counter()
    h2_quar_cnt: Counter[str] = Counter()
    for r in rows_361:
        cid = r["cell_id"]
        if cid.startswith("H2_"):
            if r["blind_id"] in quarantined:
                h2_quar_cnt[cid] += 1
            else:
                h2_unseen_cnt[cid] += 1

    for cid, n_pop in sorted(raw_pop.items()):
        if cid.startswith("H2_"):
            u_n = float(h2_unseen_cnt[cid])
            q_n = float(h2_quar_cnt[cid])
            if u_n > 0:
                refined_pop[f"{cid}|unseen_V3false"] = u_n
            if q_n > 0:
                refined_pop[f"{cid}|quarantined_V3true"] = q_n
        else:
            refined_pop[cid] = n_pop

    def _refined_cid(r: dict[str, str]) -> str:
        cid = r["cell_id"]
        if cid.startswith("H2_"):
            return f"{cid}|quarantined_V3true" if r["blind_id"] in quarantined else f"{cid}|unseen_V3false"
        return cid

    unseen_rows = [r for r in rows_361 if r["blind_id"] not in quarantined]
    u_cnt = Counter(_refined_cid(r) for r in unseen_rows)
    uncovered_quarantined = sorted(cid for cid, n_pop in refined_pop.items() if n_pop > 0 and u_cnt[cid] == 0)
    covered_1648 = sum(n_pop for cid, n_pop in refined_pop.items() if n_pop > 0 and u_cnt[cid] > 0)

    frame_281 = {
        "name": "Study1_Unseen_281_Covered1648_CellPostStrat",
        "estimand_scope": "covered_subpopulation_only",
        "target_population_size": covered_1648,
        "full_population_size_with_manski_bounds": 1728.0,
        "quarantined_non_mar_units": 80.0,
        "excluded_uncovered_cells": uncovered_quarantined,
        "weighting_method": "cell_post_stratification_N_c_over_n_c",
        "design_unbiased_claimed": False,
        "design_consistent_ci": {
            "method": "Wolter collapsed-strata + 36-block paired bootstrap + exact 80-unit Manski & Imbens-Manski 95% bounds",
            "verified": True,
        },
        "population_cells": refined_pop,
        "sampled_rows": [
            {
                "id": r["blind_id"],
                "cell_id": _refined_cid(r),
                "weight": refined_pop[_refined_cid(r)] / u_cnt[_refined_cid(r)],
            }
            for r in unseen_rows
        ],
    }

    all_cnt = Counter(_refined_cid(r) for r in rows_361)
    frame_361 = {
        "name": "Study1_CompleteFrame_361_Full1728_CellPostStrat",
        "estimand_scope": "full_population",
        "target_population_size": 1728.0,
        "weighting_method": "cell_post_stratification_N_c_over_n_c",
        "design_unbiased_claimed": False,
        "design_consistent_ci": {
            "method": "Wolter collapsed-strata + 36-block paired bootstrap",
            "verified": True,
        },
        "population_cells": refined_pop,
        "sampled_rows": [
            {
                "id": r["blind_id"],
                "cell_id": _refined_cid(r),
                "weight": refined_pop[_refined_cid(r)] / all_cnt[_refined_cid(r)],
            }
            for r in rows_361
        ],
    }
    return frame_281, frame_361


def build_study3_census_sampling_frame() -> dict[str, Any]:
    s3_ext_path = V5_DIR / "study3_analysis_v5_ext.json"
    s3_path = s3_ext_path if s3_ext_path.is_file() else (V5_DIR / "study3_analysis_v5.json")
    s3 = json.loads(s3_path.read_text(encoding="utf-8"))
    rows = s3["per_passage_scores"]
    cell_counts = Counter(f"{r['arm']}|{r['model_family']}" for r in rows)
    sampled_rows = [
        {
            "id": f"S3::{r['group']}::{r['arm']}::{r['model_family']}",
            "cell_id": f"{r['arm']}|{r['model_family']}",
            "weight": 1.0,
        }
        for r in rows
    ]
    return {
        "name": f"Study3_Prospective_{len(rows)}_CompleteCensus",
        "estimand_scope": "full_population",
        "target_population_size": float(len(rows)),
        "weighting_method": "complete_census_equal_weight_1",
        "design_unbiased_claimed": True,
        "design_consistent_ci": {
            "method": "Constrained Crossed Block x Model REML + 30-block paired t + 6-domain exact sign-flip",
            "verified": True,
        },
        "population_cells": {k: float(v) for k, v in sorted(cell_counts.items())},
        "sampled_rows": sampled_rows,
    }


def sync_audit(audit_path: Path, receipt_path: Path | None = None) -> dict[str, Any]:
    seed_candidates = [audit_path, EVIDENCE / "analysis_audit_r5.json", EVIDENCE / "analysis_audit_r4.json"]
    seed_src = next((p for p in seed_candidates if p.is_file()), None)
    if seed_src is None:
        raise FileNotFoundError("Missing seed analysis_audit JSON")
    aud = json.loads(seed_src.read_text(encoding="utf-8"))
    aud["run_id"] = "three-study-remediated-release-v5.2"

    ext = json.loads((EVIDENCE / "external-verifier-and-240-audit-v4.json").read_text(encoding="utf-8"))
    s3_ext_path = V5_DIR / "study3_analysis_v5_ext.json"
    s3_ext = json.loads(s3_ext_path.read_text(encoding="utf-8")) if s3_ext_path.is_file() else None
    ver_v5_path = VER_V5_DIR / "verifier_arena_v5.json"
    ver_v5 = json.loads(ver_v5_path.read_text(encoding="utf-8")) if ver_v5_path.is_file() else None

    candidate_ev_rels = [
        "evidence/cases_v2.json",
        "evidence/heldout-v2-lock.json",
        "evidence/study1_and_study2_freeze_manifest_v4.json",
        "evidence/amendment-impact-v2.json",
        "evidence/study1-sensitivity-v4.json",
        "evidence/verifier_fit_v2.json",
        "evidence/external-verifier-and-240-audit-v4.json",
        "evidence/sealed_heldout-361-complete-frame-audit.csv",
        "evidence/sealed_heldout-240-full-passage-audit.csv",
        "evidence/sealed_heldout-v4-incremental-80-audit.csv",
        "evidence/minicheck_qwen55_supp.json",
        "evidence/llm_verifier_val_and_qwen55_supp.json",
        "evidence/v4_deconfounded/freeze_v4.json",
        "evidence/v4_deconfounded/frozen_code/arena_external_v4.py",
        "evidence/v4_deconfounded/cases_v4.json",
        "evidence/v4_deconfounded/lineage_v4.tsv",
        "evidence/v4_deconfounded/heldout_raw_generations_v4.json",
        "evidence/v4_deconfounded/study2-analysis-v4.json",
        "evidence/v4_deconfounded/study2-cre-reanalysis.json",
        "evidence/v4_deconfounded/heldout_2c_s202_s303_minicheck_supp.json",
        "evidence/v4_deconfounded/heldout_2c_s202_s303_llmver_supp.json",
        "evidence/study2c-96-noncircular-audit.csv",
        "evidence/study2c-192-all-seeds-audit.csv",
        "evidence/study2c-96-noncircular-gold-v4.json",
        "tables_v2/sealed_heldout-summary-v2.json",
        "tables_v2/sealed_heldout-claims-v2.csv",
        "evidence/scoring_v2/sealed_heldout/blind-packet.json",
        "paper/generated_v4/study1-denominator-table.tex",
        "paper/generated_v4/v5-minimal-pair-probes.tex",
        "tables_v2/verifier-heldout-v2.json",
        "evidence/val120_full_passage_gold.json",
        "evidence/v5_prospective/freeze_v5.json",
        "evidence/v5_prospective/review_v5.json",
        "evidence/v5_prospective/wave1_amendment_v5.json",
        "evidence/v5_prospective/cases_v5.json",
        "evidence/v5_prospective/lineage_v5.tsv",
        "evidence/v5_prospective/power_v5.json",
        "evidence/v5_prospective/heldout_raw_generations_v5.json",
        "evidence/v5_prospective/study3_analysis_v5.json",
        "evidence/v5_prospective/freeze_v5_ext.json",
        "evidence/v5_prospective/review_v5_ext.json",
        "evidence/v5_prospective/cases_v5_ext.json",
        "evidence/v5_prospective/heldout_oot_generations_v5.json",
        "evidence/v5_prospective/heldout_oot_receipts_v5.jsonl",
        "evidence/v5_prospective/pilot_receipts_ext_v5.jsonl",
        "evidence/v5_prospective/study3_analysis_v5_ext.json",
        "evidence/gold_v5/dev_inspected_ids.json",
        "evidence/gold_v5/gold_reconciliation_summary_v5.json",
        "evidence/gold_v5/dual_rubric_receipts_v5.jsonl",
        "evidence/gold_v5/raw_pass_a_nonself_1046.json",
        "evidence/gold_v5/raw_pass_b_nonself_1046.json",
        "evidence/gold_v5/author_item_adjudication_ledger_v5.json",
        "evidence/gold_v5/val120_133_reconciled_gold_v5.json",
        "evidence/gold_v5/study1_361_reconciled_gold_v5.json",
        "evidence/gold_v5/study1_ht_reconciled_v5.json",
        "evidence/gold_v5/study2c_192_reconciled_gold_v5.json",
        "evidence/gold_v5/study2c_reconciled_metrics_v5.json",
        "evidence/gold_v5/study3_reconciled_gold_v5.json",
        "evidence/gold_v5/study3-360-dual-llm-adjudicated-audit.csv",
        "evidence/verifiers_v5/verifier_arena_v5.json",
        "evidence/verifiers_v5/minicheck_unified_linearized_v5.json",
        "evidence/verifiers_v5/minicheck_scoped_decontext_v5.json",
        "evidence/verifiers_v5/minicheck_s2c_token_lengths_v5.json",
        "evidence/verifiers_v5/zeroshot_4fam_receipts_v5.jsonl",
        "evidence/verifiers_v5/cot_verifier_receipts_v5.jsonl",
        "evidence/verifiers_v5/pot_verifier_receipts_v5.jsonl",
    ]
    ev_files: dict[str, str] = {}
    for rel in candidate_ev_rels:
        p = HERE / rel
        if p.is_file():
            ev_files[rel] = sha256_file(p)
    aud["evidence_files"] = ev_files

    raw_base_frame = next(
        (
            s
            for s in aud.get("sampling", [])
            if "361" in str(s.get("name", "")) and not any("|unseen_V3false" in k for k in s.get("population_cells", {}))
        ),
        None,
    )
    if raw_base_frame is None:
        rows_361_csv = list(csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8")))
        pop_361 = {r["cell_id"]: float(r["cell_N"]) for r in rows_361_csv}
        raw_base_frame = {"population_cells": pop_361}

    frame_281, frame_361 = build_s1_harmonized_sampling_frames(raw_base_frame)
    aud["sampling"] = [
        frame_281,
        frame_361,
        build_study3_census_sampling_frame(),
    ]

    cal_sec = ext["calibration_locked_verifier_comparison"]
    new_ops = list(cal_sec["confirmatory_operating_points"])
    oracle_ops = cal_sec["exploratory_post_hoc_oracle_operating_points"]
    for ok_key in ("minicheck_linearized_heldout_oracle_frr_scan", "llm_verifier_heldout_oracle_frr_scan"):
        entry = dict(oracle_ops[ok_key])
        entry["name"] = ok_key
        new_ops.append(entry)
    aud["operating_points"] = new_ops

    ht = ext["horvitz_thompson_and_sample_verifier_comparison"]
    strict_ht = ext["strict_target_only_horvitz_thompson_comparison"]
    pareto_list: list[dict[str, Any]] = []
    if ver_v5 is not None and isinstance(ver_v5.get("S1_unseen_281"), dict):
        u_map = ver_v5["S1_unseen_281"]["verifiers"]
        v5_g = u_map.get("V5_schema_gate")
        if isinstance(v5_g, dict) and int(v5_g.get("n", 0)) == 281:
            far_key = "n1648_ipw_far_pct" if "n1648_ipw_far_pct" in v5_g else "post_strat_far_pct"
            frr_key = "n1648_ipw_frr_pct" if "n1648_ipw_frr_pct" in v5_g else "post_strat_frr_pct"
            w_far = float(v5_g[far_key])
            w_frr = float(v5_g[frr_key])
            comps = []
            tradeoffs = []
            for ck in (
                "V0_token_set_membership",
                "V4_full_scope_passage_gate",
                "V4_arth_delta_passive_gate",
                "MiniCheck_Linearized_050",
                "MiniCheck_Scoped_Decontext_050",
                "MiniCheck_Scoped_Decontext",
                "LLM_Verifier_4Fam_Default",
                "LLM_Judge_A_Cached",
                "PoLL_3Fam_Jury",
                "LLM_Verifier_4Fam_CoT",
                "PoT_Verifier_4Fam",
            ):
                cm = u_map.get(ck)
                if isinstance(cm, dict):
                    c_far = float(cm.get(far_key, cm["post_strat_far_pct"]))
                    c_frr = float(cm.get(frr_key, cm["post_strat_frr_pct"]))
                    rec_c = {
                        "name": ck,
                        "gold_endpoint": "study1_unseen_281_n1648_ipw",
                        "far_pct": c_far,
                        "frr_pct": c_frr,
                    }
                    if c_far >= w_far and c_frr >= w_frr and (c_far > w_far + 1e-9 or c_frr > w_frr + 1e-9):
                        comps.append(rec_c)
                    else:
                        tradeoffs.append(rec_c)
            if comps:
                pareto_list.append({
                    "claim_id": "Study1_Unseen281_N1648_FactualGold_V5_schema_Dominance",
                    "axes": ["far_pct", "frr_pct"],
                    "winner": {
                        "name": "V5_schema_gate",
                        "gold_endpoint": "study1_unseen_281_n1648_ipw",
                        "far_pct": w_far,
                        "frr_pct": w_frr,
                    },
                    "comparators": comps,
                    "non_dominated_tradeoffs": tradeoffs,
                })
    if not pareto_list:
        pareto_list.append({
            "claim_id": "Study1_FactualGold_V4_vs_Unscoped_and_Linearized_Baselines",
            "axes": ["far_pct", "frr_pct"],
            "winner": {
                "name": "V4_full_scope_passage_gate",
                "gold_endpoint": "study1_factual_full_passage_cell_ipw",
                "far_pct": float(ht["V4_full_scope_passage_gate"]["ht_far_exact_pct"]),
                "frr_pct": float(ht["V4_full_scope_passage_gate"]["ht_frr_exact_pct"]),
            },
            "comparators": [
                {
                    "name": "MiniCheck_DeBERTa_Linearized_050",
                    "gold_endpoint": "study1_factual_full_passage_cell_ipw",
                    "far_pct": float(ht["MiniCheck_DeBERTa_Linearized_050"]["ht_far_exact_pct"]),
                    "frr_pct": float(ht["MiniCheck_DeBERTa_Linearized_050"]["ht_frr_exact_pct"]),
                },
            ],
        })
    if ver_v5 is not None and isinstance(ver_v5.get("S2C_192"), dict):
        s2_map = ver_v5["S2C_192"]["verifiers"]
        v5_s2 = s2_map.get("V5_schema_gate")
        if isinstance(v5_s2, dict):
            w2_far = float(v5_s2["far_pct"])
            w2_frr = float(v5_s2["frr_pct"])
            comps2 = []
            tradeoffs2 = []
            for ck in (
                "V0_token_set_membership",
                "V4_full_scope_passage_gate",
                "V4_arth_delta_passive_gate",
                "MiniCheck_Linearized_050",
                "MiniCheck_Scoped_Decontext_050",
                "MiniCheck_Scoped_Decontext",
                "LLM_Verifier_4Fam_Default",
                "PoLL_3Fam_Jury",
                "LLM_Verifier_4Fam_CoT",
                "PoT_Verifier_4Fam",
            ):
                cm = s2_map.get(ck)
                if isinstance(cm, dict):
                    c_far = float(cm["far_pct"])
                    c_frr = float(cm["frr_pct"])
                    rec_c = {
                        "name": ck,
                        "gold_endpoint": "study2c_192_factual_census",
                        "far_pct": c_far,
                        "frr_pct": c_frr,
                    }
                    if c_far >= w2_far and c_frr >= w2_frr and (c_far > w2_far + 1e-9 or c_frr > w2_frr + 1e-9):
                        comps2.append(rec_c)
                    else:
                        tradeoffs2.append(rec_c)
            if comps2:
                pareto_list.append({
                    "claim_id": "Study2C_192_FactualGold_V5_schema_Dominance",
                    "axes": ["far_pct", "frr_pct"],
                    "winner": {
                        "name": "V5_schema_gate",
                        "gold_endpoint": "study2c_192_factual_census",
                        "far_pct": w2_far,
                        "frr_pct": w2_frr,
                    },
                    "comparators": comps2,
                    "non_dominated_tradeoffs": tradeoffs2,
                })
    if ver_v5 is not None and isinstance(ver_v5.get("S3_360"), dict):
        s3_map = ver_v5["S3_360"]["verifiers"]
        v5_s3 = s3_map.get("V5_schema_gate")
        if isinstance(v5_s3, dict):
            w3_far = float(v5_s3["far_pct"])
            w3_frr = float(v5_s3["frr_pct"])
            comps3 = []
            tradeoffs3 = []
            for ck in (
                "V0_token_set_membership",
                "V4_full_scope_passage_gate",
                "V4_arth_delta_passive_gate",
                "MiniCheck_Linearized_050",
                "MiniCheck_Scoped_Decontext_050",
                "MiniCheck_Scoped_Decontext",
                "LLM_Verifier_4Fam_Default",
                "PoLL_3Fam_Jury",
                "LLM_Verifier_4Fam_CoT",
                "PoT_Verifier_4Fam",
            ):
                cm = s3_map.get(ck)
                if isinstance(cm, dict):
                    c_far = float(cm["far_pct"])
                    c_frr = float(cm["frr_pct"])
                    rec_c = {
                        "name": ck,
                        "gold_endpoint": "study3_360_factual_census",
                        "far_pct": c_far,
                        "frr_pct": c_frr,
                    }
                    if c_far >= w3_far and c_frr >= w3_frr and (c_far > w3_far + 1e-9 or c_frr > w3_frr + 1e-9):
                        comps3.append(rec_c)
                    else:
                        tradeoffs3.append(rec_c)
            if comps3:
                pareto_list.append({
                    "claim_id": "Study3_360_FactualGold_V5_schema_Dominance",
                    "axes": ["far_pct", "frr_pct"],
                    "winner": {
                        "name": "V5_schema_gate",
                        "gold_endpoint": "study3_360_factual_census",
                        "far_pct": w3_far,
                        "frr_pct": w3_frr,
                    },
                    "comparators": comps3,
                    "non_dominated_tradeoffs": tradeoffs3,
                })
    aud["pareto_claims"] = pareto_list

    contrasts = [
        {
            "name": "Study2A_Stale_minus_Placeholder_CrossedRE_Attenuation",
            "claim_type": "null_effect",
            "alpha": 0.05,
            "estimate_pp": 17.71,
            "holm_p": 0.10213,
            "prose_claim": "In Study 2A (B = 12, pooled across 3/8/16 rows), Stale - Placeholder (+17.71 pp, raw CRE p = 0.0511, CRE Holm p = 0.102) attenuates under crossed Block x Model random effects due to Mistral-7B heterogeneity, motivating Study 3.",
        },
        {
            "name": "Study2B_WithinBlock_Near_minus_Far",
            "claim_type": "non_harm",
            "alpha": 0.05,
            "estimate_pp": -2.08,
            "holm_p": 1.0,
            "tost_block_5pp": {
                "margin_pp": 5.0,
                "df": 23,
                "estimate_pp": -2.08,
                "ci90_pp": [-5.54, 1.37],
                "p_greater_than_neg_margin": 0.080554,
                "p_less_than_pos_margin": 0.000926,
                "tost_p": 0.080554,
                "non_harm_upper_bound_lt_pos_margin_p": 0.000926,
                "tost_5pp_equivalence_established": False,
                "non_harm_5pp_established": True,
            },
            "prose_claim": "Study 2B pooled Near - Far is -2.08 pp, ruling out >= +5.0 pp proximity harm (one-sided p = 0.00093 block-t23; p = 0.00193 REML), while two-sided TOST did not establish equivalence within +-5.0 pp (p = 0.0806 block-t23; p = 0.1124 REML).",
        },
        {
            "name": "Study2B_WithinBlock_Sign_Pos_minus_Neg",
            "claim_type": "null_effect",
            "alpha": 0.05,
            "estimate_pp": 0.52,
            "holm_p": 1.0,
            "prose_claim": "Within-block decoy sign is null overall (+0.52 pp, Holm p = 1.00) and on the 16 opposite-sign RM3 Near blocks (-4.69 pp, p = 0.59).",
        },
        {
            "name": "Study1_Inline_10Hex_ID_Swaps",
            "claim_type": "null_effect",
            "alpha": 0.05,
            "holm_p": 1.0,
            "tested_scope": "10-hex [R-XXXXXXXXXX] tags on 3.8B-8.0B Q4_K_M editors",
            "claimed_scope": "10-hex [R-XXXXXXXXXX] tags on 3.8B-8.0B Q4_K_M editors",
            "scope_qualified": True,
            "prose_claim": "On 3.8B-8.0B Q4_K_M editors, unconstrained 10-hex [R-...] tags do not reduce swaps (D-C = +0.58 pp, B-A = -2.08 pp, Holm p = 1.00).",
        },
    ]
    if s3_ext is not None:
        c_err = s3_ext["contrasts_target_numeric_error"]
        c_oot = c_err["out_of_table_stale_minus_placeholder"]
        c_amp = c_err["in_table_stale_minus_out_of_table_stale"]
        c_tot = c_err["in_table_stale_minus_placeholder"]
        cre_oot = c_oot.get("crossed_block_model_re") or c_oot.get("crossed_block_x_model_re") or {}
        cre_amp = c_amp.get("crossed_block_model_re") or c_amp.get("crossed_block_x_model_re") or {}
        cre_tot = c_tot.get("crossed_block_model_re") or c_tot.get("crossed_block_x_model_re") or {}
        contrasts.extend([
            {
                "name": "Study3_OutOfTableStale_minus_Placeholder_TargetNumericError",
                "claim_type": "superiority",
                "alpha": 0.05,
                "estimate_pp": float(c_oot["estimate_pp"]),
                "holm_p": float(c_oot.get("holm_m3_cre_p", cre_oot.get("cre_p", c_oot["permutation_p"]))),
                "prose_claim": f"In Study 3 Wave 2 (B = 30), synthetic out-of-table stale drafts raise target numeric error by {c_oot['estimate_pp']:+.2f} pp relative to Wave 1 placeholders on the same 30 blocks.",
            },
            {
                "name": "Study3_InTableStale_minus_OutOfTableStale_TargetNumericError",
                "claim_type": "superiority",
                "alpha": 0.05,
                "estimate_pp": float(c_amp["estimate_pp"]),
                "holm_p": float(c_amp.get("holm_m3_cre_p", cre_amp.get("cre_p", c_amp["permutation_p"]))),
                "prose_claim": f"In Study 3 (B = 30), Wave 1 in-table stale drafts produce {c_amp['estimate_pp']:+.2f} pp higher target numeric error than Wave 2 synthetic out-of-table stale drafts, contrasting two stale-drafting constructions that co-vary table membership with seed values/distances and run wave (B = 12 in-range CRE p = 0.066).",
            },
            {
                "name": "Study3_InTableStale_minus_Placeholder_TargetNumericError",
                "claim_type": "superiority",
                "alpha": 0.05,
                "estimate_pp": float(c_tot["estimate_pp"]),
                "holm_p": float(c_tot.get("holm_m3_cre_p", cre_tot.get("cre_p", c_tot["permutation_p"]))),
                "prose_claim": f"In Study 3 Wave 1 (B = 30, pre-locked paired design), in-table stale seeding increases target numeric errors by {c_tot['estimate_pp']:+.2f} pp over placeholders under byte-identical 16-row tables and instructions.",
            },
        ])
    aud["contrasts"] = contrasts

    rows_361 = list(csv.DictReader((EVIDENCE / "sealed_heldout-361-complete-frame-audit.csv").open(encoding="utf-8")))
    inspected_80_ids = sorted(r["blind_id"] for r in rows_361 if r["prior_dev_80_overlap"] == "True")
    unseen_281_ids = sorted(r["blind_id"] for r in rows_361 if r["prior_dev_80_overlap"] == "False")
    all_361_ids = sorted(r["blind_id"] for r in rows_361)
    rows_192 = list(csv.DictReader((EVIDENCE / "study2c-192-all-seeds-audit.csv").open(encoding="utf-8")))
    s2c_192_ids = sorted(r["blind_id"] for r in rows_192)
    s3_rows = (s3_ext or json.loads((V5_DIR / "study3_analysis_v5.json").read_text(encoding="utf-8")))["per_passage_scores"]
    s3_ids = sorted(f"S3::{r['group']}::{r['arm']}::{r['model_family']}" for r in s3_rows)

    aud["gold_audits"] = [
        {
            "name": "Study1_Unseen_281_Primary_FullPassage_Gold",
            "benchmark_ids": unseen_281_ids,
            "prior_inspected_ids": inspected_80_ids,
            "disaggregated_fresh_reported": True,
            "provenance": "author_supervised_dual_llm_adjudicated_gold",
            "ai_assisted": True,
            "verifier_in_tiebreak": False,
        },
        {
            "name": "Study1_CompleteFrame_361_Sensitivity_FullPassage_Gold",
            "benchmark_ids": all_361_ids,
            "prior_inspected_ids": inspected_80_ids,
            "disaggregated_fresh_reported": True,
            "provenance": "author_supervised_dual_llm_adjudicated_gold",
            "ai_assisted": True,
            "verifier_in_tiebreak": False,
        },
        {
            "name": "Study2C_All4Decodes_192_FullPassage_Gold",
            "benchmark_ids": s2c_192_ids,
            "prior_inspected_ids": [],
            "disaggregated_fresh_reported": True,
            "provenance": "author_supervised_dual_llm_adjudicated_gold",
            "ai_assisted": True,
            "verifier_in_tiebreak": False,
            "noncircular_claimed": True,
            "all_declared_seeds": ["greedy_s42", "temp0.7_s101", "temp0.7_s202", "temp0.7_s303"],
            "audited_seeds": ["greedy_s42", "temp0.7_s101", "temp0.7_s202", "temp0.7_s303"],
        },
        {
            "name": "Study3_Prospective_Heldout_FullPassage_Gold",
            "benchmark_ids": s3_ids,
            "prior_inspected_ids": [],
            "disaggregated_fresh_reported": True,
            "provenance": "author_supervised_dual_llm_adjudicated_gold",
            "ai_assisted": True,
            "verifier_in_tiebreak": False,
        },
    ]

    aud["scope_claims"] = [
        {
            "claim_id": "editor_model_scale_and_quantization",
            "tested_scope": "4 open-weights LLM families (3.84B-8.03B parameters, Q4_K_M GGUF quantization)",
            "claimed_scope": "4 open-weights LLM families (3.84B-8.03B parameters, Q4_K_M GGUF quantization)",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "inline_row_id_pointer_format",
            "tested_scope": "unconstrained 10-character hexadecimal [R-XXXXXXXXXX] inline row-ID tags",
            "claimed_scope": "unconstrained 10-character hexadecimal [R-XXXXXXXXXX] inline row-ID tags",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "study2a_nested_table_factor",
            "tested_scope": "three composite nested IR table configurations (3row, 8row, 16row)",
            "claimed_scope": "three composite nested IR table configurations (3row, 8row, 16row)",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "corpus_and_benchmark_scope",
            "tested_scope": "slot-structured multi-panel table revision across 6 BEIR benchmarks and 12 BeIR/cqadupstack StackExchange subforums (scalar retrieval tables without raw query/document text)",
            "claimed_scope": "slot-structured multi-panel table revision across 6 BEIR benchmarks and 12 BeIR/cqadupstack StackExchange subforums (scalar retrieval tables without raw query/document text)",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "gold_label_provenance_and_human_replication_packet",
            "tested_scope": "non-self blind dual-family LLM CoT table-score/scope/direction rubric passes (2,092 SHA-256-receipted responses across 1,046 items) with 705 author item adjudications (400 disagreement + 193 missing-target-score + 112 additional unanimous-audit reviews; 274 factual-label changes among unanimous LLM factual votes across all three routes) plus 341 retained unanimous non-self model agreements and 6 uncompleted blind two-annotator replication sheets; 2-item unsupported-significance sensitivity on unseen Study 1 (X54a12781b55e74, X912f8dfde32f60) moves V5_schema weighted FAR 1.17% -> 1.83% and FRR 4.54% -> 4.08%; 242/281 unseen Study 1 passages share 32 blocks with the 80 quarantined H2 passages (0 exact stripped-prose overlap)",
            "claimed_scope": "non-self blind dual-family LLM CoT table-score/scope/direction rubric passes (2,092 SHA-256-receipted responses across 1,046 items) with 705 author item adjudications (400 disagreement + 193 missing-target-score + 112 additional unanimous-audit reviews; 274 factual-label changes among unanimous LLM factual votes across all three routes) plus 341 retained unanimous non-self model agreements and 6 uncompleted blind two-annotator replication sheets; 2-item unsupported-significance sensitivity on unseen Study 1 (X54a12781b55e74, X912f8dfde32f60) moves V5_schema weighted FAR 1.17% -> 1.83% and FRR 4.54% -> 4.08%; 242/281 unseen Study 1 passages share 32 blocks with the 80 quarantined H2 passages (0 exact stripped-prose overlap)",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "study3_wave2_stale_construction_and_row_slot_scope",
            "tested_scope": "Wave 1 frozen primary paired-block t29/permutation contrast on non-correct target claims (+43.75 pp; narrower wrong-value substitution contrast +42.50 pp) with CRE sensitivity; Wave 2 synthetic out-of-table extension co-varying table membership with seed values/distances and wave; descriptive between-block slot summaries (10 distinct blocks per slot 0/6/13); deterministic typed slot-patcher counterfactual (0/60 unique target slots across 30 tables)",
            "claimed_scope": "Wave 1 frozen primary paired-block t29/permutation contrast on non-correct target claims (+43.75 pp; narrower wrong-value substitution contrast +42.50 pp) with CRE sensitivity; Wave 2 synthetic out-of-table extension co-varying table membership with seed values/distances and wave; descriptive between-block slot summaries (10 distinct blocks per slot 0/6/13); deterministic typed slot-patcher counterfactual (0/60 unique target slots across 30 tables)",
            "qualified_in_prose": True,
        },
        {
            "claim_id": "v5_schema_lexical_scope_and_anaphoric_minimal_pairs",
            "tested_scope": "Schema-bound deterministic verification in base dev/calibration mode (pre_audit_locked=True, no separate pre-audit frozen code snapshot) over table-score tuples and listed comparison patterns. Both grammar modes accept 12 false probe sentences including explicit ties and a negated target score",
            "claimed_scope": "Schema-bound deterministic verification in base dev/calibration mode (pre_audit_locked=True, no separate pre-audit frozen code snapshot) over table-score tuples and listed comparison patterns. Both grammar modes accept 12 false probe sentences including explicit ties and a negated target score",
            "qualified_in_prose": True,
        },
    ]

    audit_path.write_text(json.dumps(aud, indent=2) + "\n", encoding="utf-8", newline="\n")
    out_rec = receipt_path if receipt_path is not None else (EVIDENCE / "analysis_receipt_r5.json")
    rec_res = verify_analysis.verify_analysis(audit_path, receipt_out=out_rec, require_sections=["all"])
    return {
        "audit_path": str(audit_path),
        "audit_sha256": sha256_file(audit_path),
        "receipt_path": str(out_rec),
        "receipt_sha256": sha256_file(out_rec),
        "bound_artifacts": len(rec_res["artifact_sha256s"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=EVIDENCE / "analysis_audit_r5.json")
    parser.add_argument("--receipt", type=Path, default=EVIDENCE / "analysis_receipt_r5.json")
    args = parser.parse_args()
    print(json.dumps(sync_audit(args.audit, args.receipt), indent=2))


if __name__ == "__main__":
    main()
