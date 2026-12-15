"""Replay the local v6 analysis manifest against its archived measurement inventory."""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

from verify_analysis import verify_analysis


ROOT = Path(__file__).resolve().parent
INVENTORY = "evidence/analysis_inputs_v6.json"
INVENTORY_SHA256 = "8adb704388f95d115e33d83f06275e184ccff5c83ddff6af60633f4c8cd9fced"


def read(path: Path):
    return json.loads(path.read_bytes())


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_pins(root: Path, pins: dict[str, str]) -> None:
    for relative, expected in pins.items():
        if digest(root / relative) != expected:
            raise ValueError(f"Measurement digest mismatch: {relative}")


def tabfact_audit(root: Path) -> dict:
    folder = root / "tmlr_upgrade/external_verifier"
    items = read(folder / "tabfact200_items.json")["items"]
    previous = read(root / "validation/04_external_benchmark/cross_dataset/tabfact_items.json")["items"]
    prior = {row["prompt_sha256"] for row in previous}
    labels = {row["prompt_sha256"]: row["label"] for row in items}
    if len(labels) != 200 or len(prior) != 48 or prior - labels.keys():
        raise ValueError("TabFact-200 must contain the original 48 distinct statements")
    logits = [json.loads(line) for line in (folder / "tabfact200_bespoke_logits.jsonl").read_bytes().splitlines()]
    scores = {
        "Bespoke-MiniCheck-7B": {r["prompt_sha256"]: r["support"] for r in logits if r["prompt_sha256"] in labels},
        "MiniCheck-DeBERTa-v3-Large": {r["prompt_sha256"]: r["support_prob"] for r in
                                       read(folder / "tabfact200_deberta_scores.json")["records"]},
    }
    thresholds = {
        "Bespoke-MiniCheck-7B": read(root / "postfreeze_verifiers/calibration_lock.json")["bespoke_threshold"],
        "MiniCheck-DeBERTa-v3-Large": read(root / "evidence/verifiers_v5/verifier_arena_v5.json")[
            "locked_calibration_thresholds_val120"]["mc_scoped"]["youden_j_tau"],
    }
    by_prior_use = {}
    for name, probabilities in scores.items():
        threshold = thresholds[name]
        observed = read(folder / "tabfact200_results.json")["verifiers"][name]["thresholds"][0]
        if probabilities.keys() != labels.keys() or threshold != observed["threshold"]:
            raise ValueError(f"TabFact operating point or score coverage mismatch for {name}")
        result = {"threshold": threshold}
        for group, ids in [("previously_evaluated", prior), ("additional_statements", labels.keys() - prior)]:
            correct = sum((probabilities[key] >= threshold) == labels[key] for key in ids)
            result[group] = {"n": len(ids), "correct": correct, "accuracy": correct / len(ids)}
        if result["previously_evaluated"]["correct"] + result["additional_statements"]["correct"] != observed["correct"]:
            raise ValueError(f"TabFact pooled accuracy mismatch for {name}")
        by_prior_use[name] = result
    return {
        "name": "TabFact 200 distinct published statements",
        "provenance": "dataset_provided_human_entailment_labels",
        "ai_assisted": False, "verifier_in_tiebreak": False,
        "benchmark_ids": sorted(labels), "prior_inspected_ids": sorted(prior),
        "disaggregated_fresh_reported": True, "by_prior_use": by_prior_use,
        "selection": "Hash-ranked public test tables, minimum claim hash per table. Inference conditional on these statements.",
    }


def add_editing_frames(audit: dict, folder: Path) -> None:
    for name in ("study3c", "external_prose"):
        source = folder / name
        cases = [c for c in read(source / "cases.json") if c["split"] == "sealed_heldout"]
        blocks = {c["block"] for c in cases}
        if len(blocks) != 30:
            raise ValueError(f"Unexpected held-out block count for {name}")
        result = read(source / "result.json")
        arms = {"present", "absent"} if name == "study3c" else set(result["arm_summary"])
        arms_by_block = defaultdict(set)
        for model in result["models"]:
            records = read(source / f"outputs_{model}.json")
            jobs = [r["job_key"] for r in records]
            if sorted(jobs) != sorted(f"{b}/{a}" for b in blocks for a in arms):
                raise ValueError(f"Arm coverage differs from the study design for {name}/{model}")
            for job in jobs:
                block, arm = job.split("/")
                arms_by_block[block].add(arm)
        group = "subforum" if name == "study3c" else "source_tier"
        audit["sampling"].append({
            "name": f"{name} selected held-out blocks", "estimand_scope": "covered_subpopulation_only",
            "selection": "Feasible disjoint English/Gaming blocks" if name == "study3c" else
                         "Eligible author-written excerpts, expert tier first, with medium-tier supplementation",
            "target_population_size": len(blocks), "design_unbiased_claimed": False,
            "population_cells": dict(sorted(Counter(c[group] for c in cases).items())),
            "sampled_rows": [{"id": c["block"], "cell_id": c[group], "weight": 1} for c in cases],
        })
        audit["treatment_checks"]["factors"].append({
            "name": f"{name} prompt arm within block", "claimed_scope": "within_block",
            "by_block": {b: sorted(a) for b, a in sorted(arms_by_block.items())},
        })


def build(root: Path) -> dict:
    verify_pins(root, {INVENTORY: INVENTORY_SHA256})
    pins = read(root / INVENTORY)
    verify_pins(root, pins)
    evidence = root / "evidence"
    audit = read(evidence / "analysis_audit_r5.json")
    baseline = verify_analysis(evidence / "analysis_audit_r5.json", require_sections=["all"])
    if baseline != read(evidence / "analysis_receipt_r5.json"):
        raise ValueError("Baseline release differs from its R5 receipt")
    audit["run_id"] = "paper1-v6-local"
    audit["evidence_files"].update(pins)
    audit["evidence_files"][INVENTORY] = INVENTORY_SHA256
    folder = root / "tmlr_upgrade"
    aggregate = read(folder / "frontier_v2/frontier_aggregate_v6.json")
    verify_pins(root, aggregate["input_sha256"])
    audit["evidence_status"] = {
        "track": "TMLR double-blind draft", "scope": "archived local measurements",
        "hosted": aggregate["hosted"], "q8_provenance": aggregate["q8_provenance"],
        "study3c_and_scigen": "Local hashes, lineage, pilot controls and output bindings checked. Contemporaneous independent freeze reviews unavailable.",
        "frontier_lock": "Custom prompt/input digest manifest. No standard independent review receipt.",
    }
    add_editing_frames(audit, folder)
    study3c = read(folder / "study3c/result.json")
    primary = study3c["endpoints"]["primary_target_slot_stale"]
    audit["contrasts"].append({
        "name": "Study 3C target-slot stale attribution", "claim_type": "difference",
        "estimate_pp": primary["difference_pp"], "ci95_pp": primary["paired_t95_pp"],
        "p_value": primary["exact_block_signflip_p"], "paired_unit": "30 English/Gaming blocks",
    })
    audit["treatment_checks"]["study3c_deconfounding"] = study3c["deconfounding"]
    scigen = read(folder / "external_prose/result.json")
    for name, contrast in scigen["contrasts"].items():
        audit["contrasts"].append({
            "name": f"SciGen {name}", "claim_type": "descriptive", "metric": contrast["metric"],
            "estimate": contrast["difference"], "ci95": contrast["paired_t95"],
            "p_value": contrast.get("exact_block_signflip_p"), "paired_unit": "30 selected articles",
            "multiplicity": "Nominal secondary comparisons across arms and endpoints",
        })
    for name, model in aggregate["configurations"].items():
        for study, contrast in model["contrasts"].items():
            audit["contrasts"].append({"name": f"{name} {study}", "claim_type": "exploratory_post_hoc", **contrast})
    mech = read(folder / "mechanistic_v6/mechanistic_results_v6.json")
    verify_pins(root, mech["input_sha256"])
    m1_bg = mech["m1_scigen_collateral_and_order"]["bg_contrasts_q4"]
    for label, key in (("SciGen background retention (mask vs regen)", "mask_vs_regen"),
                       ("SciGen background retention (mask vs direct)", "mask_vs_direct")):
        c = m1_bg[key]
        audit["contrasts"].append({
            "name": label, "claim_type": "exploratory_post_hoc",
            "estimate_pp": c["difference_pp"], "ci95_pp": c["paired_t95_pp"],
            "bootstrap95_pp": c["block_bootstrap95_pp"], "p_value": c["exact_block_signflip_p"],
            "paired_unit": "23 SciGen articles with unmasked background numbers",
            "full_pool_ratio": c["full_pool_ratio"],
        })
    m3_ep = mech["m3_study3c_overwrite_vs_spillover"]["endpoints"]
    for label, key in (("Study 3C exact stale anywhere", "secondary_exact_stale_anywhere"),
                       ("Study 3C other-panel donor spillover", "diagnostic_other_panel_stale_slots")):
        c = m3_ep[key]
        audit["contrasts"].append({
            "name": label, "claim_type": "exploratory_post_hoc",
            "estimate_pp": c["difference_pp"], "ci95_pp": c["paired_t95_pp"],
            "bootstrap95_pp": c["block_bootstrap95_pp"], "p_value": c["exact_block_signflip_p"],
            "paired_unit": "30 English/Gaming blocks", "counts": c["counts"],
        })
    m4_s3c = mech["m4_phi4_quantization_corroboration_specificity"]["study3c"]
    audit["contrasts"].append({
        "name": "Phi-4-Mini Q8_0 vs Q4_K_M Study 3C absent-arm drop", "claim_type": "exploratory_post_hoc",
        "estimate_pp": m4_s3c["absent_arm"]["q8_minus_q4_pp"], "ci95_pp": m4_s3c["absent_arm"]["paired_t95_pp"],
        "p_value": m4_s3c["absent_arm"]["exact_signflip_p"], "paired_unit": "30 Study 3C blocks",
    })
    audit["contrasts"].append({
        "name": "Phi-4-Mini Q8_0 Study 3C pure table-corroboration contrast", "claim_type": "exploratory_post_hoc",
        "estimate_pp": m4_s3c["pure_table_corroboration_contrast"]["q8_0"]["difference_pp"],
        "ci95_pp": m4_s3c["pure_table_corroboration_contrast"]["q8_0"]["paired_t95_pp"],
        "p_value": m4_s3c["pure_table_corroboration_contrast"]["q8_0"]["exact_signflip_p"],
        "paired_unit": "30 Study 3C blocks",
    })
    gold = tabfact_audit(root)
    audit["gold_audits"].append(gold)
    tab = read(folder / "external_verifier/tabfact200_results.json")
    for name, info in tab["verifiers"].items():
        primary = info["thresholds"][0]
        tau = gold["by_prior_use"][name]["threshold"]
        audit["operating_points"].append({
            "name": f"TabFact transferred {name}", "selected_on": "calibration_val",
            "calibration_source": "Earlier IR calibration", "mode": "fixed_transfer",
            "raw_tau": tau, "reported_tau": tau, "test_statements": primary["covered"],
            "false_accept": primary["false_accept_scored"], "false_reject": primary["false_reject_scored"],
        })
    claims = {
        "study3c": "Explicit target and method attribution on 30 selected English/Gaming blocks at four fixed Q4 checkpoints.",
        "scigen": "Two planted stale values and two placeholders at known positions in 30 selected author-written excerpts, including 8 expert-tier and 22 medium-tier examples. Numeric recovery measures presence, and masked ROUGE-L measures lexical overlap.",
        "tabfact": "One human-labelled entailment statement per public table. The first 48 are included in 200. These labels concern verification on TabFact.",
        "phi4": "A paired Q4/Q8 comparison for one model on 180 matched prompts. The 120 records with the earlier unavailable binding support a qualified comparison.",
        "mechanistic_v6": "Exploratory post-hoc analyses (M1-M4) on archived held-out revisions: SciGen background-number preservation and target-pair ordering (30 articles, 23 with background numbers), deterministic non-target table masking on those 30 tables, Study 3C overwrite-vs-spillover decomposition (30 English/Gaming blocks), and paired Q4_K_M/Q8_0 corroboration specificity for Phi-4-Mini.",
    }
    for name, scope in claims.items():
        audit["scope_claims"].append({"claim_id": name, "tested_scope": scope, "claimed_scope": scope,
                                      "qualified_in_prose": True})
    return audit


def main() -> None:
    evidence = ROOT / "evidence"
    with tempfile.TemporaryDirectory(dir=evidence.parent) as directory:
        staging = Path(directory)
        audit_path = staging / "analysis_audit_v6.json"
        receipt_path = staging / "analysis_receipt_v6.json"
        audit_path.write_bytes((json.dumps(build(ROOT), indent=2) + "\n").encode("utf8"))
        receipt = verify_analysis(audit_path, receipt_out=receipt_path, require_sections=["all"])
        audit_path.replace(evidence / audit_path.name)
        receipt_path.replace(evidence / receipt_path.name)
    print(f"PASS {receipt['run_id']} with {len(receipt['artifact_sha256s'])} bound files")


if __name__ == "__main__":
    main()
