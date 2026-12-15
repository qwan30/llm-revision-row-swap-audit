"""Render the TMLR quantitative tables and macros from hash-bound measurements."""
from __future__ import annotations

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

from verify_analysis import AUDIT_SECTIONS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper_v6/generated_v6"
UP = "tmlr_upgrade/"
AGG = UP + "frontier_v2/frontier_aggregate_v6.json"
SCI = UP + "external_prose/result.json"
MECH = UP + "mechanistic_v6/mechanistic_results_v6.json"
ARM_NAMES = {"direct_stale": "Direct edit", "mask_then_revise": "Mask then revise",
             "regenerate_from_table": "Table only"}
STUDIES = ("wave1", "study3c", "scigen")
LABELS = {"qwen2.5-7b": "Qwen2.5-7B", "llama3.1-8b": "Llama-3.1-8B",
          "mistral-7b": "Mistral-7B", "phi4-mini": "Phi-4-Mini", "phi4-mini-q8": "Phi-4-Mini"}


class BoundEvidence:
    def __init__(self, root=ROOT):
        self.root = root
        audit = (root / "evidence/analysis_audit_v6.json").read_bytes()
        receipt = json.loads((root / "evidence/analysis_receipt_v6.json").read_bytes())
        manifest = json.loads(audit)
        if (receipt["verdict"] != "pass" or hashlib.sha256(audit).hexdigest() != receipt["manifest_sha256"]
                or receipt["run_id"] != manifest["run_id"]
                or set(receipt["checked_sections"]) != set(AUDIT_SECTIONS)
                or set(manifest["required_sections"]) != set(AUDIT_SECTIONS)
                or receipt["artifact_sha256s"] != manifest["evidence_files"]):
            raise ValueError("The analysis receipt does not match the v6 audit.")
        self.hashes = receipt["artifact_sha256s"]
        self.audit = manifest

    def read(self, rel):
        data = (self.root / rel).read_bytes()
        if hashlib.sha256(data).hexdigest() != self.hashes.get(rel):
            raise ValueError(f"Unbound or modified input: {rel}")
        return data

    def json(self, rel):
        return json.loads(self.read(rel))


def model_label(name, config):
    quant = config.get("quantization")
    return LABELS.get(name, name) + (f" ({quant})" if quant else "")


def fmt_p(value):
    if value < 1e-4:
        mant, exp = f"{value:.2e}".split("e")
        return rf"{mant}\times 10^{{{int(exp)}}}"
    return f"{value:.3g}"


def macros(source, scigen, aggregate, tab, mech):
    c = source.json(UP + "study3c/result.json")
    ep = c["endpoints"]["primary_target_slot_stale"]
    arms = scigen["arm_summary"]
    direct, mask, regen = [arms[k] for k in ARM_NAMES]
    cases = source.json(UP + "external_prose/cases.json")
    held = [x for x in cases if x["split"] == "sealed_heldout"]
    tiers = Counter(x["source_tier"] for x in held)
    slots = sum(len(x["target_values"]) for x in held) * len(scigen["models"])
    old = source.json("validation/04_external_benchmark/cross_dataset/tabfact_items.json")
    new = source.json(UP + "external_verifier/tabfact200_items.json")
    def pairs(d):
        return {(x["table"], x["claim"], x["label"]) for x in d["items"]}
    v = tab["verifiers"]
    b, d = v["Bespoke-MiniCheck-7B"], v["MiniCheck-DeBERTa-v3-Large"]
    bt, dt = b["thresholds"][0], d["thresholds"][0]
    split, = [g["by_prior_use"] for g in source.audit["gold_audits"] if "by_prior_use" in g and "Bespoke-MiniCheck-7B" in g["by_prior_use"]]
    fresh_b = split["Bespoke-MiniCheck-7B"]["additional_statements"]
    fresh_d = split["MiniCheck-DeBERTa-v3-Large"]["additional_statements"]
    phi = aggregate["configurations"]["phi4-mini-q8"]
    q = phi["contrasts"]
    records = source.json(UP + "frontier_v2/outputs_phi4-mini-q8.json")
    lock = hashlib.sha256(source.read(UP + "frontier_v2/frontier_freeze.json")).hexdigest()
    current = sum(x["run_binding"] == lock for x in records)
    historical = ast.parse(source.read("evidence/v5_prospective/frozen_code/study3_runner.py"))
    old_caps = {v.value for node in ast.walk(historical) if isinstance(node, ast.Dict)
                for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)
                and k.value == "max_tokens" and isinstance(v, ast.Constant)}
    new_caps = {x["decoding"]["max_tokens"] for x in records if x["job_key"].startswith("wave1/")}
    old_cap, = old_caps
    new_cap, = new_caps
    m1 = mech["m1_scigen_collateral_and_order"]
    m1_d, m1_m, m1_r = m1["arms"]["direct_stale"], m1["arms"]["mask_then_revise"], m1["arms"]["regenerate_from_table"]
    m1_mr, m1_md = m1["bg_contrasts_q4"]["mask_vs_regen"], m1["bg_contrasts_q4"]["mask_vs_direct"]
    m1_lomo = m1["leave_one_model_out"]["mask_vs_direct"]
    m2 = mech["m2_scigen_table_span_mask_boundary"]
    m3 = mech["m3_study3c_overwrite_vs_spillover"]
    m3_sp = m3["endpoints"]["diagnostic_other_panel_stale_slots"]
    m3_any = m3["endpoints"]["secondary_exact_stale_anywhere"]
    m3_eng = m3["subforum_stratification"]["english"]["primary_target_slot_stale"]
    m3_gam = m3["subforum_stratification"]["gaming"]["primary_target_slot_stale"]
    m4 = mech["m4_phi4_quantization_corroboration_specificity"]
    m4_abs, m4_pre = m4["study3c"]["absent_arm"], m4["study3c"]["present_arm"]
    m4_cor = m4["study3c"]["pure_table_corroboration_contrast"]
    m4_w1 = m4["wave1"]["target_error"]
    def interval(key):
        lo, hi = scigen["contrasts"][key]["paired_t95"]
        return f"[{lo:+.2f}, {hi:+.2f}]"
    def pair_ci(bounds):
        return f"[{bounds[0]:+.2f}, {bounds[1]:+.2f}]"
    return {
        "VTRefuted": sum(item["label"] == 0 for item in new["items"]),
        "VTEntailed": sum(item["label"] == 1 for item in new["items"]),
        "VCUnresolvedPresent": c["endpoints"]["diagnostic_unresolved_slots"]["counts"]["present"],
        "VCUnresolvedAbsent": c["endpoints"]["diagnostic_unresolved_slots"]["counts"]["absent"],
        "VCConflictingPresent": c["endpoints"]["diagnostic_contradictory_slots"]["counts"]["present"],
        "VCConflictingAbsent": c["endpoints"]["diagnostic_contradictory_slots"]["counts"]["absent"],
        "VGMistralDirect": f'{direct["by_model"]["mistral-7b"]["masked_rouge_l"]:.3f}',
        "VGMistralMask": f'{mask["by_model"]["mistral-7b"]["masked_rouge_l"]:.3f}',
        "VTAdditionalN": fresh_b["n"], "VTAdditionalBespoke": fresh_b["correct"], "VTAdditionalDeberta": fresh_d["correct"],
        "VGSignedStaleCI": interval("mask_vs_stale__stale_retained_pp"),
        "VGTargetGain": f'{scigen["contrasts"]["mask_vs_stale__target_recovered_pp"]["difference"]:+.2f}',
        "VGTargetCI": interval("mask_vs_stale__target_recovered_pp"),
        "VGRegenTargetDiff": f'{scigen["contrasts"]["mask_vs_regen__target_recovered_pp"]["difference"]:+.2f}',
        "VGRegenTargetCI": interval("mask_vs_regen__target_recovered_pp"),
        "VCBlocks": c["blocks"], "VCPresent": ep["counts"]["present"], "VCAbsent": ep["counts"]["absent"],
        "VCSlots": ep["opportunities_per_arm"], "VCEffect": f'{ep["difference_pp"]:.2f}',
        "VCCILo": f'{ep["paired_t95_pp"][0]:.2f}', "VCCIHi": f'{ep["paired_t95_pp"][1]:.2f}',
        "VCSignP": f'{ep["exact_block_signflip_p"]:.3g}', "VGExpert": tiers["expert"], "VGMedium": tiers["medium"],
        "VGDirectStale": direct["stale_retained_count"], "VGMaskStale": mask["stale_retained_count"],
        "VGSlots": slots, "VGStaleDecline": f'{direct["stale_retained_pct"] - mask["stale_retained_pct"]:.2f}',
        "VGDirectTarget": direct["target_recovered_count"], "VGMaskTarget": mask["target_recovered_count"],
        "VGRegenTarget": regen["target_recovered_count"], "VGMaskOverlap": f'{mask["masked_rouge_l"]:.3f}',
        "VGRegenOverlap": f'{regen["masked_rouge_l"]:.3f}', "VTTotal": tab["total_tables"],
        "VTOverlap": len(pairs(old) & pairs(new)), "VTBespokeCorrect": bt["correct"], "VTDebertaCorrect": dt["correct"],
        "VTBespokeAUC": f'{b["auroc_covered"]:.3f}', "VTDebertaAUC": f'{d["auroc_covered"]:.3f}',
        "VTBespokeCut": bt["threshold"], "VTDebertaCut": dt["threshold"], "VQJobs": len(records),
        "VQOldBinding": len(records)-current, "VQCurrentBinding": current, "VQOldCap": old_cap, "VQNewCap": new_cap,
        "VQWaveError": f'{q["wave1"]["difference_pp"]:.2f}', "VQStudyCStale": f'{q["study3c"]["difference_pp"]:.2f}',
        "VQSciDecline": f'{-q["scigen"]["difference_pp"]:.2f}', "VQSciP": f'{q["scigen"]["exact_signflip_p"]:.4g}',
        "VGBgBlocks": m1["blocks_with_bg"], "VGBgTotal": m1["bg_occurrences_q4_pool"],
        "VGBgDirectCount": m1_d["bg_kept_count"], "VGBgMaskCount": m1_m["bg_kept_count"],
        "VGBgRegenCount": m1_r["bg_kept_count"],
        "VGBgDirectPct": f'{m1_d["bg_kept_pct"]:.1f}', "VGBgMaskPct": f'{m1_m["bg_kept_pct"]:.1f}',
        "VGBgRegenPct": f'{m1_r["bg_kept_pct"]:.1f}',
        "VGBgMaskVsRegenDiff": f'{m1_mr["difference_pp"]:+.2f}',
        "VGBgMaskVsRegenCI": pair_ci(m1_mr["paired_t95_pp"]),
        "VGBgMaskVsRegenP": fmt_p(m1_mr["exact_block_signflip_p"]),
        "VGBgMaskVsDirectDiff": f'{m1_md["difference_pp"]:+.2f}',
        "VGBgMaskVsDirectCI": pair_ci(m1_md["paired_t95_pp"]),
        "VGBgMaskVsDirectP": fmt_p(m1_md["exact_block_signflip_p"]),
        "VGOrderMaskRec": m1_m["both_recovered_count"], "VGOrderMaskOrd": m1_m["both_ordered_count"],
        "VGOrderMaskRev": m1_m["order_reversals_count"],
        "VGOrderRegenRec": m1_r["both_recovered_count"], "VGOrderRegenOrd": m1_r["both_ordered_count"],
        "VGOrderRegenRev": m1_r["order_reversals_count"],
        "VGOrderDirectRec": m1_d["both_recovered_count"], "VGOrderDirectOrd": m1_d["both_ordered_count"],
        "VGOrderDirectRev": m1_d["order_reversals_count"],
        "VGLomoExclMistralStale": f'{m1_lomo["stale_retained_pp"]["excl_mistral_3_q4"]:+.2f}',
        "VGLomoExclMistralTarget": f'{m1_lomo["target_recovered_pp"]["excl_mistral_3_q4"]:+.2f}',
        "VGRuleStaleCaught": m2["planted_stale_caught"], "VGRuleStaleTotal": m2["planted_stale_total"],
        "VGRuleBgFalse": m2["legitimate_bg_false_masked"], "VGRuleBgTotal": m2["legitimate_bg_total"],
        "VGRuleBgFalsePct": f'{m2["legitimate_bg_false_masked_pct"]:.1f}',
        "VGRuleFalseBlocks": m2["blocks_with_false_masked_bg"],
        "VCSpillPresent": m3_sp["counts"]["present"], "VCSpillAbsent": m3_sp["counts"]["absent"],
        "VCSpillEffect": f'{m3_sp["difference_pp"]:.2f}',
        "VCSpillCI": pair_ci(m3_sp["paired_t95_pp"]), "VCSpillP": fmt_p(m3_sp["exact_block_signflip_p"]),
        "VCAnyPresent": m3_any["counts"]["present"], "VCAnyAbsent": m3_any["counts"]["absent"],
        "VCAnyEffect": f'{m3_any["difference_pp"]:.2f}',
        "VCEngPresent": m3_eng["counts"]["present"], "VCEngAbsent": m3_eng["counts"]["absent"],
        "VCEngEffect": f'{m3_eng["difference_pp"]:.2f}',
        "VCGamPresent": m3_gam["counts"]["present"], "VCGamAbsent": m3_gam["counts"]["absent"],
        "VCGamEffect": f'{m3_gam["difference_pp"]:.2f}',
        "VCSpillLlama": m3_sp["per_model"]["llama3.1-8b"]["present_count"],
        "VCSpillMistral": m3_sp["per_model"]["mistral-7b"]["present_count"],
        "VCSpillQwen": m3_sp["per_model"]["qwen2.5-7b"]["present_count"],
        "VCSpillPhi": m3_sp["per_model"]["phi4-mini"]["present_count"],
        "VQFouAbsentCount": m4_abs["q4_k_m_count"], "VQFouAbsentPct": f'{m4_abs["q4_k_m_pct"]:.1f}',
        "VQEigAbsentCount": m4_abs["q8_0_count"], "VQEigAbsentPct": f'{m4_abs["q8_0_pct"]:.1f}',
        "VQAbsentDrop": f'{m4_abs["q8_minus_q4_pp"]:+.2f}', "VQAbsentDropP": fmt_p(m4_abs["exact_signflip_p"]),
        "VQFouPresentCount": m4_pre["q4_k_m_count"], "VQFouPresentPct": f'{m4_pre["q4_k_m_pct"]:.1f}',
        "VQEigPresentCount": m4_pre["q8_0_count"], "VQEigPresentPct": f'{m4_pre["q8_0_pct"]:.1f}',
        "VQFouCorrobDiff": f'{m4_cor["q4_k_m"]["difference_pp"]:.2f}',
        "VQEigCorrobDiff": f'{m4_cor["q8_0"]["difference_pp"]:.2f}',
        "VQEigCorrobP": fmt_p(m4_cor["q8_0"]["exact_signflip_p"]),
        "VQFouWaveDiff": f'{m4_w1["q4_k_m"]["difference_pp"]:.2f}',
        "VQEigWaveDiff": f'{m4_w1["q8_0"]["difference_pp"]:.2f}',
    }


def table(name, headings, rows):
    lines = [r"\begin{tabular}{@{}l" + "r" * (len(headings)-1) + "@{}}", r"\toprule",
             " & ".join(headings) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (OUT / name).write_text("\n".join(lines)+"\n", encoding="utf8", newline="\n")


def main():
    source = BoundEvidence()
    scigen, agg, mech = source.json(SCI), source.json(AGG), source.json(MECH)
    tab = source.json(UP + "external_verifier/tabfact200_results.json")
    internal = source.json("postfreeze_verifiers/summary.json")["S1-unseen"]
    values = macros(source, scigen, agg, tab, mech)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "macros.tex").write_text("".join(r"\newcommand{\%s}{%s}" % item + "\n" for item in values.items()),
                                    encoding="utf8", newline="\n")
    rows = []
    for model, config in agg["configurations"].items():
        name = model_label(model, config).replace("_", r"\_")
        rows.append([name] + [f'{config["contrasts"][key]["difference_pp"]:+.2f}' for key in STUDIES])
    table("checkpoint-table.tex", ["Checkpoint", "Wave 1", "Study 3C", "SciGen"], rows)
    rows = []
    for arm, name in ARM_NAMES.items():
        a = scigen["arm_summary"][arm]
        bg = mech["m1_scigen_collateral_and_order"]["arms"][arm]["bg_kept_pct"]
        rows.append([name, f'{a["target_recovered_pct"]:.1f}', f'{a["stale_retained_pct"]:.1f}',
                     f'{a["clean_both_recovered_pct"]:.1f}', f'{bg:.1f}', f'{a["masked_rouge_l"]:.3f}'])
    table("scigen-table.tex", ["Editing condition", "Target", "Donor", "Both clean", r"Bg.\ kept", "ROUGE-L"], rows)
    rows = []
    for key, label in [("schema","Structural"),("schema_scoped","+ Scoped MiniCheck"),("schema_bespoke","+ Bespoke")]:
        item = internal[key]
        rows.append(["IR: "+label, f'{item["weighted_far"]:.1f}', f'{item["weighted_frr"]:.1f}', "---"])
    for key, item in tab["verifiers"].items():
        t = item["thresholds"][0]
        rows.append(["TabFact: "+key.split("-")[0] + (" DeBERTa" if "DeBERTa" in key else ""),
                     f'{100*t["far_covered"]:.1f}', f'{100*t["frr_covered"]:.1f}', f'{item["auroc_covered"]:.3f}'])
    table("verifier-table.tex", ["Evaluation and verifier", r"FAR (\%)", r"FRR (\%)", "AUROC"], rows)
    study3 = source.json("evidence/v5_prospective/study3_analysis_v5_ext.json")
    rows = []
    for arm, label in [("placeholder", "Wave 1: placeholders"), ("in_table_stale", "Wave 1: in-table stale"),
                       ("out_of_table_stale", "Wave 2: synthetic stale")]:
        arm_result = study3["arm_summaries"][arm]
        rows.append([label, arm_result["claims"], arm_result["numeric_error"],
                     arm_result["exact_arm_seed_kept"] if arm != "placeholder" else "---",
                     arm_result["in_table_stale_seed_kept"]])
    table("wave-arm-counts.tex", ["Draft", "Claims", "Non-correct", "Draft match", "Donor match"], rows)


if __name__ == "__main__":
    main()
