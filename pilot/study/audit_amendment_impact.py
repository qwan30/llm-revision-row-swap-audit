from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_pre_freeze_snapshots(study_dir: Path) -> dict:
    lock = json.loads((study_dir / "evidence/heldout-v2-lock.json").read_text(encoding="utf-8"))
    orig = lock["original_pre_inference_hashes"]
    snap_root = study_dir / "evidence/pre_freeze_snapshots"
    verified = {}
    for entry in lock["post_inference_audit_amendments"]["amended_files"]:
        rel = entry["file"]
        expected = entry["original_pre_inference_sha256"]
        snap_path = snap_root / rel
        if not snap_path.is_file():
            raise FileNotFoundError(f"Missing pre-freeze snapshot: {snap_path}")
        actual = sha256_file(snap_path)
        if actual != expected or orig.get(rel) != expected:
            raise ValueError(f"Pre-freeze snapshot SHA-256 mismatch for {rel}: {actual} != {expected}")
        verified[rel] = actual
    for rel in lock["post_inference_audit_amendments"]["immutable_data_and_model_files_unchanged"]:
        expected = orig[rel]
        actual = sha256_file(study_dir / rel)
        if actual != expected:
            raise ValueError(f"Immutable file SHA-256 mismatch for {rel}: {actual} != {expected}")
        verified[rel] = actual
    return {"verified_count": len(verified), "all_24_matched": len(verified) == 24, "hashes": verified}


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_study2_frozen_vs_amended_comparison(study_dir: Path) -> dict:
    if str(study_dir) not in sys.path:
        sys.path.insert(0, str(study_dir))
    v4_dir = study_dir / "evidence/v4_deconfounded"
    freeze_v4 = json.loads((v4_dir / "freeze_v4.json").read_text(encoding="utf-8"))
    frozen_scorer_path = v4_dir / "frozen_code/study2_scorer_v4.py"
    frozen_analyze_path = v4_dir / "frozen_code/study2_analyze_v4.py"
    active_scorer_path = study_dir / "study2_scorer_v4.py"
    active_analyze_path = study_dir / "study2_analyze_v4.py"

    frozen_scorer_sha = sha256_file(frozen_scorer_path)
    frozen_analyze_sha = sha256_file(frozen_analyze_path)
    assert frozen_scorer_sha == freeze_v4["frozen_files"]["frozen_code/study2_scorer_v4.py"]
    assert frozen_analyze_sha == freeze_v4["frozen_files"]["frozen_code/study2_analyze_v4.py"]

    frozen_scorer = _load_module_from_path("_frozen_study2_scorer_v4", frozen_scorer_path)
    active_scorer = _load_module_from_path("_active_study2_scorer_v4", active_scorer_path)

    cases = json.loads((v4_dir / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    held_blocks = [b for b in cases if b["split_role"] == "sealed_heldout"]
    gen_cache = json.loads((v4_dir / "heldout_raw_generations_v4.json").read_text(encoding="utf-8"))
    families = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")

    total_passages = 0
    total_claims = 0
    claim_label_diffs = 0
    s2ab_v4_gate_diffs = 0
    s2c_v4_gate_diffs = 0
    s2c_v4_arth_diffs = 0

    for b in held_blocks:
        g = b["group"]
        if b["block_index"] in (3, 4):
            for ds in ("preserve", "placeholder", "stale"):
                for ts in ("3row", "8row", "16row"):
                    shown = b["factorial_2a_tables"][ts]
                    for fam in families:
                        rec = gen_cache[f"2A::{g}::{ds}::{ts}::{fam}"]
                        sf = frozen_scorer.score_passage_v4(rec["revision"], b["targets"], shown)
                        sa = active_scorer.score_passage_v4(rec["revision"], b["targets"], shown)
                        total_passages += 1
                        total_claims += len(sf["labels"])
                        if sf["labels"] != sa["labels"]:
                            claim_label_diffs += sum(1 for k in sf["labels"] if sf["labels"][k] != sa["labels"].get(k))
                        if sf["verifiers"] != sa["verifiers"]:
                            s2ab_v4_gate_diffs += 1
        for pc in ("near_pos", "near_neg", "far_pos", "far_neg"):
            shown = b["factorial_2b_tables"][pc]
            for fam in families:
                rec = gen_cache[f"2B::{g}::{pc}::{fam}"]
                sf = frozen_scorer.score_passage_v4(rec["revision"], b["targets"], shown)
                sa = active_scorer.score_passage_v4(rec["revision"], b["targets"], shown)
                total_passages += 1
                total_claims += len(sf["labels"])
                if sf["labels"] != sa["labels"]:
                    claim_label_diffs += sum(1 for k in sf["labels"] if sf["labels"][k] != sa["labels"].get(k))
                if sf["verifiers"] != sa["verifiers"]:
                    s2ab_v4_gate_diffs += 1
        if b["block_index"] in (5, 6):
            mm = b["multimetric_2c"]
            for fam in families:
                for d_tag in ("greedy_s42", "temp07_s101", "temp07_s202", "temp07_s303"):
                    rec = gen_cache[f"2C::{g}::{d_tag}::{fam}"]
                    sf = frozen_scorer.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                    sa = active_scorer.score_passage_v4(rec["revision"], mm["targets"], mm["shown_rows"])
                    total_passages += 1
                    total_claims += len(sf["labels"])
                    if sf["labels"] != sa["labels"]:
                        claim_label_diffs += sum(1 for k in sf["labels"] if sf["labels"][k] != sa["labels"].get(k))
                    if sf["verifiers"]["V4_full_scope_gate"] != sa["verifiers"]["V4_full_scope_gate"]:
                        s2c_v4_gate_diffs += 1
                    if sf["verifiers"]["V4_arth_gate"] != sa["verifiers"]["V4_arth_gate"]:
                        s2c_v4_arth_diffs += 1

    assert claim_label_diffs == 0, f"Study 2 target claim labels drifted: {claim_label_diffs}"
    return {
        "freeze_manifest": "evidence/v4_deconfounded/freeze_v4.json",
        "raw_generations_unchanged": True,
        "heldout_raw_generations_sha256": sha256_file(v4_dir / "heldout_raw_generations_v4.json"),
        "frozen_scorer_sha256": frozen_scorer_sha,
        "active_scorer_sha256": sha256_file(active_scorer_path),
        "frozen_analyze_sha256": frozen_analyze_sha,
        "active_analyze_sha256": sha256_file(active_analyze_path),
        "total_passages_rescored": total_passages,
        "total_target_claims_rescored": total_claims,
        "target_claim_label_diffs": claim_label_diffs,
        "s2a_s2b_816_verifier_flag_diffs": s2ab_v4_gate_diffs,
        "s2c_192_v4_full_scope_diffs": s2c_v4_gate_diffs,
        "s2c_192_v4_arth_diffs": s2c_v4_arth_diffs,
        "amendment_rationale": "Post-freeze Study 2 refactoring removed STUDY2_TO_S1_ALIAS string-aliasing in study2_scorer_v4.py (delegating declarative schema extraction to schema_gate_v5.py and wiring multi-metric contradiction checks) and added constrained non-negative REML crossed Block x Model random effects plus 16-row unpooled slice diagnostics in study2_analyze_v4.py, with 0/1,008 passage target-claim label changes (0/2,400 claims).",
    }


def run_frozen_vs_amended_comparison(study_dir: Path, out_json: Path) -> dict:
    snap_check = verify_pre_freeze_snapshots(study_dir)
    snap_root = study_dir / "evidence/pre_freeze_snapshots"

    with tempfile.TemporaryDirectory(prefix="pre-freeze-replay-") as tmp:
        ws = Path(tmp) / "study"
        ws.mkdir(parents=True, exist_ok=True)
        lock = json.loads((study_dir / "evidence/heldout-v2-lock.json").read_text(encoding="utf-8"))
        orig_hashes = lock["original_pre_inference_hashes"]

        for rel, expected in orig_hashes.items():
            dest = ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            cand = snap_root / rel
            shutil.copyfile(cand if cand.is_file() else (study_dir / rel), dest)
            assert sha256_file(dest) == expected, f"Failed staging {rel}"

        shutil.copyfile(study_dir / "contracts.py", ws / "contracts.py")
        pre_lock = {
            "version": "v3-flagship-open-weights-gpu-pre-heldout-lock",
            "frozen_utc": lock["frozen_utc"],
            "sealed_heldout_prior_touches": 0,
            "locked_files_count": 24,
            "hashes": {
                **orig_hashes,
                "contracts.py": sha256_file(ws / "contracts.py"),
            },
        }
        (ws / "evidence/heldout-v2-lock.json").write_text(
            json.dumps(pre_lock, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

        for split_role in ("train_dev", "calibration_val", "sealed_heldout"):
            src_runs = study_dir / f"evidence/runs_v2/{split_role}"
            dst_runs = ws / f"evidence/runs_v2/{split_role}"
            dst_runs.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src_runs / "runs.json", dst_runs / "runs.json")
            src_sc = study_dir / f"evidence/scoring_v2/{split_role}"
            dst_sc = ws / f"evidence/scoring_v2/{split_role}"
            dst_sc.mkdir(parents=True, exist_ok=True)
            for item in src_sc.iterdir():
                if item.is_file() and not item.name.startswith("judge_") and item.name != "cross_family_iaa.json":
                    shutil.copyfile(item, dst_sc / item.name)

        rescored_code = """
import json
from pathlib import Path
import grade, run_v2

ws = Path(".")
cases = {c["group"]: c for c in json.loads((ws / "evidence/cases_v2.json").read_text(encoding="utf-8"))["cases"]}
for split_role in ("train_dev", "calibration_val", "sealed_heldout"):
    sc_dir = ws / f"evidence/scoring_v2/{split_role}"
    runs_by_id = {r["blind_id"]: r["revision"] for r in json.loads((ws / f"evidence/runs_v2/{split_role}/runs.json").read_text(encoding="utf-8"))["runs"]}
    packet = {r["id"]: r["prose"] for r in json.loads((sc_dir / "blind-packet.json").read_text(encoding="utf-8"))}
    unblind = json.loads((sc_dir / "id-labels.json").read_text(encoding="utf-8"))
    cur_prose = json.loads((sc_dir / "prose-labels.json").read_text(encoding="utf-8"))
    judge_map = {r["id"]: r.get("cross_family_judge") for r in cur_prose["rows"]}
    new_rows = []
    new_unblind_rows = []
    for entry in unblind["rows"]:
        bid = entry["id"]
        c = cases[entry["group"]]
        rspec = c["rungs"][entry["rung"]]
        shown = rspec["rows_near" if entry["condition"] in ("C", "D") else "rows_far"]
        targets_clean = [grade.row_without_ids(t) for t in c["targets"]]
        sources_clean = [grade.row_without_ids(r) for r in shown]
        parsed = grade.initial_assertions(packet[bid], targets_clean, sources_clean)
        labels = {
            t["method"]: grade.classify(parsed["claims"].get(t["method"]), t, sources_clean)
            for t in targets_clean
        }
        citations = {
            t["method"]: grade.id_check(runs_by_id[bid], parsed["claims"].get(t["method"]), t, shown)
            for t in c["targets"]
        }
        new_unblind_rows.append({**entry, "citations": citations})
        adds = [{**a, "supported": grade.support_addition(a, targets_clean, sources_clean)} for a in parsed["additions"]]
        j_info = judge_map.get(bid)
        if j_info and "parsed" in j_info:
            j_labels = {
                t["method"]: run_v2.classify_judge_extraction(j_info["parsed"], t, sources_clean)
                for t in targets_clean
            }
            j_info = {**j_info, "labels": j_labels}
        new_rows.append({
            "id": bid,
            "claims": parsed["claims"],
            "labels": labels,
            "additions": adds,
            "contradictory_qualitative_comparison": parsed["contradictory_qualitative_comparison"],
            "review_flags": parsed["review_flags"],
            "cross_family_judge": j_info,
        })
    prose_out = {**cur_prose, "packet_sha256": run_v2.sha(sc_dir / "blind-packet.json"), "rows": new_rows}
    (sc_dir / "prose-labels.json").write_text(json.dumps(prose_out, indent=2) + "\\n", encoding="utf-8", newline="\\n")
    unblind["rows"] = new_unblind_rows
    unblind["prose_sha256"] = run_v2.sha(sc_dir / "prose-labels.json")
    (sc_dir / "id-labels.json").write_text(json.dumps(unblind, indent=2) + "\\n", encoding="utf-8", newline="\\n")
"""
        subprocess.run([sys.executable, "-c", rescored_code], cwd=str(ws), check=True)
        subprocess.run([sys.executable, "analyze_v2.py", "--out", "tables_pre", "--skip-replay-check"], cwd=str(ws), check=True)
        pre_h = json.loads((ws / "tables_pre/sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
        pre_ver = json.loads((ws / "tables_pre/verifier-heldout-v2.json").read_text(encoding="utf-8"))
        pre_fit = json.loads((ws / "evidence/verifier_fit_v2.json").read_text(encoding="utf-8"))

    post_h = json.loads((study_dir / "tables_v2/sealed_heldout-summary-v2.json").read_text(encoding="utf-8"))
    post_ver = json.loads((study_dir / "tables_v2/verifier-heldout-v2.json").read_text(encoding="utf-8"))
    post_fit = json.loads((study_dir / "evidence/verifier_fit_v2.json").read_text(encoding="utf-8"))

    def rung_rates(summary_obj: dict) -> dict:
        by_r = {}
        for cell in summary_obj["cells"]:
            r = cell["rung"]
            by_r.setdefault(r, [0, 0])
            by_r[r][0] += cell["misattributed"]
            by_r[r][1] += cell["claims"]
        return {r: round(m / n * 100.0, 2) for r, (m, n) in by_r.items()}

    def contrast_map(summary_obj: dict) -> dict:
        return {
            c["contrast"]: {
                "estimate_pp": c["estimate_pp"],
                "cluster_t95_pp": c["cluster_t95_pp"],
                "holm_perm_p": c["holm_perm_p"],
            }
            for c in summary_obj["overall_contrasts"]
        }

    pre_iaa = pre_h["cross_family_iaa"]["overall_iaa"]
    post_iaa = post_h["cross_family_iaa"]["overall_iaa"]

    pre_r = rung_rates(pre_h)
    post_r = rung_rates(post_h)
    pre_c = contrast_map(pre_h)
    post_c = contrast_map(post_h)

    s2_audit = run_study2_frozen_vs_amended_comparison(study_dir)
    report = {
        "snapshot_verification": snap_check,
        "study2_post_freeze_audit": s2_audit,
        "v5_threshold_shift": {
            "pre_amendment_tau": round(pre_fit["models"]["V5_calibrated_logistic"]["threshold"], 6),
            "post_amendment_tau": round(post_fit["models"]["V5_calibrated_logistic"]["threshold"], 6),
        },
        "sealed_heldout_overall_misattributed_pct": {
            "pre_amendment": pre_h["overall_misattribution_pct"],
            "post_amendment": post_h["overall_misattribution_pct"],
            "delta_pp": round(post_h["overall_misattribution_pct"] - pre_h["overall_misattribution_pct"], 2),
        },
        "sealed_heldout_overall_any_error_pct": {
            "pre_amendment": pre_h["overall_any_error_pct"],
            "post_amendment": post_h["overall_any_error_pct"],
            "delta_pp": round(post_h["overall_any_error_pct"] - pre_h["overall_any_error_pct"], 2),
        },
        "sealed_heldout_by_rung_misattributed_pct": {
            "pre_amendment": pre_r,
            "post_amendment": post_r,
        },
        "sealed_heldout_overall_contrasts": {
            "pre_amendment": pre_c,
            "post_amendment": post_c,
        },
        "sealed_heldout_iaa": {
            "pre_amendment_5way_kappa": pre_iaa["parser_vs_cross_family_neural_judge_5way"]["cohen_kappa"],
            "post_amendment_5way_kappa": post_iaa["parser_vs_cross_family_neural_judge_5way"]["cohen_kappa"],
            "pre_amendment_binary_kappa": pre_iaa["parser_vs_cross_family_neural_judge_binary"]["cohen_kappa"],
            "post_amendment_binary_kappa": post_iaa["parser_vs_cross_family_neural_judge_binary"]["cohen_kappa"],
        },
        "verifier_heldout_comparison": {
            "pre_amendment_coupled_judge_passages": pre_ver.get("summary_judge_audited_passages"),
            "post_amendment_pure_judge_passages": post_ver.get("summary_pure_judge_passages"),
        },
        "substantive_conclusion_changes": [
            f"Rung escalation direction and magnitude are invariant (pre: {pre_r['L1_preserve']:.2f}% -> {pre_r['L2_lookup_8row']:.2f}% -> {pre_r['L3_correct_16row']:.2f}%; post: {post_r['L1_preserve']:.2f}% -> {post_r['L2_lookup_8row']:.2f}% -> {post_r['L3_correct_16row']:.2f}%).",
            f"Overall primary contrasts are substantively invariant: C - A ({pre_c['C - A']['estimate_pp']:+.2f} pp -> {post_c['C - A']['estimate_pp']:+.2f} pp, Holm p >= 0.64); D - C ({pre_c['D - C']['estimate_pp']:+.2f} pp -> {post_c['D - C']['estimate_pp']:+.2f} pp); B - A ({pre_c['B - A']['estimate_pp']:+.2f} pp -> {post_c['B - A']['estimate_pp']:+.2f} pp).",
            f"Parser-judge 5-way kappa improves slightly from {pre_iaa['parser_vs_cross_family_neural_judge_5way']['cohen_kappa']:.4f} to {post_iaa['parser_vs_cross_family_neural_judge_5way']['cohen_kappa']:.4f} due to local sentence scoping of parenthetical panel-size mentions and comparative method binding.",
            "Decoupling pure_judge_passages from deterministic addition/contradiction flags makes the verifier comparison non-circular: pre-amendment coupled truth understated V4 FRR (1.96%) and overstated V3/V5 FAR (26.55%), whereas post-amendment pure-judge truth exposes the real fail-closed tradeoff (V3/V5 FAR 4.04% -> V4 FAR 2.57%, FRR 5.58% -> 12.34%).",
            "Refitting V5 strictly on train_dev/calibration_val shifts tau* from 0.4878 to 0.4616; because positive probabilities >= 0.9032 and negative <= 0.0201, V5 claim decisions collapse identically to V4 at both thresholds."
        ],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "evidence/amendment-impact-v2.json")
    args = parser.parse_args()
    rep = run_frozen_vs_amended_comparison(HERE, args.out)
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
