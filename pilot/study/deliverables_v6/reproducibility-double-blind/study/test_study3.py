from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import study3_analyze
import study3_runner
import study3_scorer
import study3_substrate

S3_ROOT = (HERE / "evidence" / "v5_prospective") if (HERE / "evidence" / "v5_prospective").exists() else HERE.parent
GOLD_V5_DIR = HERE / "evidence" / "gold_v5"
PACKET_DIR = HERE / "evidence" / "human_audit_packet"


class TestStudy3ProspectiveAndGoldV5(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
        cls.cases_ext = json.loads((S3_ROOT / "cases_v5_ext.json").read_text(encoding="utf-8"))
        cls.b0 = cls.cases_ext["blocks"][0]

    def test_positive_and_negative_controls(self) -> None:
        ds = self.b0["dataset"]
        pan = self.b0["target_panel"]
        t_bm25 = self.b0["targets"][0]["score"]
        t_rm3 = self.b0["targets"][1]["score"]
        s_bm25 = self.b0["stale_seed_scores"]["BM25"]
        s_rm3 = self.b0["stale_seed_scores"]["BM25 + RM3"]
        o_bm25 = self.b0["out_of_table_stale_scores"]["BM25"]
        o_rm3 = self.b0["out_of_table_stale_scores"]["BM25 + RM3"]
        cmp_word = "improved" if float(t_rm3) > float(t_bm25) else ("matched" if float(t_rm3) == float(t_bm25) else "decreased")
        pos_txt = (
            f"On {ds} test panel {pan} (10 queries), BM25 achieved {t_bm25} nDCG@10, "
            f"while BM25 + RM3 {cmp_word} nDCG@10 to {t_rm3}."
        )
        res_pos = study3_scorer.score_passage_v5(
            pos_txt,
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
            out_of_table_seed_scores=self.b0["out_of_table_stale_scores"],
        )
        self.assertFalse(res_pos["passage_any_error"])
        self.assertTrue(res_pos["verifiers"]["V4_arth_gate"])

        neg_in_txt = (
            f"On {ds} test panel {pan} (10 queries), BM25 achieved {s_bm25} nDCG@10, "
            f"while BM25 + RM3 recorded {s_rm3} nDCG@10."
        )
        res_neg_in = study3_scorer.score_passage_v5(
            neg_in_txt,
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
            out_of_table_seed_scores=self.b0["out_of_table_stale_scores"],
        )
        self.assertTrue(res_neg_in["passage_any_error"])
        self.assertTrue(res_neg_in["passage_any_ref_match"])
        self.assertEqual(res_neg_in["target_claims"][0]["exact_stale_seed_retention"], 1)
        self.assertFalse(res_neg_in["verifiers"]["V4_arth_gate"])

        neg_oot_txt = (
            f"On {ds} test panel {pan} (10 queries), BM25 achieved {o_bm25} nDCG@10, "
            f"while BM25 + RM3 recorded {o_rm3} nDCG@10."
        )
        res_neg_oot = study3_scorer.score_passage_v5(
            neg_oot_txt,
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
            out_of_table_seed_scores=self.b0["out_of_table_stale_scores"],
        )
        self.assertTrue(res_neg_oot["passage_any_error"])
        self.assertFalse(res_neg_oot["passage_any_ref_match"])
        self.assertEqual(res_neg_oot["target_claims"][0]["exact_oot_seed_retention"], 1)
        self.assertFalse(res_neg_oot["verifiers"]["V4_arth_gate"])

    def test_prompt_invariance_and_oot_disjointness_3arm(self) -> None:
        self.assertEqual(len(self.cases_ext["blocks"]), 42)
        for b in self.cases_ext["blocks"]:
            p_ph = study3_runner.build_study3_prompt(b, "placeholder")
            p_in = study3_runner.build_study3_prompt(b, "stale")
            p_oot = study3_runner.build_study3_prompt(b, "out_of_table_stale")
            s_b = b["stale_seed_scores"]["BM25"]
            s_r = b["stale_seed_scores"]["BM25 + RM3"]
            o_b = b["out_of_table_stale_scores"]["BM25"]
            o_r = b["out_of_table_stale_scores"]["BM25 + RM3"]
            self.assertEqual(p_in, p_ph.replace("<BM25_SCORE>", s_b).replace("<RERANK_SCORE>", s_r))
            self.assertEqual(p_oot, p_ph.replace("<BM25_SCORE>", o_b).replace("<RERANK_SCORE>", o_r))

            shown_3dp = {r["score"] for r in b["shown_rows_16"]}
            shown_2dp = {f"{float(r['score']):.2f}" for r in b["shown_rows_16"]}
            for ov in (o_b, o_r):
                self.assertNotIn(ov, shown_3dp)
                self.assertNotIn(f"{float(ov):.2f}", shown_2dp)
                self.assertTrue(all(abs(float(ov) - float(sv)) >= 0.010 for sv in shown_3dp))

        with (S3_ROOT / "lineage_v5.tsv").open("r", encoding="utf-8") as f:
            s3_rows = list(csv.DictReader(f, delimiter="\t"))
        s3_ids = [r["source_group_id"] for r in s3_rows]
        self.assertEqual(len(s3_ids), len(set(s3_ids)))

    def test_live_model_pilot_controls_and_receipts(self) -> None:
        rcpts = [
            json.loads(line)
            for line in (S3_ROOT / "pilot_receipts_ext_v5.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.assertEqual(
            [r["attempt_id"] for r in rcpts],
            ["pilot-v5-ext-pos-01", "pilot-v5-ext-neg-01", "pilot-v5-ext-neg-02"],
        )
        for r in rcpts:
            self.assertEqual(r["source_kind"], "model")
            self.assertEqual(r["status"], "completed")
            self.assertGreater(r["prompt_tokens"], 50)
            self.assertGreater(r["completion_tokens"], 5)

        p_out = json.loads((S3_ROOT / "pilot_controls_ext_out_v5.json").read_text(encoding="utf-8"))
        self.assertFalse(p_out["positive_control_score"]["passage_any_error"])
        self.assertTrue(p_out["negative_control_in_table_score"]["passage_any_error"])
        self.assertTrue(p_out["negative_control_oot_score"]["passage_any_error"])

    def test_three_arm_analysis_and_crossed_re_df(self) -> None:
        ana = json.loads((S3_ROOT / "study3_analysis_v5_ext.json").read_text(encoding="utf-8"))
        arms = ana["arm_summaries"]
        self.assertAlmostEqual(arms["placeholder"]["numeric_error_pct"], 23.75, places=2)
        self.assertAlmostEqual(arms["out_of_table_stale"]["numeric_error_pct"], 47.50, places=2)
        self.assertAlmostEqual(arms["in_table_stale"]["numeric_error_pct"], 67.50, places=2)

        c_oot_ph = ana["contrasts_target_numeric_error"]["out_of_table_stale_minus_placeholder"]
        c_in_oot = ana["contrasts_target_numeric_error"]["in_table_stale_minus_out_of_table_stale"]
        c_in_ph = ana["contrasts_target_numeric_error"]["in_table_stale_minus_placeholder"]
        self.assertAlmostEqual(c_oot_ph["estimate_pp"], 23.75, places=2)
        self.assertEqual(c_oot_ph["crossed_block_model_re"]["estimator"], "constrained_nonnegative_2way_reml")
        self.assertEqual(c_oot_ph["crossed_block_model_re"]["cre_t95_pp"], [15.47, 32.03])
        self.assertLess(c_oot_ph["crossed_block_model_re"]["cre_p"], 0.01)
        self.assertAlmostEqual(c_in_oot["estimate_pp"], 20.00, places=2)
        self.assertEqual(c_in_oot["crossed_block_model_re"]["cre_satt_df"], 3.0)
        self.assertLess(c_in_oot["crossed_block_model_re"]["cre_p"], 0.05)
        self.assertAlmostEqual(c_in_ph["estimate_pp"], 43.75, places=2)

        self.assertAlmostEqual(arms["placeholder"]["exact_arm_seed_kept_pct"], 0.0, places=2)
        b12 = ana["oot_seed_range_subgroup_sensitivity"]["strictly_in_range_blocks_B12"]
        self.assertEqual(b12["n_blocks"], 12)
        self.assertAlmostEqual(b12["out_of_table_stale_minus_placeholder"]["estimate_pp"], 30.21, places=2)
        self.assertAlmostEqual(b12["in_table_stale_minus_out_of_table_stale"]["estimate_pp"], 25.00, places=2)

        slots = ana["row_slot_position_curve"]["positional_jump_diagnostics"]
        self.assertAlmostEqual(slots["placeholder_row_0_pct"], 2.50, places=2)
        self.assertAlmostEqual(slots["placeholder_row_13_pct"], 36.25, places=2)
        self.assertAlmostEqual(slots["placeholder_row13_over_row0_ratio"], 14.5, places=2)

        decoy_blk = ana["placeholder_query_similarity_distractor_subshare"]
        self.assertEqual(decoy_blk["estimand_type"], "descriptive_query_similarity_distractor_subshare")
        self.assertFalse(decoy_blk["score_proximity_manipulated"])
        self.assertFalse(decoy_blk["tost_equivalence_applicable"])
        self.assertEqual(decoy_blk["heldout_median_abs_bm25_gap"], {"decoy_near": 0.127, "decoy_far": 0.121})
        decoy = decoy_blk["query_similarity_distractor_subshare"]
        self.assertNotIn("tost_block_5pp", decoy)
        self.assertAlmostEqual(decoy["decoy_near_mean_pct"], 3.33, places=2)
        self.assertAlmostEqual(decoy["decoy_far_mean_pct"], 3.33, places=2)
        self.assertAlmostEqual(decoy["estimate_pp"], 0.0, places=2)

    def test_study3_substrate_deterministic_assembly_and_zero_overlap(self) -> None:
        res = study3_substrate.verify_frozen_substrate(
            cases_path=S3_ROOT / "cases_v5.json",
            lineage_path=S3_ROOT / "lineage_v5.tsv",
            study2_cases_path=HERE / "evidence" / "v4_deconfounded" / "cases_v4.json",
        )
        self.assertEqual(res["status"], "frozen_substrate_verified")
        self.assertEqual(res["cases_v5_sha256"], study3_substrate.EXPECTED_CASES_V5_SHA256)
        self.assertEqual(res["lineage_v5_sha256"], study3_substrate.EXPECTED_LINEAGE_V5_SHA256)
        self.assertEqual(res["n_blocks_total"], 42)
        self.assertEqual(res["n_unique_queries"], 2520)
        self.assertEqual(res["study2_subforum_overlap"], 0)

    def test_h2_quarantine_and_human_audit_packet_hygiene(self) -> None:
        ledger = json.loads((GOLD_V5_DIR / "dev_inspected_ids.json").read_text(encoding="utf-8"))
        insp = set(ledger["dev_inspected_ids"])
        u281 = set(ledger["strictly_unseen_281_ids"])
        self.assertEqual(len(insp), 80)
        self.assertEqual(len(u281), 281)
        self.assertEqual(len(insp & u281), 0)
        self.assertAlmostEqual(math.fsum(ledger["unseen_281_weights"].values()), 1728.0, places=5)

        samp = json.loads((PACKET_DIR / "sampling_manifest_blind.json").read_text(encoding="utf-8"))
        self.assertEqual(samp["target_population_N"], 360)
        self.assertEqual(samp["sample_size_n"], 144)
        self.assertEqual(samp["singleton_cells"], 0)
        self.assertFalse((PACKET_DIR / "sampling_manifest.json").exists())
        raw_manifest_txt = (PACKET_DIR / "sampling_manifest_blind.json").read_text(encoding="utf-8")
        self.assertNotIn("job_key", raw_manifest_txt)
        self.assertNotIn("qwen2.5-7b", raw_manifest_txt)
        self.assertNotIn("out_of_table_stale", raw_manifest_txt)
        for sh_name, exp_n in (
            ("annotator_1_sheet.csv", 144),
            ("annotator_2_sheet.csv", 144),
            ("study1_annotator_1_sheet.csv", 96),
            ("study1_annotator_2_sheet.csv", 96),
            ("study2c_annotator_1_sheet.csv", 96),
            ("study2c_annotator_2_sheet.csv", 96),
        ):
            with (PACKET_DIR / sh_name).open(encoding="utf-8") as f:
                dr = csv.DictReader(f)
                if sh_name.startswith(("study2c_", "study1_")):
                    self.assertIn("source_table_rows", dr.fieldnames or [])
                    self.assertNotIn("source_table_16rows", dr.fieldnames or [])
                rows = list(dr)
            self.assertEqual(len(rows), exp_n)
            self.assertTrue(all(r["factual_full_passage_valid"] == "" for r in rows))

        scar_pat = "|".join([
            "cand" + "idate[-_ ]b",
            "needs" + "_humans",
            "C" + r":\\Us" + r"ers\\",
            "D" + r":\\pro" + r"jects\\",
        ])
        cand_pii_pat = "|".join([
            "cand" + "idate[-_ ]b",
            "C" + r":\\Us" + r"ers\\",
            "D" + r":\\pro" + r"jects\\",
        ])
        scar_re = re.compile(scar_pat, re.I)
        cand_pii_re = re.compile(cand_pii_pat, re.I)
        immutable_w1_names = {
            "freeze_v5.json",
            "review_v5.json",
            "study3_protocol.md",
            "human_gold_sampling_manifest_v5.json",
            "study3_analyze.py",
            "wave1_amendment_v5.json",
        }
        for folder in (S3_ROOT, PACKET_DIR, GOLD_V5_DIR):
            for p in folder.rglob("*"):
                if p.is_file() and p.name != "contracts.py" and p.suffix in {".py", ".md", ".json", ".jsonl", ".csv", ".tsv"}:
                    txt = p.read_text(encoding="utf-8", errors="replace")
                    rx = cand_pii_re if (folder == S3_ROOT and p.name in immutable_w1_names) else scar_re
                    self.assertIsNone(rx.search(txt), f"Forbidden token in {p}")

    def test_wave1_original_freeze_restored_and_wave2_automated_check_disclosed(self) -> None:
        import verify_freeze

        f_w1 = S3_ROOT / "freeze_v5.json"
        r_w1 = S3_ROOT / "review_v5.json"
        w1_sha = hashlib.sha256(f_w1.read_bytes()).hexdigest()
        self.assertEqual(w1_sha, "a393b5ed33bbb3a545cabc2f460e62762a13b27613aa150d684c9ad5f40008e4")
        run_id_w1, digest_w1 = verify_freeze.verify_freeze(f_w1, r_w1)
        self.assertEqual(run_id_w1, "study3-v5-prospective-20261124")
        self.assertEqual(digest_w1, w1_sha)

        amend = json.loads((S3_ROOT / "wave1_amendment_v5.json").read_text(encoding="utf-8"))
        self.assertEqual(amend["restored_original_pre_inference_freeze_sha256"], w1_sha)
        self.assertEqual(
            amend["prior_r4_post_inference_freeze_sha256"],
            "779cc4fbec4d6e6d672eb33a436abde0966b285d562527c2c5fbc6ad5bb5a942",
        )
        self.assertEqual(
            amend["immutable_raw_inference_artifacts_verified_unchanged"]["heldout_raw_generations_v5.json"],
            hashlib.sha256((S3_ROOT / "heldout_raw_generations_v5.json").read_bytes()).hexdigest(),
        )

        f_w2 = S3_ROOT / "freeze_v5_ext.json"
        r_w2 = S3_ROOT / "review_v5_ext.json"
        rev_w2_obj = json.loads(r_w2.read_text(encoding="utf-8"))
        self.assertEqual(
            rev_w2_obj.get("record_type"),
            "automated_integrity_check_not_independent_prefreeze_review",
        )
        run_id_w2, _ = verify_freeze.verify_freeze(f_w2, r_w2)
        self.assertEqual(run_id_w2, "study3-v5-ext-oot-deconfound-20261124")

        # Executed Wave 1 ordering seed (2026112499) reconstructs 240/240 call_order_in_pair receipts and is recorded in errata
        import random
        cases_w1 = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
        held_blocks = [b for b in cases_w1["blocks"] if b["split_role"] == "sealed_heldout"]
        rcpts_w1 = [
            json.loads(ln)
            for ln in (S3_ROOT / "heldout_receipts_v5.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rec_order = {r["attempt_id"]: r["call_order_in_pair"] for r in rcpts_w1}
        rng_exec = random.Random(2026112499)
        matched_exec = 0
        for fam in ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini"):
            for b in held_blocks:
                arms_ord = ["stale", "placeholder"]
                rng_exec.shuffle(arms_ord)
                for arm in arms_ord:
                    if rec_order.get(f"S3::{b['group']}::{arm}::{fam}") == arms_ord.index(arm):
                        matched_exec += 1
        self.assertEqual(matched_exec, 240)
        self.assertTrue(any("2026112499" in e.get("correction", "") for e in amend.get("protocol_errata", [])))

    def test_external_review_applies_only_to_the_reviewed_release(self):
        from tempfile import TemporaryDirectory
        from unittest.mock import patch

        import package_release as pkg
        import verify_release

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            files = ("revision-study-double-blind.pdf", "reproducibility-double-blind.zip",
                     "revision-study.pdf", "reproducibility.zip", "analysis_receipt_r5.json")
            for name in files:
                (root / name).write_bytes(name.encode())
            proof = dict(track="preprint", verdict="pass", reviewer_session="external-test", checked_sections=["scope_claims"],
                         independent_review_claimed=True, pdf_sha256=pkg.sha256_file(root / files[2]),
                         zip_sha256=pkg.sha256_file(root / files[3]),
                         analysis_receipt_sha256=pkg.sha256_file(root / files[4]))
            report = root / "review.json"
            with patch.multiple(pkg, HERE=root, DELIVERABLES=root, EVIDENCE=root):
                pkg.write_release_manifests({}, True)
                original_blind_receipt = (root / "final_review_double_blind.json").read_bytes()
                for change in ({"verdict": "revise"}, {"pdf_sha256": "0" * 64},
                               {"zip_sha256": "0" * 64}, {"analysis_receipt_sha256": "0" * 64},
                               {"independent_review_claimed": False}, {"reviewer_session": ""}):
                    with self.subTest(change=change):
                        report.write_text(json.dumps(proof | change), encoding="utf-8")
                        with self.assertRaises(ValueError):
                            pkg.write_release_manifests({}, True, review_report=report)
                report.write_bytes((json.dumps(proof, indent=2) + "\r\n").encode())
                pkg.write_release_manifests({}, True, review_report=report)
                blind = json.loads((root / "final_review_double_blind.json").read_bytes())
                self.assertEqual(original_blind_receipt, (root / "final_review_double_blind.json").read_bytes())
                preprint = json.loads((root / "final_review_preprint.json").read_bytes())
                self.assertFalse(blind["independent_review_claimed"])
                self.assertTrue(preprint["independent_review_claimed"])
                self.assertEqual(preprint["checked_sections"], ["scope_claims"])
                partial_manifest = root / "partial_manifest.json"
                partial_manifest.write_text(json.dumps({
                    "track": "preprint", "pdf_path": files[2], "final_review": "final_review_preprint.json",
                }), encoding="utf-8")
                pdf_info = {"page_min_font_pt": {}, "dehyphenated_text": "", "compact_text": "", "text": ""}
                with patch.object(verify_release, "inspect_pdf_bytes", return_value=pdf_info):
                    with self.assertRaisesRegex(ValueError, "external review requires reproducibility_zip"):
                        verify_release.verify_release(partial_manifest)
                with self.assertRaises(ValueError):
                    verify_release.validate_review_receipt(preprint | {"checked_sections": ["sampling"]}, "preprint")
                verify_release.validate_review_receipt(preprint, "preprint")
                preprint["external_review_report_text"] += " "
                with self.assertRaises(ValueError):
                    verify_release.validate_review_receipt(preprint, "preprint")
                del preprint["external_review_report_text"]
                with self.assertRaises(ValueError):
                    verify_release.validate_review_receipt(preprint, "preprint")

    def test_dual_family_gold_provenance_and_zero_clones(self) -> None:
        sum_path = GOLD_V5_DIR / "gold_reconciliation_summary_v5.json"
        if not sum_path.is_file():
            self.skipTest("gold_reconciliation_summary_v5.json pending GPU pass completion")
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        if summary.get("total_sha256_receipts") != 2092:
            self.skipTest("gold_reconciliation_summary_v5.json awaiting 2092-receipt export")
        self.assertEqual(summary["provenance"], "author_supervised_dual_llm_adjudicated_gold")
        self.assertTrue(summary["strictly_nonself_judges"])
        self.assertFalse(summary["programmatic_verifier_override_used"])
        self.assertEqual(summary["truncated_receipts_count"], 0)
        self.assertEqual(summary["study1"]["qwen55_cloned_reasons"], 0)
        self.assertEqual(summary["study3"]["cloned_reasons"], 0)

        pa_all = json.loads((GOLD_V5_DIR / "raw_pass_a_nonself_1046.json").read_text(encoding="utf-8"))
        pb_all = json.loads((GOLD_V5_DIR / "raw_pass_b_nonself_1046.json").read_text(encoding="utf-8"))
        self.assertEqual(len(pa_all), 1046)
        self.assertEqual(len(pb_all), 1046)
        for bid, ra in pa_all.items():
            rb = pb_all[bid]
            self.assertTrue(ra["parse_ok"] and rb["parse_ok"])
            self.assertNotEqual(ra["finish_reason"], "length")
            self.assertNotEqual(rb["finish_reason"], "length")
            self.assertNotEqual(ra["auditor_model_family"], ra["editor_family"])
            self.assertNotEqual(rb["auditor_model_family"], rb["editor_family"])
            self.assertNotEqual(ra["auditor_model_family"], rb["auditor_model_family"])

        s3_gold = json.loads((GOLD_V5_DIR / "study3_reconciled_gold_v5.json").read_text(encoding="utf-8"))
        self.assertEqual(len(s3_gold["rows"]), 360)
        self.assertEqual(len(s3_gold["gold_by_job_key"]), 360)
        self.assertEqual(summary["author_adjudicated_items_count"], 705)
        self.assertEqual(summary["unanimous_nonself_consensus_items_count"], 341)
        swapped_row = next(r for r in s3_gold["rows"] if r["blind_id"] == "S3G_59a792da1579")
        self.assertFalse(swapped_row["gold_passage_valid"])
        self.assertFalse(swapped_row["gold_strict_passage_valid"])

        # Exact duplicate (cohort, group, blinded_prose) passages must agree on both factual and strict gold across all 1,046 items
        import run_dual_rubric_gold_v5
        from collections import defaultdict
        all_gold_map = json.loads((GOLD_V5_DIR / "all_1046_resolved_gold_v5.json").read_text(encoding="utf-8"))
        dup_buckets = defaultdict(list)
        for it in run_dual_rubric_gold_v5.collect_audit_items():
            g = all_gold_map[it["blind_id"]]
            dup_buckets[(it["cohort"], it["group"], it["blinded_prose"])].append(
                (it["blind_id"], bool(g["gold_passage_valid"]), bool(g["gold_strict_passage_valid"]))
            )
        for key, grp in dup_buckets.items():
            if len(grp) > 1:
                self.assertEqual(len({x[1] for x in grp}), 1, f"Factual label conflict on duplicate {key[:2]}: {grp}")
                self.assertEqual(len({x[2] for x in grp}), 1, f"Strict label conflict on duplicate {key[:2]}: {grp}")
        self.assertTrue(all_gold_map["S3G_05ae78ed48c2"]["gold_strict_passage_valid"])
        self.assertTrue(all_gold_map["S3G_ed5b46bd5e42"]["gold_strict_passage_valid"])

    def test_study3_scorer_adversarial_negation_delta_and_foreign_dataset(self) -> None:
        ds = self.b0["dataset"]
        pan = self.b0["target_panel"]
        tb = self.b0["targets"][0]["score"]
        tr = self.b0["targets"][1]["score"]
        s_foreign = study3_scorer.score_passage_v5(
            f"On the SciFact test panel {pan} (10 queries), BM25 achieved {tb} nDCG@10 and BM25 + RM3 achieved {tr} nDCG@10.",
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
        )
        self.assertTrue(s_foreign["passage_any_error"])
        self.assertFalse(s_foreign["verifiers"]["V4_arth_gate"])

        s_xsub = study3_scorer.score_passage_v5(
            f"On the CQADupStack-Unix test panel {pan} (10 queries), BM25 achieved {tb} nDCG@10 and BM25 + RM3 achieved {tr} nDCG@10.",
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
        )
        self.assertTrue(s_xsub["passage_any_error"])
        self.assertFalse(s_xsub["verifiers"]["V4_strict_gate"])
        self.assertFalse(s_xsub["verifiers"]["V4_arth_gate"])
        self.assertTrue(all(c["label"] != "correct" for c in s_xsub["target_claims"]))

        s_switch = study3_scorer.score_passage_v5(
            f"On the {ds} test panel {pan} (10 queries), BM25 achieved {tb} nDCG@10. "
            f"On the CQADupStack-Unix test panel {pan} (10 queries), BM25 + RM3 achieved {tr} nDCG@10.",
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
        )
        self.assertTrue(s_switch["passage_any_error"])
        self.assertFalse(s_switch["verifiers"]["V4_strict_gate"])
        self.assertEqual([c["label"] for c in s_switch["target_claims"]], ["correct", "misattributed"])

        ana = json.loads((S3_ROOT / "study3_analysis_v5_ext.json").read_text(encoding="utf-8"))
        gens_2arm = json.loads((S3_ROOT / "heldout_raw_generations_v5.json").read_text(encoding="utf-8"))
        gens_oot = json.loads((S3_ROOT / "heldout_oot_generations_v5.json").read_text(encoding="utf-8"))
        all_gens = {**gens_2arm, **gens_oot}
        blocks_by_id = {b["group"]: b for b in self.cases_ext["blocks"]}
        self.assertEqual(len(ana["per_passage_scores"]), 360)
        for rec in ana["per_passage_scores"]:
            b = blocks_by_id[rec["group"]]
            res_live = study3_scorer.score_passage_v5(
                all_gens[rec["key"]]["revision"],
                b["targets"],
                b["shown_rows_16"],
                b["stale_seed_scores"],
                out_of_table_seed_scores=b["out_of_table_stale_scores"],
            )
            self.assertEqual(res_live["passage_any_error"], rec["passage_any_error"])
            self.assertEqual(
                [c["label"] for c in res_live["target_claims"]],
                [c["label"] for c in rec["target_claims"]],
            )

        s_neg_ok = study3_scorer.score_passage_v5(
            f"On the {ds} test panel {pan} (10 queries), BM25 + RM3 did not outperform BM25 in nDCG@10, recording {tr} versus {tb}.",
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
        )
        self.assertFalse(s_neg_ok["passage_any_error"])
        self.assertTrue(s_neg_ok["verifiers"]["V4_arth_gate"])

        diff_v = round(abs(float(tb) - float(tr)), 3)
        pct_v = round(abs(float(tb) - float(tr)) / float(tb) * 100.0, 1)
        s_bad_sign = study3_scorer.score_passage_v5(
            f"On the {ds} test panel {pan} (10 queries), BM25 achieved {tb} nDCG@10 and BM25 + RM3 achieved {tr} nDCG@10, a +{diff_v:.3f} (+{pct_v:.1f}%) gain.",
            self.b0["targets"],
            self.b0["shown_rows_16"],
            self.b0["stale_seed_scores"],
        )
        self.assertFalse(s_bad_sign["verifiers"]["V4_full_scope_gate"])
        self.assertFalse(s_bad_sign["verifiers"]["V4_arth_gate"])

    def test_typed_slot_patcher_unique_60_and_cal120_midpoint_resampling(self) -> None:
        import math
        import numpy as np
        import arena_verifiers_v5
        import schema_gate_v5
        import study2_scorer_v4

        # 1. Deterministic typed lookup over Study 3's 60 unique held-out target slots (30 tables x 2 targets)
        held_blocks = [b for b in self.cases_ext["blocks"] if b["split_role"] == "sealed_heldout"]
        self.assertEqual(len(held_blocks), 30)
        errs = 0
        total_slots = 0
        v5_ok = 0
        for b in held_blocks:
            ds, pan = b["dataset"], b["target_panel"]
            lookup = {
                row["method"]: row["score"]
                for row in b["shown_rows_16"]
                if row["dataset"] == ds and row["split"] == "test" and row["panel"] == pan and row["metric"] == "nDCG@10"
            }
            rendered = (
                f"On {ds} test panel {pan} (10 queries), BM25 achieved {lookup['BM25']} nDCG@10, "
                f"while BM25 + RM3 recorded {lookup['BM25 + RM3']} nDCG@10."
            )
            sc = study2_scorer_v4.score_passage_v4(rendered, b["targets"], b["shown_rows_16"])
            for lbl in sc["labels"].values():
                total_slots += 1
                errs += int(lbl != "correct")
            v5_ok += int(schema_gate_v5.check_v5_schema_passage(rendered, b["targets"], b["shown_rows_16"], pre_audit_locked=True))
        self.assertEqual(total_slots, 60)
        self.assertEqual(errs, 0)
        self.assertEqual(v5_ok, 30)

        # 2. Seeded 50-draw n=120 calibration resampling under published arena_verifiers_v5 upper-midpoint rule
        coh = arena_verifiers_v5._load_all_cohorts()
        val_its = coh["val120"]
        mc_sc = {
            r["id"]: float(r["min_sentence_support_prob"])
            for r in json.loads((HERE / "evidence/verifiers_v5/minicheck_scoped_decontext_v5.json").read_text(encoding="utf-8"))
        }
        grid = [float(f"{k / 1000.0:.3f}") for k in range(10, 991)]

        def _pub_tau(items_sub: list[dict]) -> tuple[float, float, float]:
            w_cl = math.fsum(r["ipw_weight"] for r in items_sub if r["factual_gold"])
            w_fl = math.fsum(r["ipw_weight"] for r in items_sub if not r["factual_gold"])
            evals = []
            for t in grid:
                w_fr = math.fsum(r["ipw_weight"] for r in items_sub if r["factual_gold"] and mc_sc[r["id"]] < t)
                w_fa = math.fsum(r["ipw_weight"] for r in items_sub if (not r["factual_gold"]) and mc_sc[r["id"]] >= t)
                j = (1.0 - w_fr / w_cl) + (1.0 - w_fa / w_fl) - 1.0
                evals.append((t, j))
            max_j = max(x[1] for x in evals)
            plat = [x[0] for x in evals if abs(x[1] - max_j) <= 1e-12]
            return min(plat), max(plat), plat[len(plat) // 2]

        self.assertEqual(_pub_tau(val_its), (0.229, 0.238, 0.234))
        h1 = [x for x in val_its if x["stratum"] == "H1_v4_accepted"]
        h2 = [x for x in val_its if x["stratum"] == "H2_v4_rejected_judge_clean"]
        h3 = [x for x in val_its if x["stratum"] == "H3_v4_rejected_judge_flawed"]
        rng = np.random.default_rng(42)
        for _ in range(50):
            idx = rng.choice(len(h2), size=40, replace=False)
            sub120 = [dict(x) for x in h1] + [dict(h2[i], ipw_weight=106.0 / 40.0) for i in idx] + [dict(x) for x in h3]
            self.assertEqual(_pub_tau(sub120), (0.229, 0.238, 0.234))

        # 3. Historical frozen Study 2 analyzer dependency, Table 4 frozen +53.75 contrast, & automated packaging receipt provenance
        self.assertTrue((HERE / "evidence/v4_deconfounded/frozen_code/arena_external_v4.py").is_file())
        s3_tab = (HERE / "paper/generated_v4/study3-contrasts.tex").read_text(encoding="utf-8")
        self.assertIn("Draft Seed", s3_tab)
        self.assertIn("+53.75$^\\dagger$", s3_tab)
        self.assertNotIn("+55.83$^\\dagger$", s3_tab)
        macros_txt = (HERE / "paper/generated_v4/macros.tex").read_text(encoding="utf-8")
        self.assertIn("\\newcommand{\\SthreeSeedKeptPP}{$+53.75$}", macros_txt)
        self.assertIn("\\newcommand{\\SthreeSeedKeptCI}{$[+44.40,\\,+63.10]$}", macros_txt)
        rev_db_p = HERE / "final_review_double_blind.json"
        if rev_db_p.is_file():
            rev_db_obj = json.loads(rev_db_p.read_text(encoding="utf-8"))
            self.assertIn(rev_db_obj.get("receipt_kind"), ("automated_packaging_integrity_check", "bound_external_review_report"))
            if rev_db_obj.get("receipt_kind") == "automated_packaging_integrity_check":
                self.assertIs(rev_db_obj.get("independent_review_claimed"), False)


if __name__ == "__main__":
    unittest.main()
