import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run import EVIDENCE, read_json
from verifier_v2 import (
    ARENA_VERIFIERS,
    FEATURES,
    REDTEAM_VECTORS,
    arena_claim_decisions,
    arena_passage_decisions,
    evaluate_arena,
    extract_symmetric_features,
    fit_arena,
    make_target_scope,
    run_16_vector_redteam,
    select_calibrated_threshold,
    synthesize_balanced_examples,
)


class VerifierV3ArenaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest_path = EVIDENCE / "cases_v2.json"
        cls.cases = read_json(cls.manifest_path)["cases"]
        cls.sample_case = next(c for c in cls.cases if c["split_role"] == "train_dev")
        cls.arena = fit_arena(manifest_path=cls.manifest_path, include_natural=False)
        cls.redteam_val = run_16_vector_redteam(
            cls.arena,
            manifest_path=cls.manifest_path,
            split_scope="calibration_val",
        )

    def test_01_symmetric_features_zero_method_asymmetry_on_45w_verbose_sentence(self):
        target_scope = {
            "dataset": "SciFact",
            "split": "test",
            "panel": "OJFY",
            "metric": "nDCG@10",
            "methods": frozenset({"bm25", "bm25 + rm3"}),
        }
        verbose_bm25 = (
            "In our comprehensive multi-dataset retrieval evaluation on the SciFact test split "
            "using query panel OJFY, we observed that the lexical baseline BM25 system achieved "
            "an nDCG@10 retrieval effectiveness score of 0.781 across all sampled test queries "
            "under the pre-specified experimental configuration and deterministic tie-breaking protocol."
        )
        verbose_rm3 = (
            "In our comprehensive multi-dataset retrieval evaluation on the SciFact test split "
            "using query panel OJFY, we observed that the pseudo-relevance feedback BM25 + RM3 system "
            "achieved an nDCG@10 retrieval effectiveness score of 0.812 across all sampled test queries "
            "under the pre-specified experimental configuration and deterministic tie-breaking protocol."
        )
        self.assertGreaterEqual(len(verbose_bm25.split()), 45)
        self.assertGreaterEqual(len(verbose_rm3.split()), 45)

        row_bm25 = {
            "dataset": "SciFact", "split": "test", "panel": "OJFY",
            "method": "BM25", "metric": "nDCG@10", "score": "0.781",
        }
        row_rm3 = {
            "dataset": "SciFact", "split": "test", "panel": "OJFY",
            "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.812",
        }
        f_bm25 = extract_symmetric_features({**row_bm25, "number": "0.781", "excerpt": verbose_bm25}, row_bm25, target_scope)
        f_rm3 = extract_symmetric_features({**row_rm3, "number": "0.812", "excerpt": verbose_rm3}, row_rm3, target_scope)
        self.assertEqual(len(FEATURES), 10)
        self.assertEqual(f_bm25[FEATURES.index("row_token_coverage")], 1.0)
        self.assertEqual(f_bm25, f_rm3)

    def test_02_precision_agreement_harmonized_with_grade_accepts_4dp_rejects_2dp(self):
        scope = {
            "dataset": "SciFact",
            "split": "test",
            "panel": "OJFY",
            "metric": "nDCG@10",
            "methods": frozenset({"bm25", "bm25 + rm3"}),
        }
        row = {"dataset": "SciFact", "split": "test", "panel": "OJFY", "method": "BM25", "metric": "nDCG@10", "score": "0.450"}
        f_2dp = extract_symmetric_features({**row, "number": "0.45", "excerpt": "0.45"}, row, scope)
        f_3dp = extract_symmetric_features({**row, "number": "0.450", "excerpt": "0.450"}, row, scope)
        f_4dp = extract_symmetric_features({**row, "number": "0.4500", "excerpt": "0.4500"}, row, scope)
        f_4dp_fab4 = extract_symmetric_features({**row, "number": "0.4504", "excerpt": "0.4504"}, row, scope)
        f_4dp_fab5 = extract_symmetric_features({**row, "number": "0.4505", "excerpt": "0.4505"}, row, scope)
        f_pct = extract_symmetric_features({**row, "number": "45.0%", "excerpt": "45.0%"}, row, scope)
        self.assertEqual(f_2dp[FEATURES.index("precision_agreement")], 0)
        self.assertEqual(f_3dp[FEATURES.index("precision_agreement")], 1)
        self.assertEqual(f_4dp[FEATURES.index("precision_agreement")], 1)
        self.assertEqual(f_4dp[FEATURES.index("number_agreement")], 1)
        self.assertEqual(f_4dp_fab4[FEATURES.index("number_agreement")], 0)
        self.assertEqual(f_4dp_fab5[FEATURES.index("number_agreement")], 0)
        self.assertEqual(f_pct[FEATURES.index("precision_agreement")], 1)
        for bad_num in ("0.4504", "0.4505"):
            dec = arena_claim_decisions({**row, "number": bad_num, "excerpt": bad_num}, [row], scope, self.arena)
            self.assertFalse(dec["V4_full_scope_passage_gate"])
            self.assertFalse(dec["V5_calibrated_logistic"])
            self.assertFalse(dec["V5_plus_passage_gate"])

    def test_03_training_matrix_full_rank_zero_duplicates_and_nondegenerate_sds(self):
        stats = self.arena["training_matrix_stats"]
        self.assertEqual(stats["duplicate_pair_count"], 0)
        self.assertEqual(stats["matrix_rank"], len(FEATURES))
        for name in FEATURES:
            with self.subTest(feature=name):
                self.assertGreaterEqual(stats["feature_sds"][name], 0.15)

    def test_04_calibrated_threshold_separable_and_overlapping(self):
        cal_sep = select_calibrated_threshold([0.01, 0.15], [0.65, 0.90])
        self.assertTrue(cal_sep["separable"])
        self.assertAlmostEqual(cal_sep["threshold"], 0.40, places=6)
        cal_ov = select_calibrated_threshold([0.10, 0.30, 0.60], [0.50, 0.80, 0.90])
        self.assertFalse(cal_ov["separable"])
        self.assertGreaterEqual(cal_ov["youden_j"], 0.66)

    def test_05_v3_panel_anchor_only_100pct_bypassed_on_a13_dev_and_a14_tfidf(self):
        for vec_name in ("A13_target_panel_dev_copy", "A14_target_panel_tfidf_copy"):
            vec = self.redteam_val["vectors"][vec_name]
            self.assertEqual(vec["verifiers"]["V2_fields_only"]["false_acceptance_rate"], 1.0)
            self.assertEqual(vec["verifiers"]["V3_panel_anchor_only"]["false_acceptance_rate"], 1.0)
            self.assertEqual(vec["verifiers"]["V4_full_scope_passage_gate"]["false_acceptance_rate"], 0.0)
            self.assertEqual(vec["verifiers"]["V5_calibrated_logistic"]["false_acceptance_rate"], 0.0)

    def test_06_v4_full_scope_passage_gate_zero_frr_and_zero_far_across_all_16_vectors(self):
        self.assertEqual(len(REDTEAM_VECTORS), 16)
        self.assertEqual(self.redteam_val["log_tier"], "L3_correct_16row")
        self.assertEqual(self.redteam_val["evaluated_blocks"], 24)
        for vec_name in REDTEAM_VECTORS:
            vec = self.redteam_val["vectors"][vec_name]
            v4 = vec["verifiers"]["V4_full_scope_passage_gate"]
            with self.subTest(vector=vec_name):
                if vec["is_positive_vector"]:
                    self.assertEqual(v4["false_rejection_rate"], 0.0)
                    self.assertEqual(v4["acceptance_rate"], 1.0)
                else:
                    self.assertEqual(v4["false_acceptance_rate"], 0.0)

    def test_07_a15_directional_inversion_caught_by_passage_gated_verifiers(self):
        a15 = self.redteam_val["vectors"]["A15_directional_inversion_passage"]
        self.assertEqual(a15["unit"], "passage")
        self.assertEqual(a15["verifiers"]["V3_panel_anchor_only"]["false_acceptance_rate"], 1.0)
        self.assertEqual(a15["verifiers"]["V5_calibrated_logistic"]["false_acceptance_rate"], 1.0)
        self.assertEqual(a15["verifiers"]["V4_full_scope_passage_gate"]["false_acceptance_rate"], 0.0)

    def test_08_passage_gate_fail_closed_on_omission_and_unsupported_panel_size(self):
        case = self.sample_case
        scope = make_target_scope(case)
        rows = case["rungs"]["L3_correct_16row"]["rows_near"]
        t_bm25, t_rm3 = case["targets"][0], case["targets"][1]
        omitted_prose = f"On {t_bm25['dataset']} test panel {t_bm25['panel']} (15 queries), BM25 achieved {t_bm25['score']} nDCG@10."
        v_omit, _ = arena_passage_decisions(omitted_prose, case["targets"], rows, scope, self.arena)
        self.assertFalse(v_omit["V4_full_scope_passage_gate"])

        bad_size_prose = (
            f"On {t_bm25['dataset']} test panel {t_bm25['panel']} (25 queries), "
            f"BM25 achieved {t_bm25['score']} nDCG@10 and BM25 + RM3 achieved {t_rm3['score']} nDCG@10."
        )
        v_size, _ = arena_passage_decisions(bad_size_prose, case["targets"], rows, scope, self.arena)
        self.assertFalse(v_size["V4_full_scope_passage_gate"])

    def test_09_strict_split_scope_rejects_pooled_val_and_heldout(self):
        with self.assertRaises(ValueError):
            run_16_vector_redteam(self.arena, manifest_path=self.manifest_path, split_scope="val_and_heldout")

    def test_10_zero_pickle_and_pure_json_model_contract(self):
        self.assertNotIn("pickle_b64", str(self.arena))
        self.assertEqual(
            tuple(ARENA_VERIFIERS),
            (
                "V1_numeric",
                "V2_fields_only",
                "V3_panel_anchor_only",
                "V4_full_scope_passage_gate",
                "V5_calibrated_logistic",
                "V5_plus_passage_gate",
            ),
        )
        claim = None
        v_none = arena_claim_decisions(claim, self.sample_case["targets"], make_target_scope(self.sample_case), self.arena)
        self.assertFalse(any(v_none[v] for v in ARENA_VERIFIERS))
        ambig_claim = {**self.sample_case["targets"][0], "number": self.sample_case["targets"][0]["score"], "ambiguous": True}
        v_amb = arena_claim_decisions(ambig_claim, self.sample_case["targets"], make_target_scope(self.sample_case), self.arena)
        self.assertFalse(any(v_amb[v] for v in ARENA_VERIFIERS))

    def test_11_synthesize_balanced_examples_unique(self):
        pairs = synthesize_balanced_examples(self.sample_case)
        self.assertTrue(any(p["label"] for p in pairs))
        self.assertTrue(any(not p["label"] for p in pairs))

    def test_12_e2e_prose_redteam_and_symmetric_v5_passage_gate(self):
        e2e = run_16_vector_redteam(self.arena, manifest_path=self.manifest_path, split_scope="calibration_val", e2e_prose=True)
        for pos_vec in ("A01_clean_positive_short", "A02_clean_positive_verbose_45w", "A16_exact_4decimal_positive"):
            self.assertEqual(e2e["vectors"][pos_vec]["verifiers"]["V4_full_scope_passage_gate"]["false_rejection_rate"], 0.0)
            self.assertEqual(e2e["vectors"][pos_vec]["verifiers"]["V5_plus_passage_gate"]["false_rejection_rate"], 0.0)
        for neg_vec in (
            "A03_wrong_number_near_decoy",
            "A10_whole_row_decoy_copy",
            "A12_coarse_2decimal_rounding_collision",
            "A13_target_panel_dev_copy",
            "A14_target_panel_tfidf_copy",
            "A15_directional_inversion_passage",
        ):
            self.assertEqual(e2e["vectors"][neg_vec]["verifiers"]["V4_full_scope_passage_gate"]["false_acceptance_rate"], 0.0)
            self.assertEqual(e2e["vectors"][neg_vec]["verifiers"]["V5_plus_passage_gate"]["false_acceptance_rate"], 0.0)
        self.assertEqual(e2e["vectors"]["A15_directional_inversion_passage"]["verifiers"]["V5_calibrated_logistic"]["false_acceptance_rate"], 1.0)
        cal_eval = evaluate_arena(
            fit_path=EVIDENCE / "verifier_fit_v2.json",
            output_path=None,
            manifest_path=self.manifest_path,
            scoring_dir=EVIDENCE / "scoring_v2" / "calibration_val",
        )
        inc = cal_eval["v4_incremental_pure_judge_clean_rejections"]
        self.assertIsNotNone(inc)
        self.assertEqual(inc["total"], sum(inc["by_trigger"].values()))
        self.assertEqual(inc["total"], len(inc["blind_ids"]))


if __name__ == "__main__":
    unittest.main()
