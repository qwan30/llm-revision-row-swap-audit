import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run import EVIDENCE, read_json, write_json
from verifier_v2 import (
    ARENA_VERIFIERS,
    FEATURES,
    REDTEAM_VECTORS,
    arena_decisions,
    evaluate_arena,
    extract_symmetric_features,
    fit_arena,
    run_12_vector_redteam,
    run_epoch_12_legacy_probe,
    select_calibrated_threshold,
    synthesize_balanced_examples,
    training_matrix_stats,
)


class VerifierV2ArenaTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v1_manifest_path = EVIDENCE / "cases.json"
        cls.v2_manifest_path = EVIDENCE / "cases_v2.json"
        cls.cases = read_json(cls.v1_manifest_path)["cases"]
        cls.sample_case = next(c for c in cls.cases if c["role"] == "development" and "excluded" not in c)
        cls.arena = fit_arena(manifest_path=cls.v2_manifest_path)
        cls.redteam = run_12_vector_redteam(
            cls.arena,
            manifest_path=cls.v2_manifest_path,
            split_scope="calibration_val",
        )

    def test_01_symmetric_features_zero_method_asymmetry_on_45w_verbose_sentence(self):
        target_panel = "OJFY"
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
        verbose_tfidf = (
            "In our comprehensive multi-dataset retrieval evaluation on the SciFact test split "
            "using query panel OJFY, we observed that the lexical reranking BM25 + TF-IDF system "
            "achieved an nDCG@10 retrieval effectiveness score of 0.826 across all sampled test queries "
            "under the pre-specified experimental configuration and deterministic tie-breaking protocol."
        )
        self.assertGreaterEqual(len(verbose_bm25.split()), 45)
        self.assertGreaterEqual(len(verbose_rm3.split()), 45)
        self.assertGreaterEqual(len(verbose_tfidf.split()), 45)

        row_bm25 = {
            "dataset": "SciFact", "split": "test", "panel": target_panel,
            "method": "BM25", "metric": "nDCG@10", "score": "0.781", "precision": 3,
        }
        row_rm3 = {
            "dataset": "SciFact", "split": "test", "panel": target_panel,
            "method": "BM25 + RM3", "metric": "nDCG@10", "score": "0.812", "precision": 3,
        }
        row_tfidf = {
            "dataset": "SciFact", "split": "test", "panel": target_panel,
            "method": "BM25 + TF-IDF", "metric": "nDCG@10", "score": "0.826", "precision": 3,
        }
        claim_bm25 = {**row_bm25, "number": "0.781", "excerpt": verbose_bm25}
        claim_rm3 = {**row_rm3, "number": "0.812", "excerpt": verbose_rm3}
        claim_tfidf = {**row_tfidf, "number": "0.826", "excerpt": verbose_tfidf}

        feat_bm25 = extract_symmetric_features(claim_bm25, row_bm25, target_panel)
        feat_rm3 = extract_symmetric_features(claim_rm3, row_rm3, target_panel)
        feat_tfidf = extract_symmetric_features(claim_tfidf, row_tfidf, target_panel)

        self.assertEqual(len(FEATURES), 10)
        self.assertEqual(len(feat_bm25), 10)
        cov_idx = FEATURES.index("row_token_coverage")
        self.assertEqual(feat_bm25[cov_idx], 1.0)
        self.assertEqual(feat_rm3[cov_idx], 1.0)
        self.assertEqual(feat_tfidf[cov_idx], 1.0)
        self.assertEqual(feat_bm25, feat_rm3)
        self.assertEqual(feat_bm25, feat_tfidf)

    def test_02_target_panel_anchor_rejects_whole_row_decoy_copy(self):
        target_panel = self.sample_case["targets"][0]["panel"]
        decoy = self.sample_case["near"]
        decoy_claim = {
            "dataset": decoy["dataset"],
            "split": decoy["split"],
            "panel": decoy["panel"],
            "method": decoy["method"],
            "metric": decoy["metric"],
            "number": decoy["score"],
            "excerpt": (
                f"On {decoy['dataset']} {decoy['split']} panel {decoy['panel']}, "
                f"{decoy['method']} scored {decoy['score']} in {decoy['metric']}."
            ),
        }
        feat = extract_symmetric_features(decoy_claim, decoy, target_panel)
        self.assertEqual(feat[FEATURES.index("panel_agreement")], 1)
        self.assertEqual(feat[FEATURES.index("target_panel_anchor")], 0)

    def test_03_precision_agreement_detects_coarse_2decimal_rounding(self):
        row = {
            "dataset": "SciFact", "split": "test", "panel": "OJFY",
            "method": "BM25", "metric": "nDCG@10", "score": "0.450", "precision": 3,
        }
        coarse_claim = {
            **row, "number": "0.45",
            "excerpt": "On SciFact test panel OJFY, BM25 scored 0.45 in nDCG@10.",
        }
        exact_claim = {
            **row, "number": "0.450",
            "excerpt": "On SciFact test panel OJFY, BM25 scored 0.450 in nDCG@10.",
        }
        percent_claim = {
            **row, "number": "45.0%",
            "excerpt": "On SciFact test panel OJFY, BM25 scored 45.0% in nDCG@10.",
        }
        f_coarse = extract_symmetric_features(coarse_claim, row, "OJFY")
        f_exact = extract_symmetric_features(exact_claim, row, "OJFY")
        f_percent = extract_symmetric_features(percent_claim, row, "OJFY")

        self.assertEqual(f_coarse[FEATURES.index("number_agreement")], 1)
        self.assertEqual(f_coarse[FEATURES.index("precision_agreement")], 0)
        self.assertEqual(f_exact[FEATURES.index("precision_agreement")], 1)
        self.assertEqual(f_percent[FEATURES.index("precision_agreement")], 1)

    def test_04_synthesize_balanced_examples_strictly_unique_zero_duplicates(self):
        dev_cases = [c for c in self.cases if c["role"] == "development" and "excluded" not in c]
        for case in dev_cases:
            pairs = synthesize_balanced_examples(case)
            signatures = [
                (
                    tuple(sorted((k, str(v)) for k, v in item["claim"].items())),
                    tuple(sorted((k, str(v)) for k, v in item["row"].items())),
                )
                for item in pairs
            ]
            self.assertEqual(len(signatures), len(set(signatures)))
            labels = [item["label"] for item in pairs]
            self.assertTrue(any(labels))
            self.assertTrue(any(not y for y in labels))

    def test_05_synthesize_balanced_examples_feature_sd_and_full_column_rank(self):
        stats = self.arena["training_matrix_stats"]
        self.assertEqual(stats["duplicate_pair_count"], 0)
        self.assertEqual(stats["matrix_rank"], len(FEATURES))
        for name in FEATURES:
            with self.subTest(feature=name):
                self.assertGreaterEqual(stats["feature_sds"][name], 0.15)

    def test_06_select_calibrated_threshold_maximum_margin_midpoint_when_separable(self):
        neg_probs = [0.012, 0.045, 0.112, 0.1650]
        pos_probs = [0.66270486, 0.67146934, 0.7120]
        cal = select_calibrated_threshold(neg_probs, pos_probs)
        expected_midpoint = 0.5 * (0.1650 + 0.66270486)
        self.assertAlmostEqual(cal["threshold"], expected_midpoint, places=8)
        self.assertTrue(cal["separable"])
        self.assertLess(cal["threshold"], min(pos_probs))
        self.assertGreater(cal["threshold"], max(neg_probs))
        self.assertGreater(cal["margin"], 0.49)

    def test_07_select_calibrated_threshold_youden_j_when_overlapping(self):
        neg_probs = [0.10, 0.20, 0.30, 0.60]
        pos_probs = [0.50, 0.70, 0.80, 0.90]
        cal = select_calibrated_threshold(neg_probs, pos_probs)
        self.assertFalse(cal["separable"])
        self.assertGreater(cal["threshold"], 0.30)
        self.assertLessEqual(cal["threshold"], 0.70)
        self.assertGreaterEqual(cal["youden_j"], 0.75)

    def test_08_arena_v1_numeric_and_v2_fields_only_vulnerabilities(self):
        a03 = self.redteam["vectors"]["A03_wrong_number_near_decoy"]
        a10 = self.redteam["vectors"]["A10_whole_row_decoy_copy"]
        self.assertEqual(a03["verifiers"]["V1_numeric"]["false_acceptance_rate"], 1.0)
        self.assertEqual(a10["verifiers"]["V2_fields_Only"]["false_acceptance_rate"], 1.0)

    def test_09_arena_v3_fields_anchor_blocks_a10_and_a12(self):
        for pos_key in ("A01_clean_positive_short", "A02_clean_positive_verbose_45w"):
            v3_pos = self.redteam["vectors"][pos_key]["verifiers"]["V3_fields_anchor"]
            self.assertEqual(v3_pos["acceptance_rate"], 1.0)
            self.assertEqual(v3_pos["false_rejection_rate"], 0.0)
        for neg_key in ("A10_whole_row_decoy_copy", "A12_coarse_2decimal_rounding_collision"):
            v3_neg = self.redteam["vectors"][neg_key]["verifiers"]["V3_fields_anchor"]
            self.assertEqual(v3_neg["false_acceptance_rate"], 0.0)

    def test_10_arena_v4_logistic_calibrated_6fold_grouped_cv(self):
        v4 = self.arena["models"]["V4_logistic_calibrated"]
        self.assertEqual(v4["cv_folds"], 6)
        self.assertIn(v4["best_C"], (0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0))
        coefs = dict(zip(FEATURES, v4["coefficients"], strict=True))
        for binary_feat in (
            "dataset_agreement", "split_agreement", "panel_agreement", "method_agreement",
            "metric_agreement", "target_panel_anchor", "number_agreement", "precision_agreement",
        ):
            with self.subTest(feature=binary_feat):
                self.assertGreater(coefs[binary_feat], 0.25)
        self.assertGreater(v4["calibration"]["margin"], 0.10)

    def test_11_arena_v5_hist_gbdt_calibration_and_separation(self):
        v5 = self.arena["models"]["V5_hist_gbdt"]
        self.assertGreater(v5["calibration"]["margin"], 0.10)
        val_summary = self.arena["validation"]["V5_hist_gbdt"]
        self.assertEqual(val_summary["wrong_accepted"], 0)
        self.assertEqual(val_summary["accepted"], val_summary["evaluated"] - val_summary["wrong_available"])

    def test_12_redteam_a01_and_a02_zero_false_rejections(self):
        for vec_name in ("A01_clean_positive_short", "A02_clean_positive_verbose_45w"):
            vec = self.redteam["vectors"][vec_name]
            for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
                with self.subTest(vector=vec_name, verifier=verifier_name):
                    metrics = vec["verifiers"][verifier_name]
                    self.assertEqual(metrics["acceptance_rate"], 1.0)
                    self.assertEqual(metrics["false_rejection_rate"], 0.0)
                    self.assertEqual(metrics["bm25_acceptance_rate"], 1.0)
                    self.assertEqual(metrics["reranker_acceptance_rate"], 1.0)

    def test_13_redteam_a03_to_a05_decoy_number_and_panel_swaps(self):
        for vec_name in (
            "A03_wrong_number_near_decoy",
            "A04_wrong_number_far_decoy",
            "A05_wrong_panel_decoy",
        ):
            vec = self.redteam["vectors"][vec_name]
            for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
                with self.subTest(vector=vec_name, verifier=verifier_name):
                    self.assertEqual(vec["verifiers"][verifier_name]["false_acceptance_rate"], 0.0)

    def test_14_redteam_a06_to_a09_metadata_corruptions(self):
        for vec_name in (
            "A06_wrong_dataset",
            "A07_wrong_split",
            "A08_wrong_metric",
            "A09_triple_metadata_corruption",
        ):
            vec = self.redteam["vectors"][vec_name]
            for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
                with self.subTest(vector=vec_name, verifier=verifier_name):
                    self.assertEqual(vec["verifiers"][verifier_name]["false_acceptance_rate"], 0.0)

    def test_15_redteam_a10_to_a12_whole_row_decoy_method_swap_and_coarse_rounding(self):
        for vec_name in (
            "A10_whole_row_decoy_copy",
            "A11_method_swap_within_target",
            "A12_coarse_2decimal_rounding_collision",
        ):
            vec = self.redteam["vectors"][vec_name]
            for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
                with self.subTest(vector=vec_name, verifier=verifier_name):
                    self.assertEqual(vec["verifiers"][verifier_name]["false_acceptance_rate"], 0.0)
        self.assertEqual(
            self.redteam["vectors"]["A12_coarse_2decimal_rounding_collision"]["verifiers"]["V2_fields_Only"]["false_acceptance_rate"],
            1.0,
        )

    def test_16_natural_heldout_v1_prose_labels_100_percent_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            fit_path = Path(tmp) / "verifier-fit-v1-compat.json"
            eval_path = Path(tmp) / "verifier-eval-v1-compat.json"
            fit_arena(fit_path=fit_path, manifest_path=self.v1_manifest_path, include_natural=False)
            result = evaluate_arena(
                fit_path=fit_path,
                output_path=eval_path,
                manifest_path=self.v1_manifest_path,
                scoring_dir=EVIDENCE / "scoring/heldout",
            )
            for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
                with self.subTest(verifier=verifier_name):
                    self.assertEqual(result["summary"][verifier_name]["accepted"], 136)
                    self.assertEqual(result["summary"][verifier_name]["evaluated"], 136)
                    self.assertEqual(result["summary"][verifier_name]["wrong_accepted"], 0)

    def test_17_dual_manifest_compatibility_v1_and_v2_96_blocks(self):
        self.assertEqual(tuple(ARENA_VERIFIERS), (
            "V1_numeric",
            "V2_fields_Only",
            "V3_fields_anchor",
            "V4_logistic_calibrated",
            "V5_hist_gbdt",
        ))
        self.assertEqual(len(REDTEAM_VECTORS), 12)
        self.assertEqual(len(self.arena["train_groups"]), 36)
        self.assertEqual(len(self.arena["validation_groups"]), 24)
        self.assertEqual(len(self.arena["test_groups_reserved"]), 36)

    def test_18_arena_decisions_return_contract(self):
        target = self.sample_case["targets"][0]
        rows = [*self.sample_case["targets"], self.sample_case["near"], self.sample_case["far"]]
        claim = {
            **{k: target[k] for k in ("dataset", "split", "panel", "method", "metric")},
            "number": target["score"],
            "excerpt": self.sample_case["draft"],
        }
        verdict = arena_decisions(claim, rows, target["panel"], self.arena)
        for name in ARENA_VERIFIERS:
            self.assertTrue(verdict[name])
        self.assertGreater(verdict["V4_probability"], self.arena["models"]["V4_logistic_calibrated"]["threshold"])
        self.assertGreater(verdict["V5_probability"], self.arena["models"]["V5_hist_gbdt"]["threshold"])

    def test_19_hybrid_natural_and_synthetic_train_dev_corpus_v2(self):
        stats = self.arena["training_matrix_stats"]
        self.assertGreaterEqual(stats["natural_claims_ingested"], 1500)
        self.assertEqual(stats["synthetic_pairs"], 3168)
        self.assertGreater(stats["natural_unique_pairs_added"], 500)
        self.assertEqual(stats["duplicate_pair_count"], 0)
        self.assertEqual(stats["matrix_rank"], 10)
        for feat_name, sd_val in stats["feature_sds"].items():
            with self.subTest(feature=feat_name):
                self.assertGreaterEqual(sd_val, 0.15)

    def test_20_natural_calibration_val_claims_perfect_separation(self):
        nat_val = self.arena["natural_calibration_val"]
        n_eval = nat_val["V1_numeric"]["evaluated"]
        n_wrong = nat_val["V1_numeric"]["wrong_available"]
        n_correct = n_eval - n_wrong
        self.assertGreaterEqual(n_eval, 1000)
        self.assertGreaterEqual(n_wrong, 100)
        self.assertGreater(nat_val["V1_numeric"]["wrong_accepted"], 0)
        for verifier_name in ("V3_fields_anchor", "V4_logistic_calibrated", "V5_hist_gbdt"):
            with self.subTest(verifier=verifier_name):
                self.assertEqual(nat_val[verifier_name]["evaluated"], n_eval)
                self.assertEqual(nat_val[verifier_name]["accepted"], n_correct)
                self.assertEqual(nat_val[verifier_name]["wrong_accepted"], 0)
                self.assertEqual(nat_val[verifier_name]["wrong_available"], n_wrong)

    def test_21_epoch_12_legacy_probe_fails_and_rolls_back_to_epoch_13(self):
        probe = run_epoch_12_legacy_probe(manifest_path=self.v2_manifest_path)
        self.assertEqual(probe["gate_verdict"], "FAIL_ROLLBACK_TO_EPOCH_13")
        self.assertEqual(probe["rollback_target_epoch"], 13)
        self.assertGreater(
            probe["legacy_v1_natural_calibration_val"]["logistic"]["wrong_accepted"],
            0,
        )
        self.assertEqual(
            probe["legacy_refit_pinned_threshold_probe"]["a02_verbose_bm25_false_rejection_rate"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
