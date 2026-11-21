import csv
import json
from pathlib import Path
import sys
import unittest
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from contracts import REQUIRED_SPLITS, validate_split_disjointness
from difficulty_ladder import PANEL_SIZE, verify_cases_manifest
from ir_baselines import (
    METHODS,
    compute_dataset,
    lucene_idf,
    mask_exact_text_clones,
    select_top_candidates,
)


class IrBaselinesTest(unittest.TestCase):
    def test_lucene_idf_near_zero_for_ubiquitous_terms(self):
        idf_val = float(lucene_idf(5180, 5183))
        self.assertGreater(idf_val, 0.0)
        self.assertLess(idf_val, 0.002)

    def test_mask_exact_text_clones_masks_id_and_normalized_text_clones(self):
        doc_ids = ["d1", "q1", "d3", "d4"]
        doc_texts = [
            "Alpha beta gamma.",
            "Self match text",
            "  ALPHA,   beta!! gamma? ",
            "Completely different document",
        ]
        scores = np.array([3.5, 9.0, 4.2, 1.1], dtype=float)
        masked = mask_exact_text_clones(scores, "q1", "Alpha beta gamma", doc_ids, doc_texts)
        self.assertTrue(np.isneginf(masked[0]))
        self.assertTrue(np.isneginf(masked[1]))
        self.assertTrue(np.isneginf(masked[2]))
        self.assertAlmostEqual(masked[3], 1.1)

    def test_deterministic_tie_break_and_zero_score_filtering(self):
        doc_ids = ["doc_c", "doc_a", "doc_b", "doc_zero", "doc_neg"]
        scores = np.array([2.5, 2.5, 3.0, 0.0, -1.0], dtype=float)
        top = select_top_candidates(scores, doc_ids, top_k=100)
        self.assertEqual([doc_ids[i] for i in top], ["doc_b", "doc_a", "doc_c"])

    def test_scifact_lucene_bm25_matches_beir_reference_and_rm3_improves(self):
        scores, summary = compute_dataset("SciFact")
        self.assertEqual(set(METHODS), {"BM25", "BM25 + RM3", "BM25 + TF-IDF"})
        self.assertEqual(len(scores), 300)
        bm25_mean = float(summary["full_test_means"]["BM25"])
        rm3_mean = float(summary["full_test_means"]["BM25 + RM3"])
        self.assertAlmostEqual(bm25_mean, 0.6646, delta=0.002)
        self.assertGreater(rm3_mean, bm25_mean)

    def test_v2_manifest_and_three_rung_difficulty_ladder(self):
        cases_path = HERE / "evidence/cases_v2.json"
        scores_path = HERE / "evidence/query_scores_v2.csv"
        self.assertTrue(cases_path.exists())
        self.assertTrue(scores_path.exists())

        manifest = json.loads(cases_path.read_text(encoding="utf-8"))
        summaries = manifest["datasets"]
        cases = manifest["cases"]
        self.assertEqual(len(summaries), 6)
        self.assertEqual(len(cases), 96)

        arguana_summary = next(s for s in summaries if s["dataset"] == "ArguAna")
        self.assertEqual(arguana_summary["self_matches"], 1298)
        self.assertEqual(arguana_summary["exact_text_clones_masked"], 108)

        audit = verify_cases_manifest(cases, summaries)
        self.assertEqual(audit["total_blocks"], 96)
        self.assertEqual(audit["eligible_blocks"], 96)
        self.assertGreaterEqual(audit["rm3_dataset_wins"], 5)
        self.assertEqual(audit["max_target_decoy_overlap"], 0)
        self.assertEqual(
            audit["split_counts"],
            {"train_dev": 36, "calibration_val": 24, "sealed_heldout": 36},
        )
        self.assertEqual(
            audit["sign_balance"],
            {
                "train_dev": {"+": 18, "-": 18},
                "calibration_val": {"+": 12, "-": 12},
                "sealed_heldout": {"+": 18, "-": 18},
            },
        )

        splits = {
            r: [(c["dataset"], q) for c in cases if c["role"] == r for q in c["query_ids"]]
            for r in REQUIRED_SPLITS
        }
        self.assertTrue(validate_split_disjointness(splits))

        for case in cases:
            self.assertEqual(case["targets"][0]["query_count"], PANEL_SIZE)
            self.assertEqual(case["near"]["query_count"], PANEL_SIZE)
            self.assertEqual(case["far"]["query_count"], PANEL_SIZE)
            self.assertIn("<BM25_SCORE>", case["rungs"]["L2_lookup_8row"]["draft"])
            self.assertIn("<RERANK_SCORE>", case["rungs"]["L2_lookup_8row"]["draft"])

        with scores_path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), sum(s["test_queries"] for s in summaries))


if __name__ == "__main__":
    unittest.main()
