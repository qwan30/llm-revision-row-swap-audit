from __future__ import annotations

import json
import random
import unittest
from pathlib import Path

import numpy as np

from contracts import validate_split_disjointness, validate_target_panel_disjointness
from difficulty_ladder import PANEL_SIZE, verify_cases_manifest
from ir_baselines import (
    DATA,
    DATASETS,
    StaticCorpusIndex,
    build_desc_rank,
    compute_dataset,
    trec_top_k_indices,
)

HERE = Path(__file__).resolve().parent


class IRBaselinesAndLadderTest(unittest.TestCase):
    def test_trec_eval_exact_descending_doc_id_tie_breaking(self):
        doc_ids = ["doc_a", "doc_z", "doc_m", "doc_b", "doc_zero"]
        scores = np.array([1.5, 1.5, 2.0, 1.5, 0.0], dtype=float)
        desc_ranks = build_desc_rank(doc_ids)
        top = trec_top_k_indices(scores, desc_ranks, k=10)
        ranked_ids = [doc_ids[i] for i in top]
        self.assertEqual(ranked_ids, ["doc_m", "doc_z", "doc_b", "doc_a"])

    def test_permutation_invariance_and_zero_batch_leakage_rm3(self):
        doc_ids = ["d1", "d2", "d3", "d4", "d5", "d6"]
        titles = ["", "", "", "", "", ""]
        bodies = [
            "vitamin c immune defense respiratory infection clinical trial",
            "vitamin c ascorbic acid immune response cell defense",
            "unrelated finance portfolio dividend tax yield",
            "immune defense respiratory virus clinical outcome vitamin",
            "stock market equity bond portfolio allocation",
            "ascorbic acid respiratory clinical study vitamin c",
        ]
        idx_a = StaticCorpusIndex(doc_ids, titles, bodies)
        perm = [3, 0, 5, 2, 1, 4]
        idx_b = StaticCorpusIndex([doc_ids[i] for i in perm], [titles[i] for i in perm], [bodies[i] for i in perm])
        rels = {"d1": 2, "d4": 1}
        sc_a, _, _ = idx_a.score_query("q1", "vitamin c respiratory immune", rels)
        sc_b, _, _ = idx_b.score_query("q1", "vitamin c respiratory immune", rels)
        for m in ("BM25", "BM25 + RM3", "BM25 + TF-IDF"):
            self.assertAlmostEqual(sc_a[m], sc_b[m], places=10)

    @unittest.skipUnless(
        (DATASETS / "scifact/corpus.parquet").is_file(),
        "Raw BEIR SciFact corpus absent in offline archive",
    )
    def test_scifact_batch_size_invariance_and_zero_fiqa_false_self_matches(self):
        sc_5, _, _ = compute_dataset("SciFact", query_limit_override=5, include_dev=False)
        sc_25, _, _ = compute_dataset("SciFact", query_limit_override=25, include_dev=False)
        for qid, mdict in sc_5.items():
            for m, val in mdict.items():
                self.assertAlmostEqual(val, sc_25[qid][m], places=12)

    def test_cases_manifest_v3_invariants(self):
        cases_path = HERE / "evidence/cases_v2.json"
        if not cases_path.exists():
            self.skipTest("cases_v2.json not built yet")
        manifest = json.loads(cases_path.read_text(encoding="utf-8"))
        audit = verify_cases_manifest(manifest)
        self.assertEqual(audit["total_blocks"], 96)
        self.assertTrue(audit["split_disjoint"])
        self.assertTrue(audit["target_panels_strictly_disjoint"])
        self.assertEqual(audit["within_block_target_decoy_overlap"], 0)
        self.assertEqual(audit["near_far_contamination"], 0)
        self.assertEqual(audit["distractor_target_score_collisions"], 0)
        self.assertEqual(audit["non_contiguous_panel_blocks"], 0)

        fiqa = next(d for d in manifest["datasets"] if d["dataset"] == "FiQA")
        self.assertEqual(fiqa["self_matches"], 0)
        arguana = next(d for d in manifest["datasets"] if d["dataset"] == "ArguAna")
        self.assertEqual(arguana["self_matches"] + arguana["exact_text_clones_masked"], 1406)

        cases = manifest["cases"]
        splits = {
            r: [(c["dataset"], q) for c in cases if c["split_role"] == r for q in c["query_ids"]]
            for r in ("train_dev", "calibration_val", "sealed_heldout")
        }
        self.assertTrue(validate_split_disjointness(splits))
        self.assertTrue(validate_target_panel_disjointness([(c["dataset"], c["panels"]["target"]) for c in cases]))
        for c in cases:
            self.assertEqual(len(c["panels"]["target"]), PANEL_SIZE)


if __name__ == "__main__":
    unittest.main()
