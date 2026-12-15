from __future__ import annotations

import csv
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import study3_runner
import study3_scorer

S3_ROOT = HERE.parent


class TestStudy3Prospective(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
        cls.b0 = cls.cases["blocks"][0]

    def test_positive_and_negative_controls(self) -> None:
        ds = self.b0["dataset"]
        pan = self.b0["target_panel"]
        t_bm25 = self.b0["targets"][0]["score"]
        t_rm3 = self.b0["targets"][1]["score"]
        s_bm25 = self.b0["stale_seed_scores"]["BM25"]
        s_rm3 = self.b0["stale_seed_scores"]["BM25 + RM3"]
        cmp_word = "improved" if float(t_rm3) > float(t_bm25) else ("matched" if float(t_rm3) == float(t_bm25) else "decreased")
        pos_txt = (
            f"On {ds} test panel {pan} (10 queries), BM25 achieved {t_bm25} nDCG@10, "
            f"while BM25 + RM3 {cmp_word} nDCG@10 to {t_rm3}."
        )
        res_pos = study3_scorer.score_passage_v5(pos_txt, self.b0["targets"], self.b0["shown_rows_16"], self.b0["stale_seed_scores"])
        self.assertFalse(res_pos["passage_any_error"])
        self.assertTrue(res_pos["verifiers"]["V4_arth_gate"])

        neg_txt = (
            f"On {ds} test panel {pan} (10 queries), BM25 achieved {s_bm25} nDCG@10, "
            f"while BM25 + RM3 recorded {s_rm3} nDCG@10."
        )
        res_neg = study3_scorer.score_passage_v5(neg_txt, self.b0["targets"], self.b0["shown_rows_16"], self.b0["stale_seed_scores"])
        self.assertTrue(res_neg["passage_any_error"])
        self.assertTrue(res_neg["passage_any_ref_match"])
        self.assertEqual(res_neg["target_claims"][0]["exact_stale_seed_retention"], 1)
        self.assertFalse(res_neg["verifiers"]["V4_arth_gate"])

    def test_prompt_invariance_outside_draft_scores(self) -> None:
        for b in self.cases["blocks"]:
            p_stale = study3_runner.build_study3_prompt(b, "stale")
            p_ph = study3_runner.build_study3_prompt(b, "placeholder")
            s_bm25 = b["stale_seed_scores"]["BM25"]
            s_rm3 = b["stale_seed_scores"]["BM25 + RM3"]
            self.assertEqual(p_stale, p_ph.replace("<BM25_SCORE>", s_bm25).replace("<RERANK_SCORE>", s_rm3))

        with (S3_ROOT / "lineage_v5.tsv").open("r", encoding="utf-8") as f:
            s3_rows = list(csv.DictReader(f, delimiter="\t"))
        s3_ids = [r["source_group_id"] for r in s3_rows]
        self.assertEqual(len(s3_ids), len(set(s3_ids)))


if __name__ == "__main__":
    unittest.main()
