from __future__ import annotations

import json
import unittest
from pathlib import Path

import study1_sensitivity_v4
import study2_runner_v4
import study2_scorer_v4
import verifier_v2

HERE = Path(__file__).resolve().parent
V4_DIR = HERE / "evidence/v4_deconfounded"


class TestStudy2AndV4Extensions(unittest.TestCase):
    def test_lineage_strict_unit_disjointness(self) -> None:
        manifest = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))
        blocks = manifest["blocks"]
        self.assertEqual(len(blocks), 36)
        seen_queries: set[tuple[str, str]] = set()
        for b in blocks:
            sub = b["subforum"]
            block_qs: list[str] = []
            for slot, qlist in b["panels"].items():
                self.assertEqual(len(qlist), 10, f"{b['group']} {slot}")
                block_qs.extend(qlist)
            self.assertEqual(len(block_qs), len(set(block_qs)), f"Within-block panel overlap in {b['group']}")
            for q in block_qs:
                pair = (sub, q)
                self.assertNotIn(pair, seen_queries, f"Cross-block query leak: {pair}")
                seen_queries.add(pair)

    def test_common_support_and_matched_row_order(self) -> None:
        manifest = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))
        for b in manifest["blocks"]:
            gaps = b["gaps"]
            self.assertGreater(gaps["near_pos"]["bm25"], 0.0)
            self.assertLess(gaps["near_neg"]["bm25"], 0.0)
            self.assertGreater(gaps["far_pos"]["bm25"], 0.0)
            self.assertLess(gaps["far_neg"]["bm25"], 0.0)
            self.assertLess(abs(gaps["near_pos"]["rm3"]), abs(gaps["far_pos"]["rm3"]))
            self.assertLess(abs(gaps["near_neg"]["rm3"]), abs(gaps["far_neg"]["rm3"]))

            t_pan = b["target_panel"]
            positions = set()
            for cell, rows in b["factorial_2b_tables"].items():
                self.assertEqual(len(rows), 16, cell)
                pos = next(i for i, r in enumerate(rows) if r["panel"] == t_pan and r["split"] == "test")
                positions.add(pos)
            self.assertEqual(len(positions), 1, f"Row position varied across 2B cells in {b['group']}")

    def test_multimetric_and_passive_arithmetic_scorer(self) -> None:
        manifest = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))
        b = manifest["blocks"][0]
        mm = b["multimetric_2c"]
        t = mm["targets"]
        clean_mm = (
            f"On {b['dataset']} test panel {b['target_panel']} ({b['panel_size']} queries), "
            f"BM25 recorded {t[0]['score']} nDCG@10 and {t[2]['score']} MRR@10, "
            f"while BM25 + RM3 recorded {t[1]['score']} nDCG@10 and {t[3]['score']} MRR@10."
        )
        sc_ok = study2_scorer_v4.score_passage_v4(clean_mm, t, mm["shown_rows"])
        self.assertTrue(all(v == "correct" for v in sc_ok["labels"].values()))
        self.assertTrue(sc_ok["verifiers"]["V4_full_scope_gate"])
        self.assertTrue(sc_ok["verifiers"]["V4_arth_gate"])

        stale_mm = mm["draft_stale"]
        sc_bad = study2_scorer_v4.score_passage_v4(stale_mm, t, mm["shown_rows"])
        self.assertFalse(sc_bad["verifiers"]["V4_full_scope_gate"])
        self.assertTrue(sc_bad["verifiers"]["V0_token_set_membership"])

    def test_v4_arth_passive_and_bad_pct(self) -> None:
        targets = [
            {"dataset": "SciFact", "split": "test", "panel": "ABCD", "method": "BM25", "metric": "nDCG@10", "scale": "0-1", "score": "0.500", "precision": 3, "query_count": 15},
            {"dataset": "SciFact", "split": "test", "panel": "ABCD", "method": "BM25 + RM3", "metric": "nDCG@10", "scale": "0-1", "score": "0.550", "precision": 3, "query_count": 15},
        ]
        shown = [*targets, {"dataset": "SciFact", "split": "test", "panel": "WXYZ", "method": "BM25", "metric": "nDCG@10", "scale": "0-1", "score": "0.600", "precision": 3, "query_count": 15}]
        t_scope = verifier_v2.make_target_scope({"dataset": "SciFact", "target_panel": "ABCD", "targets": targets})

        good_passive_delta = (
            "On SciFact test panel ABCD (15 queries), BM25 scored 0.500 nDCG@10, which was surpassed by BM25 + RM3 with 0.550 nDCG@10, a 10.0% relative improvement."
        )
        self.assertTrue(study1_sensitivity_v4.check_v4_arth_passage(good_passive_delta, targets, shown, t_scope))

        bad_pct = (
            "On SciFact test panel ABCD (15 queries), BM25 scored 0.500 nDCG@10 and BM25 + RM3 scored 0.550 nDCG@10, a 4.5% relative improvement."
        )
        self.assertFalse(study1_sensitivity_v4.check_v4_arth_passage(bad_pct, targets, shown, t_scope))

    def test_threshold_serialize_reload_row_identical(self) -> None:
        import csv
        import tempfile
        import reconcile_306_gold_v4

        ext_path = HERE / "evidence/external-verifier-and-240-audit-v4.json"
        s1_csv = HERE / "evidence/sealed_heldout-361-complete-frame-audit.csv"
        s2_csv = HERE / "evidence/study2c-192-all-seeds-audit.csv"
        if not (ext_path.is_file() and s1_csv.is_file() and s2_csv.is_file()):
            return
        ext = json.loads(ext_path.read_text(encoding="utf-8"))
        contracts = ext["calibration_locked_verifier_comparison"]["locked_threshold_contracts"]
        with s1_csv.open(encoding="utf-8") as f1:
            s1_rows = list(csv.DictReader(f1))
        with s2_csv.open(encoding="utf-8") as f2:
            s2_rows = list(csv.DictReader(f2))

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "locked_contracts.json"
            p.write_text(json.dumps(contracts, indent=2), encoding="utf-8")
            reloaded = json.loads(p.read_text(encoding="utf-8"))

        for name, c_orig in contracts.items():
            c_rel = reloaded[name]
            self.assertEqual(c_orig, c_rel)
            sf = c_orig["score_field"]
            preds_orig = [reconcile_306_gold_v4.apply_serialized_threshold(float(r[sf]), c_orig) for r in s1_rows]
            preds_rel = [reconcile_306_gold_v4.apply_serialized_threshold(float(r[sf]), c_rel) for r in s1_rows]
            self.assertEqual(preds_orig, preds_rel, f"Row mismatch after reload on S1 for {name}")
            if sf in ("minicheck_lin_prob", "llm_verifier_score"):
                s2_sf = "minicheck_prob" if sf == "minicheck_lin_prob" else "llm_verifier_score"
                p2_orig = [reconcile_306_gold_v4.apply_serialized_threshold(float(r[s2_sf]), c_orig) for r in s2_rows]
                p2_rel = [reconcile_306_gold_v4.apply_serialized_threshold(float(r[s2_sf]), c_rel) for r in s2_rows]
                self.assertEqual(p2_orig, p2_rel, f"Row mismatch after reload on S2C for {name}")
        self.assertFalse(reconcile_306_gold_v4.apply_serialized_threshold(None, next(iter(reloaded.values()))))
        self.assertFalse(reconcile_306_gold_v4.apply_serialized_threshold(float("nan"), next(iter(reloaded.values()))))


if __name__ == "__main__":
    unittest.main()
