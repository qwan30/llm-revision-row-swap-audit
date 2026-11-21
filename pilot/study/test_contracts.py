from __future__ import annotations

import unittest
from contracts import (
    check_run_isolation,
    scan_for_pii_leaks,
    validate_blinding_parity,
    validate_split_disjointness,
    validate_target_panel_disjointness,
)


class ContractGatesTest(unittest.TestCase):
    def test_splits_are_strictly_disjoint(self):
        splits = {
            "train_dev": [("SciFact", "q1"), ("SciFact", "q2")],
            "calibration_val": [("SciFact", "q3")],
            "sealed_heldout": [("SciFact", "q4")],
        }
        self.assertTrue(validate_split_disjointness(splits))
        overlapping = {
            "train_dev": [("SciFact", "q1"), ("SciFact", "q2")],
            "calibration_val": [("SciFact", "q2")],
            "sealed_heldout": [("SciFact", "q4")],
        }
        self.assertFalse(validate_split_disjointness(overlapping))

    def test_target_panels_are_strictly_disjoint(self):
        disjoint = [("SciFact", ["q1", "q2"]), ("SciFact", ["q3", "q4"]), ("Quora", ["q1", "q2"])]
        self.assertTrue(validate_target_panel_disjointness(disjoint))
        overlapping = [("SciFact", ["q1", "q2"]), ("SciFact", ["q2", "q3"])]
        self.assertFalse(validate_target_panel_disjointness(overlapping))

    def test_pii_scanner_catches_user_paths_and_author_placeholders(self):
        sample = "warning: C:" + "\\Users\\" + "REDACTED\\.codex\\config.toml and Redacted " + "Author Name"
        hits = scan_for_pii_leaks(sample)
        self.assertEqual(len(hits), 2)
        unix_sample = "path /" + "Users/researcher/paper and /" + "home/alice/code"
        self.assertEqual(len(scan_for_pii_leaks(unix_sample)), 2)
        clean_sample = "clean anonymized reproducibility artifact path pilot/study/run_v2.py"
        self.assertEqual(scan_for_pii_leaks(clean_sample), [])

    def test_run_isolation_rejects_excess_tokens_or_extra_messages(self):
        self.assertFalse(check_run_isolation(input_tokens=23484, agent_messages=1, stderr_warnings=0))
        self.assertFalse(check_run_isolation(input_tokens=650, agent_messages=2, stderr_warnings=0))
        self.assertFalse(check_run_isolation(input_tokens=650, agent_messages=1, stderr_warnings=3))
        self.assertTrue(check_run_isolation(input_tokens=650, agent_messages=1, stderr_warnings=0))

    def test_blinding_parity_detects_whitespace_and_residual_id_leaks(self):
        clean_ac = ["BM25 scored 0.665, while BM25 + RM3 scored 0.688."] * 10
        space_bd = ["BM25 scored 0.665 , while BM25 + RM3 scored 0.688 ."] * 10
        bracket_bd = ["BM25 scored 0.665 [5E52490A40], while BM25 + RM3 scored 0.688."] * 10
        paren_bd = ["BM25 scored 0.665 (result ID), while BM25 + RM3 scored 0.688."] * 10
        self.assertFalse(validate_blinding_parity(clean_ac, space_bd))
        self.assertFalse(validate_blinding_parity(clean_ac, bracket_bd))
        self.assertFalse(validate_blinding_parity(clean_ac, paren_bd))
        self.assertTrue(validate_blinding_parity(clean_ac, clean_ac))


if __name__ == "__main__":
    unittest.main()
