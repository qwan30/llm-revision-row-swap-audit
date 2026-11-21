import unittest
from contracts import (
    check_run_isolation,
    scan_for_pii_leaks,
    validate_blinding_parity,
    validate_split_disjointness,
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

    def test_pii_scanner_catches_windows_username_and_author_leak(self):
        sample = r"warning: C:\Users\NITRO\.codex\config.toml and Trần Thanh Quân"
        hits = scan_for_pii_leaks(sample)
        self.assertEqual(len(hits), 2)
        clean_sample = " clean anonymized reproducibility artifact path pilot/study/run.py "
        self.assertEqual(scan_for_pii_leaks(clean_sample), [])

    def test_run_isolation_rejects_excess_tokens_or_extra_messages(self):
        self.assertFalse(check_run_isolation(input_tokens=23484, agent_messages=1, stderr_warnings=0))
        self.assertFalse(check_run_isolation(input_tokens=650, agent_messages=2, stderr_warnings=0))
        self.assertFalse(check_run_isolation(input_tokens=650, agent_messages=1, stderr_warnings=3))
        self.assertTrue(check_run_isolation(input_tokens=650, agent_messages=1, stderr_warnings=0))

    def test_blinding_parity_detects_punctuation_space_leak(self):
        leaked_ac = ["BM25 scored 0.665, while MiniLM scored 0.688."] * 10
        leaked_bd = ["BM25 scored 0.665 , while MiniLM scored 0.688 ."] * 10
        self.assertFalse(validate_blinding_parity(leaked_ac, leaked_bd))
        clean_bd = ["BM25 scored 0.665, while MiniLM scored 0.688."] * 10
        self.assertTrue(validate_blinding_parity(leaked_ac, clean_bd))


if __name__ == "__main__":
    unittest.main()
