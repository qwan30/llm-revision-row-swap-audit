import hashlib
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import sync_analysis_v6 as audit


class V6EvidenceTest(unittest.TestCase):
    def test_changed_input_fails_even_when_new_hash_is_valid(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "response.json"
            path.write_bytes(b"first")
            pinned = {"response.json": hashlib.sha256(b"first").hexdigest()}
            audit.verify_pins(path.parent, pinned)
            path.write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "response.json"):
                audit.verify_pins(path.parent, pinned)

    def test_prior_tabfact_subset_is_disaggregated(self):
        gold = audit.tabfact_audit(audit.ROOT)
        self.assertEqual(len(gold["prior_inspected_ids"]), 48)
        self.assertEqual(len(gold["benchmark_ids"]), 200)
        for results in gold["by_prior_use"].values():
            self.assertEqual(results["previously_evaluated"]["n"], 48)
            self.assertEqual(results["additional_statements"]["n"], 152)

