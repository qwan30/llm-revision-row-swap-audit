import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

SCRIPT = Path(__file__).with_name("reconcile.py")
spec = importlib.util.spec_from_file_location("reconcile", SCRIPT)
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
FIELDS = ["target_scope_and_scores_ok", "qualitative_direction_ok", "derived_or_extra_numbers_ok",
          "factual_full_passage_valid", "strict_target_only_valid"]
META = ["blind_id", "dataset", "target_split", "target_panel", "query_count", "target_methods", "target_metric",
        "source_table_16rows", "revised_passage"]


class Reconciliation(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)
        self.ids = ["training-1", "training-2"]
        self.rows = [dict(zip(META, [k, "test-data", "test", "DEMO", "2", "A; B", "m", "two rows", "text"])) for k in self.ids]
        for row in self.rows:
            row.update(dict.fromkeys(FIELDS, "1"), notes="")
        for i in (1, 2):
            template = [{**row, **dict.fromkeys(FIELDS, "")} for row in self.rows]
            self.csv(f"annotator_{i}_sheet.csv", template[::1 if i == 1 else -1])
            self.csv(f"a{i}.csv", self.rows[::1 if i == 1 else -1])
        self.manifest = self.d / "sampling_manifest_blind.json"
        self.manifest.write_text(json.dumps({"target_population_N": 4, "sampled_units": [
            {"blind_id": k, "cell_id": "A", "population_N_c": 4, "ht_weight_w_c": 2} for k in self.ids]}))
        self.maps = self.d / "decisions.json"
        self.maps.write_text(json.dumps({"v": dict.fromkeys(self.ids, True)}))

    def csv(self, file, rows, headers=None):
        with (self.d / file).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=headers or META + FIELDS + ["notes"])
            writer.writeheader()
            writer.writerows(rows)

    def call(self, *args):
        files = [self.d / "a1.csv", self.d / "a2.csv"]
        receipt = self.d / "hashes.json"
        receipt.write_text(json.dumps({f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
        with patch("sys.argv", ["reconcile", "--a1", str(self.d / "a1.csv"), "--a2", str(self.d / "a2.csv"),
                   "--sheet-hashes", str(receipt), "--provenance", "independent_blind_dual_ai_replication",
                   "--manifest", str(self.manifest), "--out", str(self.d / "results.json"),
                   "--verifier-decisions", str(self.maps), *args]), patch("sys.stdout", new_callable=io.StringIO):
            run.main()
        return json.loads((self.d / "results.json").read_text())

    def test_zero_denominator_and_constant_labels(self):
        result = self.call()
        self.assertIsNone(result["agreement_before_adjudication"][FIELDS[3]]["cohen_kappa"])
        stats = result["verifiers"]["v"][FIELDS[3]]
        self.assertIsNone(stats["far"]["rate_pct"])
        self.assertEqual(stats["frr"]["rate_pct"], 0)
        self.assertEqual(stats["frr"]["sample_denominator"], 2)
        self.assertEqual(result["sheet_sha256"]["a2.csv"], hashlib.sha256((self.d / "a2.csv").read_bytes()).hexdigest())

    def test_bad_inputs(self):
        for key, val in [("blind_id", "extra"), (FIELDS[0], "2"), (FIELDS[0], ""), (FIELDS[-2], "0"),
                         ("revised_passage", "altered")]:
            with self.subTest(key=key, val=val):
                self.csv("a1.csv", [{**self.rows[0], key: val}, self.rows[1]])
                with self.assertRaises(ValueError):
                    self.call()
        for rows in [[self.rows[0], *self.rows], self.rows[:1]]:
            self.csv("a1.csv", rows)
            with self.assertRaises(ValueError):
                self.call()

    def test_disagreement_and_adjudication(self):
        self.csv("a1.csv", [{**self.rows[0], FIELDS[-1]: "0"}, self.rows[1]])
        agreement = self.call("--agreement-only")
        self.assertEqual(list(agreement["disagreements"]), self.ids[:1])
        self.assertEqual(agreement["agreement_before_adjudication"][FIELDS[4]]["agreement_pct"], 50)
        self.assertNotIn("labels", agreement)
        columns = ["blind_id", *FIELDS, "reason"]
        row = {"blind_id": self.ids[0], **dict.fromkeys(FIELDS, "1"), "reason": ""}
        for reason in ("", "extra field in passage is valid"):
            row["reason"] = reason
            self.csv("adj.csv", [row], columns)
            args = ("--adjudicated", str(self.d / "adj.csv"))
            if reason:
                self.assertTrue(self.call(*args)["labels"][FIELDS[4]][self.ids[0]])
            else:
                with self.assertRaises(ValueError):
                    self.call(*args)

    def test_incomplete_or_invalid_verifier_map(self):
        for values in [{"training-1": True}, dict.fromkeys(self.ids, "False")]:
            self.maps.write_text(json.dumps({"v": values}))
            with self.assertRaises(ValueError):
                self.call()


if __name__ == "__main__":
    unittest.main()
