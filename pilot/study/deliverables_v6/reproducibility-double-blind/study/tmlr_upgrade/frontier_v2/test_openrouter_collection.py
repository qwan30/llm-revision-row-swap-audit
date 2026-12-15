import tempfile
import unittest
from pathlib import Path

from openrouter_collection import load_design, payload, send_once


class CollectionTests(unittest.TestCase):
    def test_frozen_seven_model_design(self):
        protocol, jobs = load_design()
        self.assertEqual(180, len(jobs))
        self.assertEqual(6, sum(r["mode"] == "batch" for r in protocol["routes"].values()))
        self.assertLess(protocol["reserved_usd_all_jobs"] + protocol["smoke_already_charged_usd"], 10)
        self.assertEqual({"effort": "low"}, payload(jobs[0], protocol["routes"]["google/gemini-4-neon"])["reasoning"])

    def test_ambiguous_attempt_cannot_be_sent_again(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "attempt.json"
            def failed():
                raise TimeoutError("uncertain delivery")
            with self.assertRaises(TimeoutError):
                send_once(path, {"id": "fixture"}, failed)
            with self.assertRaisesRegex(ValueError, "uncertain"):
                send_once(path, {"id": "fixture"}, lambda: self.fail("sent twice"))
