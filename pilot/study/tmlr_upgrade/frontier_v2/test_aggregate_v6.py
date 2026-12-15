"""Behavior checks for the checkpoint aggregate."""
import copy
import json
import unittest

import aggregate_v6 as aggregate


class AggregateTests(unittest.TestCase):
    def test_known_pair_and_holm(self):
        contrast = aggregate.summarize_pairs("wave1", [2] * 30, [1] * 30)
        self.assertEqual(contrast["difference_pp"], 50)
        self.assertEqual(contrast["paired_bootstrap_95_pp"], [50, 50])
        self.assertEqual(contrast["exact_signflip_p"], 2 / 2**30)
        self.assertEqual(aggregate.holm([0.04, 0.01, 0.02]), [0.04, 0.03, 0.04])

    def test_id_coverage(self):
        for rows in [[("x", {})], [("x", {}), ("x", {}), ("y", {})]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                aggregate.require_complete(rows, {"x", "y"})

    def test_rejects_output_change(self):
        f = aggregate.f
        job = f.read(f.INPUT)[0]
        raw = next(r for r in f.read(f.HERE / "outputs_phi4-mini-q8.json") if r["job_key"] == job["id"])
        corrupt = copy.deepcopy(raw)
        corrupt["revision"] += "!"
        with self.assertRaises(ValueError):
            aggregate.local_response("phi4-mini-q8", job, corrupt, f.PHI_Q8_SPEC)

    def test_partial_hosted_cannot_be_reported(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as directory:
            dest = Path(directory)
            (dest / "x.json").write_text(json.dumps({"id": "x"}))
            with self.assertRaises(ValueError):
                aggregate.hosted_files(dest, {"x", "y"})

    def test_hosted_checks_sha_identity_and_finish(self):
        f = aggregate.f
        job = {"id": "x", "prompt_sha256": "frozen"}
        rec = {"id": "x", "requested_model": "deepseek-chat", "prompt_sha256": "frozen",
               "returned_model": "deepseek-flash", "revision": "answer",
               "output_sha256": f.sha_bytes(b"answer"),
               "raw": {"model": "deepseek-flash", "choices": [{"finish_reason": "length",
                       "message": {"role": "assistant", "content": "answer"}}],
                       "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}}}
        item = aggregate.hosted_response("deepseek-chat", job, rec)
        self.assertEqual(item["finish"], "length")
        for key in ["id", "output_sha256", "returned_model"]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                aggregate.hosted_response("deepseek-chat", job, {**rec, key: "changed"})

if __name__ == "__main__":
    unittest.main()
