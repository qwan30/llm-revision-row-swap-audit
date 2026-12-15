"""Exercise durable resume and tamper checks with the archived pilot responses."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import experiment as e


class Capture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.jobs=e.load("pilot_inputs.json")
        cls.records=e.load("pilot_outputs.json")
        cls.binding=cls.records[0]["run_binding"]
        cls.family="phi4-mini"

    def test_tampered_metadata(self):
        for key,value in (("model_id","unrelated"),("model_sha256","0"*64),("run_binding","incorrect"),
                          ("attempts",0),("encoding","ascii"),("response_sha256","0"*64),
                          ("decoding",dict(e.local.SETTINGS,seed=-5,temperature=.9))):
            with self.subTest(key=key):
                records=copy.deepcopy(self.records)
                records[0][key]=value
                with self.assertRaises(ValueError):
                    e.verify_records(self.family,self.jobs,records,self.binding)

    def test_resume_complete_never_opens_model(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e,"ROOT",Path(tmp)):
            e.save("partial.json",self.records)
            with patch.object(e.backend,"resolve_llm_root",side_effect=AssertionError("loaded model")):
                self.assertEqual(e.capture_jobs(self.family,self.jobs,"partial.json",self.binding),self.records)

    def test_resume_only_missing_with_partial_commit(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(e,"ROOT",Path(tmp)), \
             patch.object(e.backend,"resolve_llm_root",return_value=Path(tmp)), \
             patch.object(e,"digest",return_value=e.backend.MODEL_SPECS[self.family]["gguf_sha256"]), \
             patch.object(e.local,"server"):
            e.save("partial.json",self.records[:1])
            with patch.object(e.local,"capture",side_effect=[self.records[1],RuntimeError("disconnected")]) as calls:
                with self.assertRaisesRegex(RuntimeError,"disconnected"):
                    e.capture_jobs(self.family,self.jobs,"partial.json",self.binding)
                self.assertEqual([c.args[3]["job_key"] for c in calls.call_args_list],[j["job_key"] for j in self.jobs[1:3]])
            self.assertEqual(e.load("partial.json"),self.records[:2])
            with patch.object(e.local,"capture",side_effect=self.records[2:]):
                self.assertEqual(e.capture_jobs(self.family,self.jobs,"partial.json",self.binding),self.records)


if __name__ == "__main__":
    unittest.main()
