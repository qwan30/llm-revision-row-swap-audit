import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from render_v6 import BoundEvidence
from verify_analysis import AUDIT_SECTIONS


class ReceiptTests(unittest.TestCase):
    def test_rejects_modified_measurement_even_when_json_is_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "evidence").mkdir()
            measure = root / "measurement.json"
            measure.write_bytes(b"{}")
            hashes = {"measurement.json": hashlib.sha256(measure.read_bytes()).hexdigest()}
            audit = root / "evidence/analysis_audit_v6.json"
            audit.write_text(json.dumps({"run_id": "fixture", "evidence_files": hashes, "required_sections": AUDIT_SECTIONS}))
            receipt = {"run_id": "fixture", "verdict": "pass", "checked_sections": AUDIT_SECTIONS, "artifact_sha256s": hashes,
                       "manifest_sha256": hashlib.sha256(audit.read_bytes()).hexdigest()}
            (root / "evidence/analysis_receipt_v6.json").write_text(json.dumps(receipt))
            source = BoundEvidence(root)
            self.assertEqual({}, source.json("measurement.json"))
            measure.write_bytes(b'{"different": true}')
            with self.assertRaisesRegex(ValueError, "measurement.json"):
                source.json("measurement.json")

    def test_rejects_matching_receipt_with_only_one_section(self):
        with tempfile.TemporaryDirectory() as folder:
            evidence = Path(folder) / "evidence"
            evidence.mkdir()
            manifest = {"run_id": "fixture", "evidence_files": {}, "required_sections": ["sampling"]}
            data = json.dumps(manifest).encode()
            (evidence / "analysis_audit_v6.json").write_bytes(data)
            receipt = {"run_id": "fixture", "verdict": "pass", "manifest_sha256": hashlib.sha256(data).hexdigest(),
                       "checked_sections": ["sampling"], "artifact_sha256s": {}}
            (evidence / "analysis_receipt_v6.json").write_text(json.dumps(receipt))
            with self.assertRaisesRegex(ValueError, "audit"):
                BoundEvidence(Path(folder))
