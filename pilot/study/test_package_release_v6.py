import hashlib
import io
import json
import unittest
import zipfile

import package_release_v6 as release
from package_release_v6 import check_member


class ReleaseInventoryTests(unittest.TestCase):
    def test_current_citation_adjudication_is_shipped(self):
        inventory = release.members()
        name = "study/literature/v6/adjudication.json"
        self.assertTrue(name in inventory, f"Missing archive member {name}")
        with zipfile.ZipFile(io.BytesIO(), "w") as bundle:
            for member in (name, "study/paper_v6/references.bib"):
                bundle.writestr(member, inventory[member].read_bytes())
            release.check_citation_adjudication(bundle)

    def test_notices_identify_datasets_and_bundled_template_license(self):
        inventory = release.members()
        notice = inventory["THIRD_PARTY_NOTICES.md"].read_text(encoding="utf8")
        source = json.loads(inventory["study/tmlr_upgrade/external_prose/source.json"].read_bytes())
        for value in (source["dataset"], source["commit"], source["license"], "TabFact",
                      "JmlrOrg/tmlr-style-file", "study/paper_v6/LICENSE-TMLR-template.txt"):
            with self.subTest(value=value):
                self.assertTrue(value in notice, f"Missing attribution {value}")
        license_text = inventory["study/paper_v6/LICENSE-TMLR-template.txt"].read_text(encoding="utf8")
        self.assertIn("Apache License", license_text)

    def test_archive_rejects_stale_digest_and_incomplete_or_duplicate_citation_keys(self):
        bib = b"@article{a, title={A}}\n@book{b, title={B}}\n"
        sha = hashlib.sha256(bib).hexdigest()
        for reviewed, keys in (("0"*64, ["a", "b"]), (sha, ["a"]), (sha, ["a", "c"]),
                               (sha, ["a", "b", "b"])):
            with self.subTest(reviewed=reviewed, keys=keys), zipfile.ZipFile(io.BytesIO(), "w") as bundle:
                bundle.writestr("study/paper_v6/references.bib", bib)
                receipt = {"reviewed_bib_sha256": reviewed, "entries": [{"key": key} for key in keys]}
                bundle.writestr("study/literature/v6/adjudication.json", json.dumps(receipt))
                with self.assertRaises(ValueError):
                    release.check_citation_adjudication(bundle)

    def test_sensitive_members_and_credentials_fail_closed(self):
        for name in ("study/.env", "study/.hf_cache/file.json", "../evidence.json", "study/weights/a.gguf"):
            with self.assertRaises(ValueError):
                check_member(name, b"example")
        with self.assertRaises(ValueError):
            check_member("study/result.json", b"sk-or-v1-" + b"a"*64)
        check_member("study/result.json", b'{"provider":"OpenRouter"}')
