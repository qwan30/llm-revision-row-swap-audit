"""Unit tests for frontier_v2 security redaction, cost guard, and frozen prompt integrity."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import frontier_v2 as fv2  # noqa: E402


def test_secret_redaction() -> None:
    s1 = fv2.redact_secrets("https://example.com/v1?key=AQ.SecretToken12345&foo=1")
    assert "SecretToken12345" not in s1 and "[REDACTED]" in s1
    s2 = fv2.redact_secrets("Auth failed for sk-abcdef1234567890")
    assert "abcdef1234567890" not in s2 and "[REDACTED_KEY]" in s2
    s3 = fv2.redact_secrets("AQ.DummyTestToken000000000FAKE")
    assert "DummyTestToken" not in s3 and "[REDACTED_KEY]" in s3


def test_frozen_prompts_structure() -> None:
    lock = fv2.verify_lock()
    jobs = fv2.read(fv2.INPUT)
    wave1, s3c, sg = fv2.load_all_cases()
    assert lock["n_prompts"] == 180 and len(jobs) == 180
    assert lock["by_study"] == {"wave1": 60, "study3c": 60, "scigen": 60}
    assert len({j["id"] for j in jobs}) == 180
    for j in jobs:
        assert fv2.sha_bytes(j["prompt"].encode("utf8")) == j["prompt_sha256"]
        if j["study"] == "study3c":
            c = s3c[j["block"]]
            assert "CQADupStack-TeX" not in j["prompt"]
            assert c["dataset"] in j["prompt"]
            assert c["aliases"][c["target_slot"]] in j["prompt"]
            assert j["prompt"] == fv2.s3c_exp.make_prompt(c, j["arm"])


def test_unauthorized_collect_blocked() -> None:
    proc = subprocess.run(
        [sys.executable, str(HERE / "frontier_v2.py"), "collect", "--provider", "deepseek-chat"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0
    assert "BLOCKED" in (proc.stderr + proc.stdout)


def test_no_secrets_in_files() -> None:
    for p in HERE.glob("*.json"):
        txt = p.read_text(encoding="utf8")
        assert "sk-" not in txt, f"Possible DeepSeek key leaked in {p.name}"
        assert "AQ." not in txt, f"Possible Gemini key leaked in {p.name}"


if __name__ == "__main__":
    test_secret_redaction()
    test_frozen_prompts_structure()
    test_unauthorized_collect_blocked()
    test_no_secrets_in_files()
    print("ALL FRONTIER_V2 UNIT & SECURITY TESTS PASSED")
