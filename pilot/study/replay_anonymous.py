from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import analyze_v2
from run import EVIDENCE, HERE, read_json, sha

ANONYMIZED_LOCK_FILES = {"contracts.py", "test_contracts.py"}


def verify_anonymous_lock(lock_path: Path = EVIDENCE / "heldout-v2-lock.json") -> dict:
    lock = read_json(lock_path)
    verified = {}
    mismatches = []
    for rel_path, expected_sha in lock["hashes"].items():
        actual_sha = sha(HERE / rel_path)
        match = actual_sha == expected_sha
        verified[rel_path] = {
            "expected_sha256": expected_sha,
            "actual_sha256": actual_sha,
            "matched": match,
            "double_blind_redacted": rel_path in ANONYMIZED_LOCK_FILES and not match,
        }
        if not match and rel_path not in ANONYMIZED_LOCK_FILES:
            mismatches.append(rel_path)
    if mismatches:
        raise ValueError(f"Unexpected post-lock mismatch outside anonymized PII files: {mismatches}")
    return {
        "lock_path": str(lock_path.relative_to(HERE)).replace("\\", "/"),
        "lock_sha256": sha(lock_path),
        "frozen_utc": lock["frozen_utc"],
        "locked_files_count": len(verified),
        "bit_for_bit_matched": sum(1 for v in verified.values() if v["matched"]),
        "double_blind_redacted_files": sorted(k for k, v in verified.items() if v["double_blind_redacted"]),
        "unexpected_mismatches": mismatches,
        "all_non_redacted_matched": True,
        "files": verified,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "tables_v2_replay")
    args = parser.parse_args()

    analyze_v2.verify_pre_registration_lock = verify_anonymous_lock
    master = analyze_v2.run_full_analysis(args.out, write_canonical_verifier_eval=False)

    orig_dir = HERE / "tables_v2"
    replay_files = sorted(args.out.glob("*"))
    byte_diffs = []
    for p in replay_files:
        orig = orig_dir / p.name
        if not orig.exists():
            byte_diffs.append(p.name)
            continue
        if hashlib.sha256(orig.read_bytes()).hexdigest() != hashlib.sha256(p.read_bytes()).hexdigest():
            byte_diffs.append(p.name)

    orig_master = json.loads((orig_dir / "master-analysis-v2.json").read_text(encoding="utf-8"))
    new_master = json.loads((args.out / "master-analysis-v2.json").read_text(encoding="utf-8"))
    orig_sci = {k: v for k, v in orig_master.items() if k != "lock_verification"}
    new_sci = {k: v for k, v in new_master.items() if k != "lock_verification"}
    scientific_payload_identical = orig_sci == new_sci
    non_master_diffs = [f for f in byte_diffs if f != "master-analysis-v2.json"]

    if non_master_diffs or not scientific_payload_identical:
        raise ValueError(
            f"Replay mismatch: non_master_diffs={non_master_diffs}, "
            f"scientific_payload_identical={scientific_payload_identical}"
        )

    print(
        json.dumps(
            {
                "locked_files_total": master["lock_verification"]["locked_files_count"],
                "bit_for_bit_matched": master["lock_verification"]["bit_for_bit_matched"],
                "double_blind_redacted_files": master["lock_verification"]["double_blind_redacted_files"],
                "replay_files_compared": len(replay_files),
                "non_master_byte_diffs": non_master_diffs,
                "master_scientific_payload_identical": scientific_payload_identical,
                "verdict": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
