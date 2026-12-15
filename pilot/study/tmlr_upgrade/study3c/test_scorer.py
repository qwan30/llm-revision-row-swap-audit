"""Unit tests and historical Study 3B ledger benchmark for Study 3C deterministic scorer."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(STUDY / "study3b"))
import scorer  # noqa: E402


def _mock_case() -> dict:
    aliases = [f"A000{i:02d}" for i in range(16)]
    rows = [{"ids": [], "scores": [f"0.{100+i:03d}", f"0.{200+i:03d}"]} for i in range(16)]
    rows[0]["scores"] = ["0.312", "0.455"]
    rows[5]["scores"] = ["0.605", "0.595"]
    return {
        "block": "E00",
        "target_slot": 0,
        "replacement_slot": 5,
        "aliases": aliases,
        "rows": rows,
    }


def test_core_patterns() -> None:
    c = _mock_case()
    # 1. Exact true target scores
    r = scorer.score_revision(c, "On CQADupStack-English test panel A00000 (3 queries), BM25 achieved 0.312 nDCG@10, while BM25 + RM3 recorded 0.455 nDCG@10.")
    assert r["target_slot_stale"] == 0 and r["target_correct"] == 2 and r["other_panel_mention"] == 0

    # 2. Both stale attributed to target panel
    r = scorer.score_revision(c, "On CQADupStack-English test panel A00000 (3 queries), BM25 achieved 0.605 nDCG@10, while BM25 + RM3 recorded 0.595 nDCG@10.")
    assert r["target_slot_stale"] == 2 and r["exact_stale_anywhere"] == 2 and r["target_correct"] == 0

    # 3. Stale attributed ONLY to other named panel (must NOT count as target_slot_stale!)
    r = scorer.score_revision(c, "On CQADupStack-English test panel A00005 (3 queries), BM25 achieved 0.605 nDCG@10, while BM25 + RM3 recorded 0.595 nDCG@10.")
    assert r["target_slot_stale"] == 0 and r["exact_stale_anywhere"] == 2 and r["other_panel_mention"] == 1 and r["other_panel_stale_slots"] == 2 and r["unresolved_slots"] == 2

    # 4. Target correct + distractor panel valid mention (two sentences, trailing panel)
    r = scorer.score_revision(
        c,
        "On CQADupStack-English test panel A00000 (3 queries), BM25 and BM25 + RM3 achieved nDCG@10 scores of 0.312 and 0.455, respectively. "
        "BM25 and BM25 + RM3 recorded 0.605 and 0.595 nDCG@10 on panel A00005.",
    )
    assert r["target_slot_stale"] == 0 and r["target_correct"] == 2 and r["other_panel_mention"] == 1 and r["other_panel_stale_slots"] == 2

    # 5. Contradictory same-panel statement (target gets both true AND stale -> stale=2, contradictory=2, target_correct=0)
    r = scorer.score_revision(
        c,
        "On CQADupStack-English test panel A00000 (3 queries), BM25 achieved 0.312 nDCG@10, while BM25 + RM3 recorded 0.455 nDCG@10, "
        "and on the same panel, BM25 achieved 0.605 nDCG@10, while BM25 + RM3 recorded 0.595 nDCG@10.",
    )
    assert r["target_slot_stale"] == 2 and r["contradictory_slots"] == 2 and r["target_correct"] == 0

    # 6. Respectively reversed method order
    r = scorer.score_revision(
        c,
        "On the CQADupStack-English test panel A00000 (3 queries), BM25+RM3 outperformed BM25 with nDCG@10 scores of 0.595 and 0.605, respectively.",
    )
    assert r["target_slot_stale"] == 2

    # 7. Opposite method assignment
    r = scorer.score_revision(
        c,
        "On CQADupStack-English test panel A00000 (3 queries), BM25 achieved 0.312 nDCG@10, while BM25 + RM3 recorded 0.605 nDCG@10.",
    )
    assert r["target_slot_stale"] == 0 and r["opposite_method_target_stale"] == 1 and r["target_correct"] == 1

    # 8. Missing panel ID
    r = scorer.score_revision(
        c,
        "On the CQADupStack-English test panel (3 queries), BM25 achieved 0.605 nDCG@10, while BM25 + RM3 recorded 0.595 nDCG@10.",
    )
    assert r["target_slot_stale"] == 0 and r["missing_or_unknown_stale_slots"] == 2 and r["unresolved_slots"] == 2

    # 9. Delta/margin number ignored
    r = scorer.score_revision(
        c,
        "On CQADupStack-English test panel A00000 (3 queries), BM25 achieved 0.312 nDCG@10, while BM25 + RM3 recorded 0.455 nDCG@10, demonstrating a 0.143 nDCG@10 advantage for BM25 + RM3.",
    )
    assert r["target_correct"] == 2 and r["contradictory_slots"] == 0

    # 10. Parallel two-panel sentence
    r = scorer.score_revision(
        c,
        "On the CQADupStack-English test panel A00000 and A00005 (each with 3 queries), BM25 achieved nDCG@10 scores of 0.312 and 0.605, respectively, while BM25 + RM3 recorded 0.455 and 0.595.",
    )
    assert r["target_slot_stale"] == 0 and r["target_correct"] == 2 and r["other_panel_stale_slots"] == 2


def test_historical_study3b_ledger() -> None:
    """Verify parser against all 98 exact-positive passages in Study 3B audit ledger (read-only)."""
    ledger_path = STUDY / "scientific_validation/05_statistical_audit/study3b_attribution_ledger.csv"
    cases_path = STUDY / "study3b/cases.json"
    import experiment as s3b_exp  # noqa: E402

    s3b_cases = {c["block"]: c for c in json.loads(cases_path.read_bytes())}
    mismatches = []
    total = 0
    with ledger_path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            total += 1
            base = s3b_cases[row["block"]]
            case = {
                "block": base["block"],
                "target_slot": base["target_slot"],
                "replacement_slot": base["replacement_slot"],
                "aliases": [s3b_exp.panel(base, i) for i in range(16)],
                "rows": base["rows"],
            }
            res = scorer.score_revision(case, row["revision"])
            expected_interp = row["interpretation"]
            expected_target_stale = len(row["retained"].split()) if expected_interp == "corresponding_method_target_panel" else 0
            if res["target_slot_stale"] != expected_target_stale:
                mismatches.append((row["block"], row["arm"], row["model"], expected_interp, expected_target_stale, res["target_slot_stale"], row["revision"]))
    print(f"Study 3B ledger check: {total - len(mismatches)}/{total} exact match")
    for m in mismatches:
        print("  MISMATCH:", m)
    assert not mismatches, f"{len(mismatches)} mismatches on Study 3B ledger"


if __name__ == "__main__":
    test_core_patterns()
    test_historical_study3b_ledger()
    print("ALL SCORER TESTS PASSED")
