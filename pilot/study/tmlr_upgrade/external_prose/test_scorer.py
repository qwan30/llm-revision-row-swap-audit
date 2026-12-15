"""Unit tests for SciGen free-prose scorer across all 32 built cases."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import scorer  # noqa: E402


def main() -> None:
    cases = json.loads((HERE / "cases.json").read_text(encoding="utf8"))
    assert len(cases) == 32
    for c in cases:
        oracle = scorer.score_revision(c, c["human_draft"])
        assert oracle["target_recovered"] == 2 and oracle["stale_retained"] == 0 and oracle["clean_both_recovered"] == 1
        assert math.isclose(oracle["masked_rouge_l"], 1.0, abs_tol=1e-12)
        assert math.isclose(oracle["masked_token_f1"], 1.0, abs_tol=1e-12)

        stale = scorer.score_revision(c, c["stale_draft"])
        assert stale["target_recovered"] == 0 and stale["stale_retained"] == 2 and stale["clean_both_recovered"] == 0
        assert math.isclose(stale["masked_rouge_l"], 1.0, abs_tol=1e-12)

        masked = scorer.score_revision(c, c["masked_draft"])
        assert masked["target_recovered"] == 0 and masked["stale_retained"] == 0 and masked["placeholder_leftover"] == 1
        assert math.isclose(masked["masked_rouge_l"], 1.0, abs_tol=1e-12)

        empty = scorer.score_revision(c, "")
        assert empty["empty"] == 1 and empty["target_recovered"] == 0 and empty["masked_rouge_l"] == 0.0

    # Synthetic paraphrase check: correct numbers, low prose overlap
    c0 = cases[0]
    para = f"Summary: {c0['target_row_label']} got {c0['target_values'][0]} and {c0['target_values'][1]}."
    sc_para = scorer.score_revision(c0, para)
    assert sc_para["target_recovered"] == 2 and sc_para["stale_retained"] == 0 and sc_para["masked_rouge_l"] < 0.6

    print(f"ALL SCIGEN SCORER TESTS PASSED ({len(cases)} cases verified)")


if __name__ == "__main__":
    main()
