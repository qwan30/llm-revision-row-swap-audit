"""Audit exact slot filling using frozen masked SciGen drafts and table cells."""

import argparse
import hashlib
import json
from pathlib import Path

from build import decimal_cell
from scorer import PLACEHOLDER_RE, extract_numbers, score_revision

HERE = Path(__file__).resolve().parent
TEX = HERE.parents[1] / "paper_v6" / "scigen_exact_span.tex"


def fill_known_slots(case):
    draft = case["masked_draft"]
    if PLACEHOLDER_RE.findall(draft) != ["<VAL_1>", "<VAL_2>"]:
        raise ValueError(f"Unexpected placeholders in {case['block']}")
    row = case["rows"][case["target_row_index"]]
    lookup = [decimal_cell(row[col]) for col in case["target_col_indices"]]
    if len(lookup) != 2 or None in lookup:
        raise ValueError(f"Expected two numeric target cells in {case['block']}")
    left, middle, right = PLACEHOLDER_RE.split(draft)
    return left + lookup[0] + middle + lookup[1] + right


def render():
    freeze = json.loads((HERE / "freeze.json").read_bytes())["frozen_files"]
    for name in ("cases.json", "scorer.py", "build.py"):
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != freeze[name]:
            raise ValueError(f"SciGen freeze mismatch for {name}")
    cases = [c for c in json.loads((HERE / "cases.json").read_bytes()) if c["split"] == "sealed_heldout"]
    if not cases or len({c["block"] for c in cases}) != len(cases):
        raise ValueError("Expected distinct held-out SciGen blocks")
    revisions = [fill_known_slots(c) for c in cases]
    scores = [score_revision(c, revision) for c, revision in zip(cases, revisions, strict=True)]
    # Slot filling leaves all text between placeholders intact.
    background = sum(len(extract_numbers(c["masked_draft"])[0]) for c in cases)
    values = {
        "ScigenPatchCases": len(cases),
        "ScigenPatchSlots": 2 * len(cases),
        "ScigenPatchTargets": sum(s["target_recovered"] for s in scores),
        "ScigenPatchDonors": sum(s["stale_retained"] for s in scores),
        "ScigenPatchExact": sum(c["human_draft"] == r for c, r in zip(cases, revisions, strict=True)),
        "ScigenPatchBackground": background,
        "ScigenPatchRouge": f"{sum(s['masked_rouge_l'] for s in scores) / len(scores):.3f}",
    }
    return "".join(f"\\newcommand{{\\{name}}}{{{value}}}\n" for name, value in values.items()).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify the archived TeX against frozen inputs")
    args = parser.parse_args()
    rendered = render()
    if args.check:
        if TEX.read_bytes() != rendered:
            raise ValueError("SciGen exact-span comparison TeX differs from the archived inputs")
        print("PASS exact-span comparison")
    else:
        TEX.write_bytes(rendered)


if __name__ == "__main__":
    main()
