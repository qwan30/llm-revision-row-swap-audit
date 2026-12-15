"""Build strictly disjoint SciGen QLoRA SFT splits (train_dev, calibration_val, sealed_heldout)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
from decimal import Decimal
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
UPGRADE = HERE.parent
EXT_PROSE = UPGRADE / "external_prose"
EXISTING_CASES_PATH = EXT_PROSE / "cases.json"
OUT_CASES_PATH = HERE / "scigen_sft_cases.json"
OUT_LINEAGE_PATH = HERE / "scigen_sft_lineage.tsv"

HASH_SALT = "scigen-sft-v6-20261204"
N_CALIBRATION_VAL = 20
N_SEALED_HELDOUT = 44
MIN_SEALED_HELDOUT = 40


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normalize_paper_id(paper_id: object) -> str:
    return re.sub(r"v\d+$", "", str(paper_id).strip()).lower()


def extract_background_numbers(case: dict[str, Any], scorer_mod) -> list[str]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[str] = []
    for match in scorer_mod.NUMBER_RE.finditer(case["human_draft"]):
        if (match.start() < s0[1] and match.end() > s0[0]) or (match.start() < s1[1] and match.end() > s1[0]):
            continue
        if scorer_mod._to_decimal(match.group(0)) is not None:
            out.append(match.group(0).replace("−", "-"))
    return out


def non_target_row_decimals(case: dict[str, Any], scorer_mod) -> set[Decimal]:
    target_idx = int(case["target_row_index"])
    target_decs: set[Decimal] = set()
    other_decs: set[Decimal] = set()
    for row_idx, row in enumerate(case["rows"]):
        for cell in row:
            _, decs = scorer_mod.extract_numbers(cell)
            if row_idx == target_idx:
                target_decs |= decs
            else:
                other_decs |= decs
    return other_decs - target_decs


def is_valid_sft_case(case: dict[str, Any], scorer_mod) -> bool:
    if len(case.get("spans", [])) != 2 or len(case.get("stale_values", [])) != 2 or len(case.get("target_values", [])) != 2:
        return False
    human_sc = scorer_mod.score_revision(case, case["human_draft"])
    stale_sc = scorer_mod.score_revision(case, case["stale_draft"])
    masked_sc = scorer_mod.score_revision(case, case["masked_draft"])
    if human_sc["clean_both_recovered"] != 1:
        return False
    if stale_sc["stale_retained"] != 2 or stale_sc["target_recovered"] != 0:
        return False
    if masked_sc["placeholder_leftover"] != 1 or masked_sc["stale_retained"] != 0:
        return False
    other_only = non_target_row_decimals(case, scorer_mod)
    stale_decs = {Decimal(v) for v in case["stale_values"]}
    return stale_decs.issubset(other_only)


def load_existing_exclusions() -> tuple[set[str], set[str]]:
    existing = json.loads(EXISTING_CASES_PATH.read_text(encoding="utf8"))
    paper_ids = {normalize_paper_id(c["paper_id"]) for c in existing}
    source_ids = {str(c["source_id"]) for c in existing}
    return paper_ids, source_ids


def build_disjoint_splits() -> tuple[list[dict[str, Any]], list[tuple[str, str, str, str]]]:
    scigen_build = _load_module("scigen_build_mod", EXT_PROSE / "build.py")
    scigen_scorer = _load_module("scigen_scorer_mod", EXT_PROSE / "scorer.py")

    excluded_papers, excluded_sources = load_existing_exclusions()
    candidates = scigen_build.build_candidates()

    fresh: list[dict[str, Any]] = []
    seen_papers: set[str] = set()
    seen_sources: set[str] = set()
    for cand in candidates:
        pid = normalize_paper_id(cand["paper_id"])
        sid = str(cand["source_id"])
        if pid in excluded_papers or sid in excluded_sources:
            continue
        if pid in seen_papers or sid in seen_sources:
            continue
        if not is_valid_sft_case(cand, scigen_scorer):
            continue
        seen_papers.add(pid)
        seen_sources.add(sid)
        bg_nums = extract_background_numbers(cand, scigen_scorer)
        enriched = {
            **cand,
            "paper_id": pid,
            "source_id": sid,
            "background_numbers": bg_nums,
            "background_number_count": len(bg_nums),
        }
        fresh.append(enriched)

    fresh.sort(
        key=lambda c: hashlib.sha256(f"{HASH_SALT}/{c['paper_id']}".encode("utf8")).hexdigest()
    )
    if len(fresh) < N_CALIBRATION_VAL + MIN_SEALED_HELDOUT + 1:
        raise RuntimeError(f"Insufficient fresh SciGen papers: got {len(fresh)}")

    heldout_items = fresh[:N_SEALED_HELDOUT]
    cal_items = fresh[N_SEALED_HELDOUT : N_SEALED_HELDOUT + N_CALIBRATION_VAL]
    train_items = fresh[N_SEALED_HELDOUT + N_CALIBRATION_VAL :]

    ordered_groups = (
        ("train_dev", train_items),
        ("calibration_val", cal_items),
        ("sealed_heldout", heldout_items),
    )

    cases: list[dict[str, Any]] = []
    lineage_rows: list[tuple[str, str, str, str]] = []
    idx = 0
    for split, items in ordered_groups:
        for item in items:
            block_id = f"SFT{idx:03d}"
            cases.append({"block": block_id, "split": split, **item})
            lineage_rows.append((split, block_id, item["paper_id"], "unit"))
            idx += 1

    assert len({c["paper_id"] for c in cases}) == len(cases)
    assert len({c["source_id"] for c in cases}) == len(cases)
    assert not ({c["paper_id"] for c in cases} & excluded_papers)
    assert not ({c["source_id"] for c in cases} & excluded_sources)
    return cases, lineage_rows


def serialize_cases(cases: list[dict[str, Any]]) -> bytes:
    return (json.dumps(cases, indent=2, ensure_ascii=False) + "\n").encode("utf8")


def serialize_lineage(rows: list[tuple[str, str, str, str]]) -> bytes:
    lines = ["split\tblock_id\tsource_group_id\tusage_role"]
    lines.extend("\t".join(r) for r in rows)
    return ("\n".join(lines) + "\n").encode("utf8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify generated files match deterministic build.")
    args = parser.parse_args()

    cases, lineage_rows = build_disjoint_splits()
    cases_bytes = serialize_cases(cases)
    lineage_bytes = serialize_lineage(lineage_rows)

    if args.check:
        if OUT_CASES_PATH.read_bytes() != cases_bytes:
            raise SystemExit("FAIL: scigen_sft_cases.json differs from deterministic build")
        if OUT_LINEAGE_PATH.read_bytes() != lineage_bytes:
            raise SystemExit("FAIL: scigen_sft_lineage.tsv differs from deterministic build")
        print("PASS scigen_sft_prepare --check")
        return

    OUT_CASES_PATH.write_bytes(cases_bytes)
    with OUT_LINEAGE_PATH.open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["split", "block_id", "source_group_id", "usage_role"])
        writer.writerows(lineage_rows)

    counts = {
        split: sum(1 for c in cases if c["split"] == split)
        for split in ("train_dev", "calibration_val", "sealed_heldout")
    }
    heldout_bg = [c["background_number_count"] for c in cases if c["split"] == "sealed_heldout"]
    print(
        f"Wrote {len(cases)} disjoint SciGen SFT cases: "
        f"train_dev={counts['train_dev']}, calibration_val={counts['calibration_val']}, "
        f"sealed_heldout={counts['sealed_heldout']} "
        f"(heldout_bg_cases={sum(n > 0 for n in heldout_bg)}/{len(heldout_bg)}, "
        f"heldout_bg_nums={sum(heldout_bg)})"
    )
    print(f"scigen_sft_cases.json sha256={hashlib.sha256(cases_bytes).hexdigest()}")
    print(f"scigen_sft_lineage.tsv sha256={hashlib.sha256(lineage_bytes).hexdigest()}")


if __name__ == "__main__":
    main()
