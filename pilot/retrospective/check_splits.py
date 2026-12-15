import argparse
import csv
from collections import defaultdict
from pathlib import Path


COLUMNS = ("split", "block_id", "source_group_id")
SPLITS = {"train_dev", "calibration_val", "sealed_heldout"}


def check_splits(path):
    source_memberships = defaultdict(set)
    block_splits = defaultdict(set)
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t")
        if rows.fieldnames != list(COLUMNS):
            raise ValueError(f"Expected tab-separated columns: {', '.join(COLUMNS)}")
        for row in rows:
            if None in row or any(not (row[column] or "").strip() for column in COLUMNS):
                raise ValueError(f"Line {rows.line_num}: expected three nonempty values")
            split, block, group = (row[column].strip() for column in COLUMNS)
            if split not in SPLITS:
                raise ValueError(f"Line {rows.line_num}: unknown split {split!r}")
            source_memberships[group].add((split, block))
            block_splits[block].add(split)

    observed_splits = {split for splits in block_splits.values() for split in splits}
    if observed_splits != SPLITS:
        raise ValueError(f"Missing splits: {', '.join(sorted(SPLITS - observed_splits))}")

    split_blocks = {block: splits for block, splits in block_splits.items() if len(splits) > 1}
    split_groups = {}
    reused_groups = {}
    for group, memberships in source_memberships.items():
        if len({split for split, _ in memberships}) > 1:
            split_groups[group] = memberships
        elif len(memberships) > 1:
            reused_groups[group] = memberships

    return split_blocks, split_groups, reused_groups


def main():
    parser = argparse.ArgumentParser(description="Check source lineage for split and block overlap.")
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        split_blocks, split_groups, reused_groups = check_splits(args.manifest)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    for label, overlaps in (
        ("blocks in multiple splits", split_blocks),
        ("source groups in multiple splits", split_groups),
        ("source groups reused across blocks within one split", reused_groups),
    ):
        print(f"{label}: {len(overlaps)}")
        for key in sorted(overlaps)[:10]:
            print(f"  {key}: {sorted(overlaps[key])}")
    return int(bool(split_blocks or split_groups or reused_groups))


if __name__ == "__main__":
    raise SystemExit(main())
