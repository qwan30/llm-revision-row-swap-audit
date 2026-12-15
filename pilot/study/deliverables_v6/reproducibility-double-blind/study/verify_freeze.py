import argparse
import csv
import hashlib
import json
from pathlib import Path

SPLITS = {"train_dev", "calibration_val", "sealed_heldout"}
USAGE_ROLES = {"unit", "shared_context"}
VALID_AMENDMENT_STATUS = {"confirmatory_deterministic_bugfix", "exploratory_post_hoc"}


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def require_text(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing {key}")
    return value.strip()


def resolve_under(root: Path, rel: str, label: str) -> Path:
    path = (root / rel).resolve()
    if Path(rel).is_absolute() or not path.is_relative_to(root):
        raise ValueError(f"{label} leaves manifest directory: {rel}")
    return path


def verify_lineage(
    path: Path,
    *,
    allow_cross_split_context: bool = False,
    cluster_dependence_mode: str | None = None,
) -> None:
    unit_memberships: dict[str, tuple[str, str]] = {}
    context_memberships: dict[str, set[tuple[str, str]]] = {}
    block_splits: dict[str, str] = {}

    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, delimiter="\t", strict=True)
        fnames = rows.fieldnames or []
        has_role = len(fnames) >= 4 and fnames[:4] == ["split", "block_id", "source_group_id", "usage_role"]
        if not has_role and fnames != ["split", "block_id", "source_group_id"]:
            raise ValueError("lineage TSV must start with split, block_id, source_group_id (optional 4th column: usage_role)")

        for row in rows:
            if None in row:
                raise ValueError(f"invalid lineage row {rows.line_num}")
            split = require_text(row, "split")
            block = require_text(row, "block_id")
            origin = require_text(row, "source_group_id")
            role = require_text(row, "usage_role") if has_role else "unit"
            if split not in SPLITS or role not in USAGE_ROLES:
                raise ValueError(f"invalid lineage row {rows.line_num}")
            if block_splits.setdefault(block, split) != split:
                raise ValueError(f"block {block} crosses splits")
            if role == "unit":
                previous = unit_memberships.setdefault(origin, (split, block))
                if previous != (split, block):
                    raise ValueError(f"source group {origin} reused in {previous} and {(split, block)}")
            else:
                context_memberships.setdefault(origin, set()).add((split, block))

    if set(block_splits.values()) != SPLITS:
        raise ValueError("lineage must cover all three splits")

    for origin, memberships in context_memberships.items():
        if origin in unit_memberships:
            raise ValueError(f"source group {origin} appears as both unit and shared_context")
        splits = {s for s, _ in memberships}
        if len(splits) > 1 and not allow_cross_split_context:
            raise ValueError(f"shared_context {origin} crosses splits without allow_cross_split_context=true")
        if len(memberships) > 1 and not (cluster_dependence_mode and cluster_dependence_mode.strip()):
            raise ValueError(f"shared_context {origin} reused across blocks without cluster_dependence_mode")


def verify_pilot_receipts(
    receipts_path: Path,
    run_id: str,
    expected_ids: list[str],
    frozen_paths: dict[str, Path],
    *,
    require_pilot_controls: bool = False,
) -> None:
    seen: set[str] = set()
    outcome_classes: set[str] = set()
    with receipts_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("each pilot receipt must be a JSON object")
            attempt = require_text(row, "attempt_id")
            if attempt in seen or row.get("run_id") != run_id:
                raise ValueError(f"duplicate pilot receipt or wrong run_id: {attempt}")
            if row.get("status") != "completed":
                raise ValueError(f"pilot attempt did not complete: {attempt}")
            if row.get("source_kind") not in ("model", "measurement"):
                raise ValueError(f"fixture or unknown execution source: {attempt}")
            require_text(row, "backend")
            require_text(row, "backend_version")
            if any(require_text(row, key) not in frozen_paths for key in ("input", "output")):
                raise ValueError(f"pilot input/output missing from frozen_files: {attempt}")
            if isinstance(row.get("outcome_class"), str) and row["outcome_class"].strip():
                outcome_classes.add(row["outcome_class"].strip())
            seen.add(attempt)
    if seen != set(expected_ids):
        raise ValueError("pilot receipts do not match expected attempt IDs")
    if require_pilot_controls:
        for required_cls in ("positive_control", "negative_control"):
            if required_cls not in outcome_classes:
                raise ValueError(f"require_pilot_controls=true requires a completed {required_cls} receipt")


def verify_amendments(manifest: dict, root: Path, frozen: dict[str, str], frozen_paths: dict[str, Path]) -> None:
    amendments = manifest.get("amendments")
    if amendments is None:
        return
    if not isinstance(amendments, list) or not amendments:
        raise ValueError("amendments must be a non-empty list when declared")
    orig_frozen = manifest.get("original_frozen_files")
    if not isinstance(orig_frozen, dict) or set(orig_frozen.keys()) != set(frozen.keys()):
        raise ValueError("original_frozen_files must match frozen_files keys when amendments are present")
    snap_rel = require_text(manifest, "pre_freeze_snapshots_dir")
    snap_root = resolve_under(root, snap_rel, "pre_freeze_snapshots_dir")
    if not snap_root.is_dir():
        raise ValueError(f"missing pre_freeze_snapshots_dir: {snap_rel}")

    raw_outputs = manifest.get("raw_output_files")
    if raw_outputs is not None:
        if not isinstance(raw_outputs, list) or not raw_outputs:
            raise ValueError("raw_output_files must be a non-empty list")
        for rel in raw_outputs:
            if rel not in frozen_paths:
                raise ValueError(f"raw_output_file missing from frozen_files: {rel}")
            if frozen[rel] != orig_frozen[rel]:
                raise ValueError(f"raw_output_file changed after pre-freeze lock: {rel}")

    for entry in amendments:
        if not isinstance(entry, dict):
            raise ValueError("each amendment entry must be an object")
        rel = require_text(entry, "file")
        status = require_text(entry, "inference_status")
        if status not in VALID_AMENDMENT_STATUS:
            raise ValueError(f"invalid amendment inference_status for {rel}: {status}")
        if rel not in frozen:
            raise ValueError(f"amended file missing from frozen_files: {rel}")
        snap_rel_path = snap_root / rel
        snap_base_path = snap_root / Path(rel).name
        snap_file = snap_rel_path if snap_rel_path.is_file() else snap_base_path
        if not snap_file.is_file():
            raise ValueError(f"missing pre-freeze snapshot for amended file: {rel}")
        if sha256(snap_file) != orig_frozen[rel]:
            raise ValueError(f"pre-freeze snapshot hash mismatch for {rel}")


def verify_freeze(manifest_path: Path, review_path: Path) -> tuple[str, str]:
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    if not isinstance(manifest, dict):
        raise ValueError("freeze manifest must be a JSON object")
    run_id = require_text(manifest, "run_id")
    executor = require_text(manifest, "executor_session")
    frozen = manifest.get("frozen_files")
    if not isinstance(frozen, dict) or not frozen:
        raise ValueError("expected a nonempty frozen_files object of relative paths and SHA-256 digests")

    root = manifest_path.resolve().parent
    paths: dict[str, Path] = {}
    for name, expected in frozen.items():
        path = resolve_under(root, name, "frozen path")
        if sha256(path) != expected:
            raise ValueError(f"frozen file digest mismatch: {name}")
        paths[name] = path

    required_paths: dict[str, Path] = {}
    for field in ("protocol", "analysis", "rubric", "lineage", "pilot_receipts"):
        name = require_text(manifest, field)
        if name not in paths:
            raise ValueError(f"{field} must refer to a frozen file: {name}")
        required_paths[field] = paths[name]

    verify_lineage(
        required_paths["lineage"],
        allow_cross_split_context=bool(manifest.get("allow_cross_split_context", False)),
        cluster_dependence_mode=manifest.get("cluster_dependence_mode"),
    )

    expected_ids = manifest.get("expected_attempt_ids")
    if (
        not isinstance(expected_ids, list)
        or not expected_ids
        or any(not isinstance(k, str) or not k.strip() for k in expected_ids)
        or len(set(expected_ids)) != len(expected_ids)
    ):
        raise ValueError("expected_attempt_ids must contain unique, nonempty pilot attempt IDs")
    verify_pilot_receipts(
        required_paths["pilot_receipts"],
        run_id,
        expected_ids,
        paths,
        require_pilot_controls=bool(manifest.get("require_pilot_controls", False)),
    )
    verify_amendments(manifest, root, frozen, paths)

    review = json.loads(review_path.read_bytes())
    digest = hashlib.sha256(manifest_bytes).hexdigest()
    if not isinstance(review, dict) or review.get("run_id") != run_id or review.get("manifest_sha256") != digest:
        raise ValueError("review is for a different run or snapshot")
    if review.get("verdict") != "pass" or require_text(review, "reviewer_session") == executor:
        raise ValueError("freeze requires a passing review from a separate session")
    return run_id, digest


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify three-split research lineage, pilot controls, and freeze integrity.")
    parser.add_argument("--lineage-only", type=Path, help="Check a standalone lineage TSV before freezing.")
    parser.add_argument("--allow-cross-split-context", action="store_true")
    parser.add_argument("--cluster-dependence-mode", type=str, default=None)
    parser.add_argument("manifest", nargs="?", type=Path)
    parser.add_argument("review", nargs="?", type=Path)
    args = parser.parse_args()
    try:
        if args.lineage_only is not None:
            verify_lineage(
                args.lineage_only,
                allow_cross_split_context=args.allow_cross_split_context,
                cluster_dependence_mode=args.cluster_dependence_mode,
            )
            print(f"PASS lineage {args.lineage_only}")
            return
        if args.manifest is None or args.review is None:
            parser.error("manifest and review paths are required unless --lineage-only is set")
        run_id, digest = verify_freeze(args.manifest, args.review)
    except (OSError, ValueError, csv.Error, RuntimeError, json.JSONDecodeError) as error:
        parser.exit(1, f"BLOCKED: {error}\n")
    print(f"PASS freeze {run_id} sha256:{digest}")


if __name__ == "__main__":
    main()
