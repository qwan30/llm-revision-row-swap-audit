from __future__ import annotations

import re
from typing import Literal

SplitRole = Literal["train_dev", "calibration_val", "sealed_heldout"]
DifficultyRung = Literal["L1_preserve", "L2_lookup_8row", "L3_correct_16row"]

REQUIRED_SPLITS = ("train_dev", "calibration_val", "sealed_heldout")
PII_PATTERNS = (
    re.compile(r"[A-Za-z]:\\+Users\\+[^\\\s\"']+", re.I),
    re.compile(r"[A-Za-z]:/Users/[^/\s\"']+", re.I),
    re.compile(r"(?:^|[\s(\"'=])/Users/[A-Za-z0-9._-]+", re.I),
    re.compile(r"(?:^|[\s(\"'=])/home/[A-Za-z0-9._-]+", re.I),
    re.compile(r"Redacted\s+Author\s+Name", re.I),
)
PUNCT_SPACE_LEAK = re.compile(r"\s+[.,;:!?)]")
RESIDUAL_ID_LEAK = re.compile(
    r"\[[^\]]*(?:\bR[A-Z]?-[A-Z0-9]{4,}\b|\b[A-F0-9]{8,12}\b)[^\]]*\]|\[(?![^\]]*\d+\.\d+)[^\]]*\]|\(\s*result\s*id\b[^)]*\)|\bR-[A-Z0-9]{6,}\b|,\s*,|\.\s*\.|:\s*,",
    re.I,
)


def validate_split_disjointness(splits: dict[str, list[tuple[str, str]]]) -> bool:
    if tuple(sorted(splits.keys())) != tuple(sorted(REQUIRED_SPLITS)):
        return False
    seen: set[tuple[str, str]] = set()
    for items in splits.values():
        if not items:
            return False
        item_set = set(items)
        if len(item_set) != len(items) or not seen.isdisjoint(item_set):
            return False
        seen.update(item_set)
    return True


def validate_target_panel_disjointness(target_panels: list[tuple[str, list[str]]]) -> bool:
    seen: set[tuple[str, str]] = set()
    for dataset, qids in target_panels:
        if not qids:
            return False
        pairs = {(dataset, q) for q in qids}
        if len(pairs) != len(qids) or not seen.isdisjoint(pairs):
            return False
        seen.update(pairs)
    return True


def scan_for_pii_leaks(text: str) -> list[str]:
    hits = []
    for pattern in PII_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(match.group(0).strip())
    return hits


def check_run_isolation(
    input_tokens: int,
    agent_messages: int,
    stderr_warnings: int,
    max_input_tokens: int = 1600,
) -> bool:
    return (
        0 < input_tokens <= max_input_tokens
        and agent_messages == 1
        and stderr_warnings == 0
    )


def validate_blinding_parity(ac_passages: list[str], bd_passages: list[str]) -> bool:
    ac_space = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in ac_passages)
    bd_space = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in bd_passages)
    ac_res = sum(bool(RESIDUAL_ID_LEAK.search(p)) for p in ac_passages)
    bd_res = sum(bool(RESIDUAL_ID_LEAK.search(p)) for p in bd_passages)
    return ac_space == 0 and bd_space == 0 and ac_res == 0 and bd_res == 0
