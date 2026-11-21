import re
from typing import Literal

SplitRole = Literal["train_dev", "calibration_val", "sealed_heldout"]
DifficultyRung = Literal["L1_preserve", "L2_lookup_8row", "L3_correct_16row"]

REQUIRED_SPLITS = ("train_dev", "calibration_val", "sealed_heldout")
PII_PATTERNS = (
    re.compile(r"C:\\+Users\\+NITRO", re.I),
    re.compile(r"C:/Users/NITRO", re.I),
    re.compile(r"Trần\s+Thanh\s+Quân", re.I),
    re.compile(r"Tran\s+Thanh\s+Quan", re.I),
)
PUNCT_SPACE_LEAK = re.compile(r"\s+[.,;:!?)]")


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


def scan_for_pii_leaks(text: str) -> list[str]:
    hits = []
    for pattern in PII_PATTERNS:
        for match in pattern.finditer(text):
            hits.append(match.group(0))
    return hits


def check_run_isolation(
    input_tokens: int,
    agent_messages: int,
    stderr_warnings: int,
    max_input_tokens: int = 1200,
) -> bool:
    return (
        0 < input_tokens <= max_input_tokens
        and agent_messages == 1
        and stderr_warnings == 0
    )


def validate_blinding_parity(ac_passages: list[str], bd_passages: list[str]) -> bool:
    ac_leaks = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in ac_passages)
    bd_leaks = sum(bool(PUNCT_SPACE_LEAK.search(p)) for p in bd_passages)
    return ac_leaks == 0 and bd_leaks == 0
