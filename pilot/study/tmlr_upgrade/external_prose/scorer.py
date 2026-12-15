"""Deterministic numerical accuracy, stale-retention, and number-masked prose preservation scorer for SciGen."""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any

NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+−]?(?:\d+\.\d+|\.\d+|\d+)(?![A-Za-z0-9_]|\.\d)")
PLACEHOLDER_RE = re.compile(r"<VAL_[12]>")
WORD_RE = re.compile(r"<NUM>|[a-z0-9]+(?:['’-][a-z0-9]+)*", re.IGNORECASE)


def _to_decimal(tok: str) -> Decimal | None:
    try:
        return Decimal(tok.replace("−", "-"))
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> tuple[list[str], set[Decimal]]:
    raw = [m.group(0).replace("−", "-") for m in NUMBER_RE.finditer(text)]
    decs = {d for t in raw if (d := _to_decimal(t)) is not None}
    return raw, decs


def mask_numbers_tokens(text: str) -> list[str]:
    """Replace all numeric tokens and slot placeholders with <NUM> and tokenize words."""
    masked = PLACEHOLDER_RE.sub(" <NUM> ", text)
    masked = NUMBER_RE.sub(" <NUM> ", masked)
    return [tok.lower() for tok in WORD_RE.findall(masked)]


def lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        curr = [0] * (len(b) + 1)
        for j, y in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if x == y else (prev[j] if prev[j] >= curr[j - 1] else curr[j - 1])
        prev = curr
    return prev[-1]


def rouge_l_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    lcs = lcs_length(pred_tokens, ref_tokens)
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_tokens)
    rec = lcs / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


def token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    if not pred_tokens or not ref_tokens:
        return 0.0
    c_pred = Counter(pred_tokens)
    c_ref = Counter(ref_tokens)
    overlap = sum((c_pred & c_ref).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_tokens)
    rec = overlap / len(ref_tokens)
    return 2.0 * prec * rec / (prec + rec)


def score_revision(case: dict, revision: str) -> dict[str, Any]:
    raw_nums, dec_nums = extract_numbers(revision)
    raw_set = set(raw_nums)

    target_strs = list(case["target_values"])
    stale_strs = list(case["stale_values"])
    target_decs = [Decimal(v) for v in target_strs]
    stale_decs = [Decimal(v) for v in stale_strs]

    target_recovered = sum(d in dec_nums for d in target_decs)
    target_exact_str = sum(s in raw_set for s in target_strs)
    stale_retained = sum(d in dec_nums for d in stale_decs)
    stale_exact_str = sum(s in raw_set for s in stale_strs)
    placeholder_leftover = int(bool(PLACEHOLDER_RE.search(revision)))

    # Order check when both target values appear in revision
    order_preserved = 0
    if target_recovered == 2:
        pos0 = next((m.start() for m in NUMBER_RE.finditer(revision) if _to_decimal(m.group(0)) == target_decs[0]), -1)
        pos1 = next((m.start() for m in NUMBER_RE.finditer(revision) if _to_decimal(m.group(0)) == target_decs[1]), -1)
        order_preserved = int(0 <= pos0 < pos1)

    pred_toks = mask_numbers_tokens(revision)
    ref_toks = mask_numbers_tokens(case["human_draft"])
    rl = rouge_l_f1(pred_toks, ref_toks)
    tf1 = token_f1(pred_toks, ref_toks)

    return {
        "target_recovered": target_recovered,
        "target_exact_str": target_exact_str,
        "stale_retained": stale_retained,
        "stale_exact_str": stale_exact_str,
        "clean_both_recovered": int(target_recovered == 2 and stale_retained == 0 and placeholder_leftover == 0),
        "any_stale_retained": int(stale_retained > 0),
        "placeholder_leftover": placeholder_leftover,
        "order_preserved": order_preserved,
        "masked_rouge_l": rl,
        "masked_token_f1": tf1,
        "word_count": len(revision.split()),
        "empty": int(not revision.strip()),
    }
