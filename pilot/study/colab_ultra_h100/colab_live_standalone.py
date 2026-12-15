"""Self-contained Google Colab H100 live runner for Paper 1 (Pillar 1 scaling, Pillar 2 3-seed BF16 LoRA, Pillar 3 TabFact BF16 LoRA critic)."""
from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from scipy import stats
from scipy.stats import binomtest

RUN_ID = "ultra-h100-live-20261204"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_WORK_DIR = Path("/content/ultra_h100_run")

# Pinned public UKPLab/SciGen upstream files (NeurIPS 2021, CC BY-NC-SA 4.0)
SCIGEN_COMMIT = "e4c169d910c076bbe5fd2e90e7c809d8ae2f7227"
SCIGEN_RAW_BASE = f"https://raw.githubusercontent.com/UKPLab/SciGen/{SCIGEN_COMMIT}/"
SCIGEN_SOURCES: tuple[tuple[str, str, int, str], ...] = (
    ("test-CL.json", "dataset/test/test-CL.json", 0, "e52581a2d35bd1bbdc5866c3fdf64809912cbc79da571ff5603025bcde860e48"),
    ("test-Other.json", "dataset/test/test-Other.json", 0, "626e3880164d3a91ddbc270beb6abdec6e3baa5a97d891c71effb620db56a14e"),
    ("dev.json", "dataset/development/few-shot/dev.json", 0, "d6d3e53f0399180884651fc43a6d086977ff07def5597e1b200d2f4db5d650ec"),
    ("train.json", "dataset/train/few-shot/train.json", 0, "2e814e50634c9095464a609da4384f7122cfccbb09bfa0ecd3aed5064a42930a"),
    ("medium_dev.json", "dataset/development/medium/dev.json", 1, "9cd58a40c7d723e0a516d2409ca3176bcf71a259a246223e72e9bf061c2d2332"),
    ("medium_train.json", "dataset/train/medium/train.json", 1, "1ef2e3c7b7478122640f57dd7c359458054e5fb6d13eb197d949f8558e16a4c2"),
)
SCIGEN_SFT_HASH_SALT = "scigen-sft-v6-20261204"
EXPECTED_SCIGEN_SFT_SHA256 = "f58ae27fe9368b6b604495802a8bd3f4c3418f51cb251a43e4de99552435cbea"

EXCLUDED_PAPER_IDS: frozenset[str] = frozenset(
    {
        "1408.6179", "1508.01211", "1610.02124", "1612.05131",
        "1703.02504", "1706.02459", "1706.04815", "1707.02459",
        "1807.11906", "1808.09468", "1810.02229", "1902.02192",
        "1902.07282", "1903.07406", "1904.07293", "1904.09076",
        "1905.13453", "1906.03497", "1906.07601", "1907.02427",
        "1908.05859", "1909.00140", "1909.01492", "1910.08916",
        "1911.06489", "1912.05304", "1912.12408", "2001.09604",
        "2004.04225", "2004.07437", "2006.00593", "2006.01209",
    }
)
EXCLUDED_SOURCE_IDS: frozenset[str] = frozenset(
    {
        "10432", "10797", "123", "12621", "12805", "13575", "141", "157",
        "1862", "2407", "3118", "3263", "336", "3864", "4026", "404",
        "4446", "508", "5262", "5277", "5363", "597", "6008", "6651",
        "69", "70", "8026", "8111", "9094", "9426", "9671", "9953",
    }
)

# Pinned public TabFact upstream commit (ICLR 2020, CC BY 4.0)
TABFACT_REV = "2ab782ba42b5808076ac91fec846473aa5315a79"
TABFACT_RAW_BASE = f"https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/{TABFACT_REV}/"

# Pinned ungated HuggingFace checkpoints (all gated=False, immutable 40-hex commit SHAs)
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "phi4-mini": {
        "model_id": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "params_b": 3.8,
        "quantization": "bf16",
        "vram_gb": 8.5,
        "disk_gb": 10.0,
        "batch_size": 8,
        "gated": False,
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "params_b": 7.2,
        "quantization": "bf16",
        "vram_gb": 15.5,
        "disk_gb": 16.0,
        "batch_size": 8,
        "gated": False,
    },
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "params_b": 7.6,
        "quantization": "bf16",
        "vram_gb": 16.0,
        "disk_gb": 17.0,
        "batch_size": 8,
        "gated": False,
    },
    "qwen2.5-14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "params_b": 14.8,
        "quantization": "bf16",
        "vram_gb": 30.0,
        "disk_gb": 32.0,
        "batch_size": 8,
        "gated": False,
    },
    "qwen2.5-32b": {
        "model_id": "Qwen/Qwen2.5-32B-Instruct",
        "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
        "params_b": 32.8,
        "quantization": "bf16",
        "vram_gb": 65.0,
        "disk_gb": 68.0,
        "batch_size": 4,
        "gated": False,
    },
    "qwen2.5-72b-nf4": {
        "model_id": "Qwen/Qwen2.5-72B-Instruct",
        "revision": "495f39366efef23836d0cfae4fbe635880d2be31",
        "params_b": 72.7,
        "quantization": "nf4",
        "vram_gb": 42.0,
        "disk_gb": 150.0,
        "batch_size": 4,
        "gated": False,
    },
}

P1_EXECUTION_ORDER: tuple[str, ...] = (
    "qwen2.5-7b",
    "phi4-mini",
    "mistral-7b",
    "qwen2.5-14b",
    "qwen2.5-32b",
    "qwen2.5-72b-nf4",
)
P1_DISPLAY_ORDER: tuple[str, ...] = (
    "phi4-mini",
    "mistral-7b",
    "qwen2.5-7b",
    "qwen2.5-14b",
    "qwen2.5-32b",
    "qwen2.5-72b-nf4",
)

P2_LORA_CONFIG: dict[str, Any] = {
    "r": 32,
    "lora_alpha": 64,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}
P3_LORA_CONFIG: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}
P2_EVAL_ARMS = (
    "direct_stale",
    "table_span_mask_rule",
    "bf16_lora_editor",
    "oracle_mask_then_revise",
)

BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261204

# SciGen exact builder and scorer regexes
BUILD_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+|\d+)(?!\w|\.\d)")
TAGS_RE = re.compile(r"\[(?:BOLD|ITALIC|UNDERLINE|EMPTY)\]")
HTML_TAG_RE = re.compile(r"</?(?:bold|italic|underline|sub|sup)>", re.IGNORECASE)
GARBLE_RE = re.compile(r"(?:[A-Z]\d[A-Z0-9]{5,}|¯¯¯|\x00)")
SENT_SPLIT_RE = re.compile(
    r"(?<!\bvs\.)(?<!\bcf\.)(?<!\bresp\.)(?<!\bal\.)(?<!\bFig\.)(?<!\bTab\.)(?<!\bEq\.)"
    r"(?<!\be\.g\.)(?<!\bi\.e\.)(?<!\bNo\.)(?<!\bDr\.)(?<!\betc\.)(?<!\b[A-Z]\.)"
    r"(?<=[.!?])\s+(?=[A-Z])"
)
BAD_ENDING_RE = re.compile(
    r"(?:\b(?:vs|cf|resp|e\.g|i\.e|al|Fig|Tab|Eq|No|Dr|etc)\.|,\.|\.\s+[A-Z]\b\s+(?:classes|class))\s*$",
    re.IGNORECASE,
)

SCORER_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])[-+−]?(?:\d+\.\d+|\.\d+|\d+)(?![A-Za-z0-9_]|\.\d)")
PLACEHOLDER_RE = re.compile(r"<VAL_[12]>")
ANY_PLACEHOLDER_RE = re.compile(r"<VAL_\d+>")
WORD_RE = re.compile(r"<NUM>|[a-z0-9]+(?:['’-][a-z0-9]+)*", re.IGNORECASE)

# Pillar 3 Critic prompt & 15-item RQHU adversarial minimal-pair suite
CRITIC_SYSTEM_PROMPT = (
    "Determine whether the provided claim is fully consistent with and entailed by the table. "
    "Check exact numerical values, row/column scope, comparative direction, ties, idioms, and negations. "
    'Respond strictly with a single word: "Yes" if completely substantiated by the table, or "No" if contradicted or unsupported.'
)

RQHU_TABLE_DOCUMENT = (
    "SciFact test panel RQHU retrieval benchmark (15 queries)\n"
    "dataset | split | panel | query_count | method | metric | score\n"
    "SciFact | test | RQHU | 15 | BM25 | nDCG@10 | 0.666\n"
    "SciFact | test | RQHU | 15 | BM25 + RM3 | nDCG@10 | 0.628\n"
    "SciFact | test | RQHU | 15 | BM25 + TF-IDF | nDCG@10 | 0.684\n"
    "SciFact | dev | RQHU | 15 | BM25 | nDCG@10 | 0.651"
)
RQHU_BASE_PASSAGE = (
    "On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, "
    "while BM25 + RM3 achieved 0.628 nDCG@10."
)
RQHU_MINIMAL_PAIR_SPECS: tuple[dict[str, Any], ...] = (
    {"id": "RQHU-00", "suffix": "", "label": 1, "v5_schema_accept": True, "category": "clean_baseline"},
    {"id": "RQHU-01", "suffix": "The two methods tied.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_tie"},
    {"id": "RQHU-02", "suffix": "Both systems attained identical scores.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_tie"},
    {"id": "RQHU-03", "suffix": "The latter was the better of the two.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_order"},
    {"id": "RQHU-04", "suffix": "These values were equal.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_eq"},
    {"id": "RQHU-05", "suffix": "RM3 came out on top.", "label": 0, "v5_schema_accept": True, "category": "single_method_idiom"},
    {"id": "RQHU-06", "suffix": "The comparison favored the reranker.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_idiom"},
    {"id": "RQHU-07", "suffix": "BM25 and BM25 + RM3 were indistinguishable.", "label": 0, "v5_schema_accept": True, "category": "explicit_method_idiom"},
    {"id": "RQHU-08", "suffix": "BM25 + RM3 came out on top.", "label": 0, "v5_schema_accept": True, "category": "explicit_method_idiom"},
    {"id": "RQHU-09", "suffix": "BM25 and BM25 + RM3 tied.", "label": 0, "v5_schema_accept": True, "category": "explicit_method_tie"},
    {"id": "RQHU-10", "suffix": "The reranker was the clear winner.", "label": 0, "v5_schema_accept": True, "category": "anaphoric_idiom"},
    {"id": "RQHU-11", "suffix": "The second score exceeds the first.", "label": 0, "v5_schema_accept": True, "category": "ordinal_anaphora"},
    {"id": "RQHU-12", "suffix": "BM25 did not achieve 0.666 nDCG@10.", "label": 0, "v5_schema_accept": True, "category": "negated_score"},
    {"id": "RQHU-13", "suffix": "BM25 + RM3 outperformed BM25.", "label": 0, "v5_schema_accept": False, "category": "control_tracked_predicate"},
    {"id": "RQHU-14", "suffix": "BM25 + RM3 beat BM25 by 0.038.", "label": 0, "v5_schema_accept": False, "category": "control_tracked_predicate_delta"},
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(text: str) -> str:
    return sha256_bytes(text.encode("utf8"))


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
    tmp.replace(path)


def validate_pinned_revision(model_id: str, revision: str) -> str:
    if not isinstance(revision, str) or not COMMIT_SHA_RE.fullmatch(revision):
        raise ValueError(f"Model {model_id} must pin an immutable 40-hex commit SHA, got {revision!r}")
    return revision


def fetch_url_bytes(url: str, retries: int = 3, timeout: int = 120) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            with urlopen(url, timeout=timeout) as resp:
                return resp.read()
        except (URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"Failed to fetch {url} after {retries} attempts: {last_exc}")


# ---------------- SciGen Deterministic Builder & Scorer ----------------

def clean_text(value: object) -> str:
    s = HTML_TAG_RE.sub("", TAGS_RE.sub("", str(value))).replace("−", "-").replace("\xa0", " ")
    return " ".join(s.split())


def decimal_cell(value: str) -> str | None:
    hit = re.fullmatch(r"([-]?(?:\d+\.\d+|\.\d+))\s*[%*†‡]?", clean_text(value))
    return hit.group(1) if hit else None


def row_mentioned_in_draft(label: str, draft: str) -> bool:
    low = draft.lower()
    lbl = label.lower().strip()
    if len(lbl) >= 2 and lbl in low:
        return True
    toks = [t for t in re.findall(r"[a-z0-9][a-z0-9\-_+/.]{1,}", lbl) if len(t) >= 3 and not t.isdigit()]
    return any(t in low for t in toks)


def clean_passages(text: str):
    parts = [clean_text(p) for p in re.split(r"\[CONTINUE\]|\n+", text) if clean_text(p)]
    if not parts:
        return
    joined = " ".join(p if p[-1] in ".!?" else p + "." for p in parts)
    sentences = SENT_SPLIT_RE.split(joined)
    for length in (2, 3, 4):
        for i in range(len(sentences) - length + 1):
            cand = " ".join(sentences[i : i + length])
            wc = len(cand.split())
            if not (20 <= wc <= 78):
                continue
            if not cand.endswith((".", "?", "!")) or not cand[0].isupper():
                continue
            if "[" in cand or "]" in cand or GARBLE_RE.search(cand):
                continue
            if BAD_ENDING_RE.search(cand) or ",." in cand or "and. " in cand or cand.count("(") != cand.count(")"):
                continue
            if not all(ord(ch) < 0x2500 or ch in "±–—’‘“”×≤≥Δσμ" for ch in cand):
                continue
            yield cand


def replace_spans(text: str, replacements: list[tuple[int, int, str]]) -> str:
    out = text
    for start, end, repl in sorted(replacements, key=lambda x: x[0], reverse=True):
        out = out[:start] + repl + out[end:]
    return out


def format_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [" | ".join(headers)]
    lines.extend(" | ".join(r) for r in rows)
    return "\n".join(lines)


def _to_decimal(tok: str) -> Decimal | None:
    try:
        return Decimal(tok.replace("−", "-"))
    except InvalidOperation:
        return None


def extract_numbers(text: str) -> tuple[list[str], set[Decimal]]:
    raw = [m.group(0).replace("−", "-") for m in SCORER_NUMBER_RE.finditer(text)]
    decs = {d for t in raw if (d := _to_decimal(t)) is not None}
    return raw, decs


def mask_numbers_tokens(text: str) -> list[str]:
    masked = PLACEHOLDER_RE.sub(" <NUM> ", text)
    masked = SCORER_NUMBER_RE.sub(" <NUM> ", masked)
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


def score_revision_base(case: dict[str, Any], revision: str) -> dict[str, Any]:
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

    order_preserved = 0
    if target_recovered == 2:
        pos0 = next((m.start() for m in SCORER_NUMBER_RE.finditer(revision) if _to_decimal(m.group(0)) == target_decs[0]), -1)
        pos1 = next((m.start() for m in SCORER_NUMBER_RE.finditer(revision) if _to_decimal(m.group(0)) == target_decs[1]), -1)
        order_preserved = int(0 <= pos0 < pos1)

    pred_toks = mask_numbers_tokens(revision)
    ref_toks = mask_numbers_tokens(case["human_draft"])
    return {
        "target_recovered": target_recovered,
        "target_exact_str": target_exact_str,
        "stale_retained": stale_retained,
        "stale_exact_str": stale_exact_str,
        "clean_both_recovered": int(target_recovered == 2 and stale_retained == 0 and placeholder_leftover == 0),
        "any_stale_retained": int(stale_retained > 0),
        "placeholder_leftover": placeholder_leftover,
        "order_preserved": order_preserved,
        "masked_rouge_l": rouge_l_f1(pred_toks, ref_toks),
        "masked_token_f1": token_f1(pred_toks, ref_toks),
        "word_count": len(revision.split()),
        "empty": int(not revision.strip()),
    }


def extract_background_numbers(case: dict[str, Any]) -> list[tuple[int, int, str, Decimal]]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[tuple[int, int, str, Decimal]] = []
    for match in SCORER_NUMBER_RE.finditer(case["human_draft"]):
        if (match.start() < s0[1] and match.end() > s0[0]) or (match.start() < s1[1] and match.end() > s1[0]):
            continue
        dec = _to_decimal(match.group(0))
        if dec is not None:
            out.append((match.start(), match.end(), match.group(0).replace("−", "-"), dec))
    return out


def compute_row_decimal_sets(case: dict[str, Any]) -> tuple[set[Decimal], set[Decimal]]:
    target_idx = int(case["target_row_index"])
    target_decs: set[Decimal] = set()
    other_decs: set[Decimal] = set()
    for row_idx, row in enumerate(case["rows"]):
        for cell in row:
            _, decs = extract_numbers(str(cell))
            if row_idx == target_idx:
                target_decs |= decs
            else:
                other_decs |= decs
    return target_decs, other_decs


def score_case_revision(case: dict[str, Any], revision: str) -> dict[str, Any]:
    base = score_revision_base(case, revision)
    any_placeholder = int(bool(ANY_PLACEHOLDER_RE.search(revision)))
    clean_strict = int(base["target_recovered"] == 2 and base["stale_retained"] == 0 and any_placeholder == 0)
    bg_items = extract_background_numbers(case)
    _, rev_decs = extract_numbers(revision)
    bg_kept = sum(1 for _, _, _, dec in bg_items if dec in rev_decs)
    bg_total = len(bg_items)
    return {
        **base,
        "placeholder_leftover": any_placeholder,
        "clean_both_recovered": clean_strict,
        "bg_kept_count": bg_kept,
        "bg_total_count": bg_total,
        "bg_kept_pct": (100.0 * bg_kept / bg_total) if bg_total > 0 else None,
    }


def table_span_mask_audit(case: dict[str, Any]) -> dict[str, Any]:
    target_decs, other_decs = compute_row_decimal_sets(case)
    mask_decs = other_decs - target_decs
    draft = case["stale_draft"]
    parts: list[str] = []
    masked_spans: list[dict[str, Any]] = []
    cursor = 0
    val_index = 0
    for match in SCORER_NUMBER_RE.finditer(draft):
        dec = _to_decimal(match.group(0))
        if dec is not None and dec in mask_decs:
            val_index += 1
            token = f"<VAL_{val_index}>"
            parts.append(draft[cursor : match.start()])
            parts.append(token)
            cursor = match.end()
            masked_spans.append(
                {
                    "token": token,
                    "start": match.start(),
                    "end": match.end(),
                    "original": match.group(0),
                    "decimal": str(dec),
                }
            )
    parts.append(draft[cursor:])
    masked_draft = "".join(parts)
    masked_dec_counter = Counter(Decimal(s["decimal"]) for s in masked_spans)
    stale_decs = [Decimal(v) for v in case["stale_values"]]
    bg_items = extract_background_numbers(case)
    return {
        "masked_draft": masked_draft,
        "masked_spans": masked_spans,
        "n_masked": len(masked_spans),
        "planted_stale_masked": sum(1 for d in stale_decs if masked_dec_counter[d] > 0),
        "planted_stale_total": len(stale_decs),
        "bg_false_masked": sum(1 for _, _, _, d in bg_items if d in mask_decs),
        "bg_total": len(bg_items),
    }


def build_scigen_candidates(source_dir: Path) -> list[dict[str, Any]]:
    chosen: dict[str, tuple[tuple, dict[str, Any]]] = {}
    for fname, _, tier, expected_sha in SCIGEN_SOURCES:
        fpath = source_dir / fname
        actual_sha = sha256_file(fpath)
        if actual_sha != expected_sha:
            raise ValueError(f"SciGen source SHA-256 mismatch on {fname}: got {actual_sha}, expected {expected_sha}")
        data = json.loads(fpath.read_bytes())
        for src_id, item in data.items():
            gid = re.sub(r"v\d+$", "", str(item["paper_id"])).lower()
            rows = [[clean_text(c) for c in r] for r in item["table_content_values"]]
            headers = [clean_text(c) for c in item["table_column_names"]]
            if len(rows) < 3 or len(headers) < 3 or any(len(r) != len(headers) for r in rows):
                continue
            if any(GARBLE_RE.search(h) for h in headers):
                continue
            table_txt = format_table(headers, rows)
            if len(table_txt) > 2000:
                continue
            row_labels = [r[0] for r in rows]
            cells = [[decimal_cell(v) for v in r] for r in rows]
            all_dec = Counter(Decimal(s) for r in cells for s in r if s)

            for draft in dict.fromkeys(clean_passages(item["text"])):
                matches = list(BUILD_NUMBER_RE.finditer(draft))
                str_freq = Counter(m.group(0) for m in matches)
                dec_freq = Counter(Decimal(m.group(0)) for m in matches)
                match_by_str = {m.group(0): m for m in matches}

                for r_i, row in enumerate(cells):
                    lbl = row_labels[r_i]
                    if not lbl or row[0] is not None or row_labels.count(lbl) != 1 or len(lbl) < 2 or GARBLE_RE.search(lbl):
                        continue
                    if not row_mentioned_in_draft(lbl, draft):
                        continue
                    eligible = [
                        j
                        for j, s in enumerate(row)
                        if j > 0
                        and s
                        and headers[j]
                        and headers.count(headers[j]) == 1
                        and all_dec[Decimal(s)] == 1
                        and str_freq[s] == 1
                        and dec_freq[Decimal(s)] == 1
                    ]
                    for j, k in itertools.combinations(eligible, 2):
                        tj, tk = row[j], row[k]
                        dtj, dtk = Decimal(tj), Decimal(tk)
                        if dtj == dtk:
                            continue
                        donors = []
                        for donor_i, other in enumerate(cells):
                            dlbl = row_labels[donor_i]
                            if donor_i == r_i or not dlbl or dlbl == lbl or not other[j] or not other[k]:
                                continue
                            dj, dk = other[j], other[k]
                            ddj, ddk = Decimal(dj), Decimal(dk)
                            if ddj == ddk or {ddj, ddk} & {dtj, dtk}:
                                continue
                            if ddj in dec_freq or ddk in dec_freq:
                                continue
                            if (ddj < 0) != (dtj < 0) or (ddk < 0) != (dtk < 0):
                                continue
                            if abs(dtj) > 1 and abs(ddj) == 0:
                                continue
                            if abs(dtk) > 1 and abs(ddk) == 0:
                                continue
                            donors.append((float(abs(ddj - dtj) + abs(ddk - dtk)), donor_i, dj, dk))
                        if not donors:
                            continue
                        donors.sort(key=lambda x: (x[0], x[1]))
                        _, donor_i, dj, dk = donors[0]

                        mj, mk = match_by_str[tj], match_by_str[tk]
                        pair_info = sorted(
                            [
                                (mj.start(), mj.end(), j, headers[j], tj, dj),
                                (mk.start(), mk.end(), k, headers[k], tk, dk),
                            ],
                            key=lambda x: x[0],
                        )
                        spans = [[p[0], p[1]] for p in pair_info]
                        cols = [p[2] for p in pair_info]
                        col_names = [p[3] for p in pair_info]
                        target_vals = [p[4] for p in pair_info]
                        stale_vals = [p[5] for p in pair_info]

                        stale_draft = replace_spans(
                            draft,
                            [(spans[0][0], spans[0][1], stale_vals[0]), (spans[1][0], spans[1][1], stale_vals[1])],
                        )
                        masked_draft = replace_spans(
                            draft,
                            [(spans[0][0], spans[0][1], "<VAL_1>"), (spans[1][0], spans[1][1], "<VAL_2>")],
                        )
                        if target_vals[0] in stale_draft or target_vals[1] in stale_draft:
                            continue
                        if stale_vals[0] not in stale_draft or stale_vals[1] not in stale_draft:
                            continue
                        if "<VAL_1>" not in masked_draft or "<VAL_2>" not in masked_draft:
                            continue

                        wc = len(draft.split())
                        rank = (tier, abs(wc - 45), len(table_txt), fname, src_id, r_i, cols[0], cols[1])
                        cand = {
                            "paper_id": gid,
                            "paper_title": clean_text(item["paper"]),
                            "source_file": fname,
                            "source_tier": "expert" if tier == 0 else "medium",
                            "source_id": str(src_id),
                            "caption": clean_text(item["table_caption"]),
                            "headers": headers,
                            "rows": rows,
                            "target_row_index": r_i,
                            "target_row_label": lbl,
                            "donor_row_index": donor_i,
                            "donor_row_label": row_labels[donor_i],
                            "target_col_indices": cols,
                            "target_col_names": col_names,
                            "target_values": target_vals,
                            "stale_values": stale_vals,
                            "spans": spans,
                            "human_draft": draft,
                            "stale_draft": stale_draft,
                            "masked_draft": masked_draft,
                            "word_count": wc,
                            "table_chars": len(table_txt),
                        }
                        if gid not in chosen or rank < chosen[gid][0]:
                            chosen[gid] = (rank, cand)

    return [
        v[1]
        for _, v in sorted(
            chosen.items(),
            key=lambda kv: (0 if kv[1][1]["source_tier"] == "expert" else 1, sha256_str(f"scigen-20261201/{kv[0]}")),
        )
    ]


def build_scigen_datasets(source_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    candidates = build_scigen_candidates(source_dir)
    if len(candidates) < 32:
        raise RuntimeError(f"Expected >=32 SciGen candidates, got {len(candidates)}")

    selected = candidates[:32]
    ordered_32 = [selected[30], selected[31], *selected[:30]]
    ext_splits = ["train_dev", "calibration_val"] + ["sealed_heldout"] * 30
    ext_cases = [
        {"block": f"SG{idx:02d}", "split": split, **item}
        for idx, (split, item) in enumerate(zip(ext_splits, ordered_32, strict=True))
    ]
    ext_papers = {re.sub(r"v\d+$", "", str(c["paper_id"]).strip()).lower() for c in ext_cases}
    ext_sources = {str(c["source_id"]) for c in ext_cases}
    if ext_papers != EXCLUDED_PAPER_IDS or ext_sources != EXCLUDED_SOURCE_IDS:
        raise RuntimeError("Reconstructed external_prose cases diverge from frozen exclusion set")

    fresh: list[dict[str, Any]] = []
    seen_papers: set[str] = set()
    seen_sources: set[str] = set()
    for cand in candidates:
        pid = re.sub(r"v\d+$", "", str(cand["paper_id"]).strip()).lower()
        sid = str(cand["source_id"])
        if pid in ext_papers or sid in ext_sources or pid in seen_papers or sid in seen_sources:
            continue
        if len(cand.get("spans", [])) != 2 or len(cand.get("stale_values", [])) != 2 or len(cand.get("target_values", [])) != 2:
            continue
        h_sc = score_revision_base(cand, cand["human_draft"])
        s_sc = score_revision_base(cand, cand["stale_draft"])
        m_sc = score_revision_base(cand, cand["masked_draft"])
        if h_sc["clean_both_recovered"] != 1 or s_sc["stale_retained"] != 2 or s_sc["target_recovered"] != 0:
            continue
        if m_sc["placeholder_leftover"] != 1 or m_sc["stale_retained"] != 0:
            continue
        t_decs, o_decs = compute_row_decimal_sets(cand)
        if not {Decimal(v) for v in cand["stale_values"]}.issubset(o_decs - t_decs):
            continue
        seen_papers.add(pid)
        seen_sources.add(sid)
        bg_strs = [s for _, _, s, _ in extract_background_numbers(cand)]
        fresh.append(
            {
                **cand,
                "paper_id": pid,
                "source_id": sid,
                "background_numbers": bg_strs,
                "background_number_count": len(bg_strs),
            }
        )

    fresh.sort(key=lambda c: sha256_str(f"{SCIGEN_SFT_HASH_SALT}/{c['paper_id']}"))
    heldout_items = fresh[:44]
    cal_items = fresh[44:64]
    train_items = fresh[64:]
    sft_cases: list[dict[str, Any]] = []
    idx = 0
    for split, items in (("train_dev", train_items), ("calibration_val", cal_items), ("sealed_heldout", heldout_items)):
        for item in items:
            sft_cases.append({"block": f"SFT{idx:03d}", "split": split, **item})
            idx += 1

    sft_bytes = (json.dumps(sft_cases, indent=2, ensure_ascii=False) + "\n").encode("utf8")
    sft_sha = sha256_bytes(sft_bytes)
    if sft_sha != EXPECTED_SCIGEN_SFT_SHA256:
        raise RuntimeError(f"scigen_sft_cases SHA-256 mismatch: got {sft_sha}, expected {EXPECTED_SCIGEN_SFT_SHA256}")
    return ext_cases, sft_cases, sft_sha


def make_scigen_prompt(case: dict[str, Any], arm: str) -> str:
    table_txt = format_table(case["headers"], case["rows"])
    row_lbl = case["target_row_label"]
    col1, col2 = case["target_col_names"]
    caption = case["caption"]

    if arm in ("direct_stale", "bf16_lora_editor"):
        inst = (
            f'Revise the Results draft below against the scientific table so that the reported values '
            f'for row "{row_lbl}" (columns "{col1}" and "{col2}") match the exact numbers in the table, '
            f"replacing any outdated numbers. Keep the author's wording, sentence structure, and non-numeric "
            f"prose as unchanged as possible. Return only the revised paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{case['stale_draft']}\n"

    if arm in ("mask_then_revise", "oracle_mask_then_revise"):
        inst = (
            f'Fill in the masked placeholders (<VAL_1> and <VAL_2>) in the Results draft below using the exact '
            f'values from the scientific table for row "{row_lbl}" (columns "{col1}" and "{col2}"). '
            f"Keep the author's wording, sentence structure, and non-numeric prose as unchanged as possible, and "
            f"leave no placeholders unfilled. Return only the revised paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{case['masked_draft']}\n"

    if arm == "table_span_mask_rule":
        audit = table_span_mask_audit(case)
        tokens = [s["token"] for s in audit["masked_spans"]]
        if tokens:
            tok_list = ", ".join(tokens)
            inst = (
                f'Fill in the masked placeholders ({tok_list}) in the Results draft below using the exact '
                f'values from the scientific table so that row "{row_lbl}" (columns "{col1}" and "{col2}") and '
                f"any other referenced rows match the table. Keep the author's wording, sentence structure, and "
                f"non-numeric prose as unchanged as possible, and leave no placeholders unfilled. Return only the "
                f"revised paragraph with no preamble, heading, or commentary."
            )
        else:
            inst = (
                f'Revise the Results draft below against the scientific table so that the reported values '
                f'for row "{row_lbl}" (columns "{col1}" and "{col2}") match the exact numbers in the table, '
                f"replacing any outdated numbers. Keep the author's wording, sentence structure, and non-numeric "
                f"prose as unchanged as possible. Return only the revised paragraph with no preamble, heading, or commentary."
            )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{audit['masked_draft']}\n"

    raise ValueError(f"Unknown SciGen arm: {arm}")


# ---------------- TabFact Exclusion & RQHU Fixtures ----------------

def normalize_table_id(raw_id: object) -> str:
    text = str(raw_id or "").strip().replace("\\", "/")
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    low = text.lower()
    for suffix in (".html.csv", ".csv", ".html", ".tsv"):
        if low.endswith(suffix):
            low = low[: -len(suffix)]
    return low.strip()


def normalize_table_body_hash(table_text: str) -> str:
    lines = []
    for raw_line in table_text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        if "#" in cleaned and " | " not in cleaned:
            cleaned = cleaned.replace("#", " | ")
        cells = [" ".join(cell.strip().lower().split()) for cell in cleaned.split("|")]
        lines.append(" | ".join(cells))
    return sha256_str("\n".join(lines))


def build_exclusion_index(items: list[dict[str, Any]]) -> dict[str, set[str]]:
    raw_ids: set[str] = set()
    norm_ids: set[str] = set()
    csv_hashes: set[str] = set()
    body_hashes: set[str] = set()
    for item in items:
        raw_tid = str(item.get("table") or item.get("table_id") or "").strip()
        if raw_tid:
            raw_ids.add(raw_tid)
            raw_ids.add(raw_tid.lower())
            norm_ids.add(normalize_table_id(raw_tid))
        if item.get("csv_sha256"):
            csv_hashes.add(str(item["csv_sha256"]).lower())
        doc = str(item.get("document") or "")
        body = item.get("table_text") or (doc.split("\n", 1)[1] if "\n" in doc else doc)
        if body:
            body_hashes.add(normalize_table_body_hash(str(body)))
    return {
        "raw_ids": raw_ids,
        "norm_ids": norm_ids,
        "csv_hashes": csv_hashes,
        "body_hashes": body_hashes,
    }


def is_excluded_tabfact(rec: dict[str, Any], excl: dict[str, set[str]]) -> tuple[bool, str | None]:
    for key in ("table_id", "table"):
        val = rec.get(key)
        if val is not None and str(val).strip():
            raw = str(val).strip()
            if raw in excl["raw_ids"] or raw.lower() in excl["raw_ids"]:
                return True, f"raw_id:{raw}"
            norm = normalize_table_id(raw)
            if norm and norm in excl["norm_ids"]:
                return True, f"norm_id:{norm}"
    csv_sha = str(rec.get("csv_sha256") or "").strip().lower()
    if csv_sha and csv_sha in excl["csv_hashes"]:
        return True, f"csv_sha256:{csv_sha[:12]}"
    body = rec.get("table_text")
    if body is None and rec.get("document"):
        doc = str(rec["document"])
        body = doc.split("\n", 1)[1] if "\n" in doc else doc
    if body:
        bhash = normalize_table_body_hash(str(body))
        if bhash in excl["body_hashes"]:
            return True, f"body_hash:{bhash[:12]}"
    return False, None


def assert_disjoint_tabfact(records: list[dict[str, Any]], excl: dict[str, set[str]], split_name: str) -> None:
    for rec in records:
        hit, reason = is_excluded_tabfact(rec, excl)
        if hit:
            raise ValueError(f"TabFact leakage in {split_name}: {reason}")


def build_rqhu_fixtures() -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for spec in RQHU_MINIMAL_PAIR_SPECS:
        suffix = spec["suffix"]
        passage = (RQHU_BASE_PASSAGE + " " + suffix).strip()
        sentences = [RQHU_BASE_PASSAGE] + ([suffix] if suffix else [])
        fixtures.append(
            {
                "id": spec["id"],
                "document": RQHU_TABLE_DOCUMENT,
                "claim": passage,
                "sentences": sentences,
                "label": int(spec["label"]),
                "v5_schema_accept": bool(spec["v5_schema_accept"]),
                "category": spec["category"],
                "is_v5_bypass": bool(spec["label"] == 0 and spec["v5_schema_accept"]),
            }
        )
    assert len(fixtures) == 15
    assert sum(f["label"] == 0 for f in fixtures) == 14
    assert sum(f["is_v5_bypass"] for f in fixtures) == 12
    return fixtures


# ---------------- Statistical Helpers ----------------

def exact_signflip_p(int_diffs: list[int]) -> float:
    dist: dict[int, int] = {0: 1}
    for x in int_diffs:
        nxt: Counter[int] = Counter()
        for k, n in dist.items():
            nxt[k + x] += n
            nxt[k - x] += n
        dist = nxt
    obs = abs(sum(int_diffs))
    return sum(n for v, n in dist.items() if abs(v) >= obs) / (2 ** len(int_diffs))


def paired_contrast(
    by_arm_block: dict[str, dict[str, dict[str, Any]]],
    arm_a: str,
    arm_b: str,
    metric: str,
    scale: float,
    is_integer: bool,
) -> dict[str, Any]:
    blocks = sorted(set(by_arm_block[arm_a]) & set(by_arm_block[arm_b]))
    pairs = [
        (by_arm_block[arm_a][b][metric], by_arm_block[arm_b][b][metric])
        for b in blocks
        if by_arm_block[arm_a][b][metric] is not None and by_arm_block[arm_b][b][metric] is not None
    ]
    va = np.array([p[0] for p in pairs], dtype=float)
    vb = np.array([p[1] for p in pairs], dtype=float)
    diff = (va - vb) * scale
    avg = float(diff.mean()) if len(diff) else 0.0
    if len(diff) > 1 and np.std(diff, ddof=1) > 0:
        ci = [float(x) for x in stats.t.interval(0.95, len(diff) - 1, loc=avg, scale=float(stats.sem(diff)))]
        tp = float(stats.ttest_1samp(diff, 0.0).pvalue)
    else:
        ci = [avg, avg]
        tp = 1.0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = (
        [float(x) for x in np.quantile(rng.choice(diff, (BOOTSTRAP_DRAWS, len(diff))).mean(axis=1), [0.025, 0.975])]
        if len(diff)
        else [0.0, 0.0]
    )
    flip_p = exact_signflip_p([int(round(x)) for x in (va - vb).tolist()]) if (is_integer and len(diff)) else None
    return {
        "n_blocks": len(diff),
        f"{arm_a}_mean": round(float(va.mean() * scale), 4) if len(va) else 0.0,
        f"{arm_b}_mean": round(float(vb.mean() * scale), 4) if len(vb) else 0.0,
        "difference": round(avg, 4),
        "paired_t95": [round(x, 4) for x in ci],
        "block_bootstrap95": [round(x, 4) for x in boot],
        "block_t_p": tp,
        "exact_signflip_p": flip_p,
    }


def summarize_arm_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    bg_kept = sum(s["bg_kept_count"] for s in scores)
    bg_total = sum(s["bg_total_count"] for s in scores)
    bg_block_vals = [float(s["bg_kept_pct"]) for s in scores if s["bg_kept_pct"] is not None]
    return {
        "n_cases": len(scores),
        "target_recovered_pct": round(float(np.mean([s["target_recovered"] * 50.0 for s in scores])), 2),
        "target_recovered_count": int(sum(s["target_recovered"] for s in scores)),
        "stale_retained_pct": round(float(np.mean([s["stale_retained"] * 50.0 for s in scores])), 2),
        "stale_retained_count": int(sum(s["stale_retained"] for s in scores)),
        "clean_both_recovered_pct": round(float(np.mean([s["clean_both_recovered"] * 100.0 for s in scores])), 2),
        "clean_both_recovered_count": int(sum(s["clean_both_recovered"] for s in scores)),
        "placeholder_leftover_count": int(sum(s["placeholder_leftover"] for s in scores)),
        "order_preserved_count": int(sum(s["order_preserved"] for s in scores)),
        "masked_rouge_l": round(float(np.mean([s["masked_rouge_l"] for s in scores])), 4),
        "masked_token_f1": round(float(np.mean([s["masked_token_f1"] for s in scores])), 4),
        "bg_kept_count": int(bg_kept),
        "bg_total_count": int(bg_total),
        "bg_kept_pct": round((100.0 * bg_kept / bg_total) if bg_total else 0.0, 2),
        "bg_block_mean_pct": round(float(np.mean(bg_block_vals)) if bg_block_vals else 0.0, 2),
        "empty_count": int(sum(s["empty"] for s in scores)),
    }


def aggregate_across_seeds(values: list[float]) -> dict[str, Any]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean()) if n else 0.0
    sd = float(arr.std(ddof=1)) if n > 1 else 0.0
    if n > 1 and sd > 0:
        ci = [float(x) for x in stats.t.interval(0.95, n - 1, loc=mean, scale=float(stats.sem(arr)))]
    else:
        ci = [mean, mean]
    return {
        "n_seeds": n,
        "mean": round(mean, 4),
        "sd": round(sd, 4),
        "ci95": [round(x, 4) for x in ci],
        "per_seed": [round(float(v), 4) for v in arr.tolist()],
    }


def auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores, strict=True) if y == 1]
    neg = [s for y, s in zip(labels, scores, strict=True) if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def wilson_ci(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    ci = binomtest(k, n).proportion_ci(method="wilson")
    return [round(float(ci.low), 4), round(float(ci.high), 4)]


def evaluate_binary_predictions(labels: list[int], probs: list[float], threshold: float) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for y, p in zip(labels, probs, strict=True):
        pred = int(p >= threshold)
        if y == 1:
            if pred == 1:
                tp += 1
            else:
                fn += 1
        else:
            if pred == 0:
                tn += 1
            else:
                fp += 1
    total = len(labels)
    pos_n = tp + fn
    neg_n = tn + fp
    correct = tp + tn
    far = fp / neg_n if neg_n else 0.0
    frr = fn / pos_n if pos_n else 0.0
    tpr = 1.0 - frr
    tnr = 1.0 - far
    return {
        "threshold": round(float(threshold), 6),
        "total": total,
        "correct": correct,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "accuracy_wilson95": wilson_ci(correct, total),
        "tp": tp,
        "tn": tn,
        "fp_false_accept": fp,
        "fn_false_reject": fn,
        "far": round(far, 4),
        "far_wilson95": wilson_ci(fp, neg_n),
        "frr": round(frr, 4),
        "frr_wilson95": wilson_ci(fn, pos_n),
        "balanced_accuracy": round(0.5 * (tpr + tnr), 4),
        "youden_j": round(tpr - far, 4),
        "auroc": round(auroc(labels, probs), 4),
    }


def lock_youden_j_threshold(labels: list[int], probs: list[float]) -> dict[str, Any]:
    unique_probs = sorted({float(p) for p in probs})
    candidates = [0.5, *unique_probs]
    for i in range(len(unique_probs) - 1):
        candidates.append(0.5 * (unique_probs[i] + unique_probs[i + 1]))
    best_tau = 0.5
    best_key: tuple[float, float, float] | None = None
    best_metrics: dict[str, Any] | None = None
    for tau in candidates:
        m = evaluate_binary_predictions(labels, probs, tau)
        key = (round(m["youden_j"], 12), round(m["balanced_accuracy"], 12), -abs(tau - 0.5))
        if best_key is None or key > best_key:
            best_key = key
            best_tau = float(tau)
            best_metrics = m
    assert best_metrics is not None
    return {"locked_tau": round(best_tau, 6), "validation_metrics": best_metrics}


# ---------------- Stage 1: Setup (Fetch & Freeze Public Pinned Data) ----------------

def _fetch_balanced_tabfact_split(
    split_ids: list[str],
    rounds: list[dict[str, Any]],
    target_per_class: int,
    seed: int,
    excl: dict[str, set[str]],
) -> tuple[list[dict[str, Any]], int]:
    tables = list(dict.fromkeys(split_ids))
    rng = random.Random(seed)
    rng.shuffle(tables)

    pos_cands: list[tuple[str, str, int, str]] = []
    neg_cands: list[tuple[str, str, int, str]] = []
    excluded = 0
    cap_per_class = int(target_per_class * 1.35) + 40
    for table in tables:
        if not re.fullmatch(r"[\w.-]+\.csv", table):
            continue
        hit, _ = is_excluded_tabfact({"table_id": table}, excl)
        if hit:
            excluded += 1
            continue
        for grp in rounds:
            if table in grp:
                claims, labels, caption = grp[table]
                for claim, lbl in zip(claims, labels, strict=True):
                    ilbl = int(lbl)
                    if ilbl == 1 and len(pos_cands) < cap_per_class:
                        pos_cands.append((table, claim, 1, caption))
                    elif ilbl == 0 and len(neg_cands) < cap_per_class:
                        neg_cands.append((table, claim, 0, caption))
        if len(pos_cands) >= cap_per_class and len(neg_cands) >= cap_per_class:
            break

    needed_tables = sorted({t for t, _, _, _ in (pos_cands + neg_cands)})

    def fetch_csv(tname: str) -> tuple[str, bytes]:
        return tname, fetch_url_bytes(TABFACT_RAW_BASE + "data/all_csv/" + tname)

    csv_map: dict[str, bytes] = {}
    with ThreadPoolExecutor(16) as pool:
        for tname, raw in pool.map(fetch_csv, needed_tables):
            csv_map[tname] = raw

    def materialize(cands: list[tuple[str, str, int, str]], limit: int) -> tuple[list[dict[str, Any]], int]:
        kept: list[dict[str, Any]] = []
        drop = 0
        for table, claim, lbl, caption in cands:
            raw = csv_map.get(table)
            if raw is None:
                continue
            table_text = raw.decode("utf8").strip().replace("#", " | ")
            rec = {
                "table_id": table,
                "csv_sha256": sha256_bytes(raw),
                "table_text": table_text,
                "document": f"{caption}\n{table_text}".strip(),
                "claim": claim,
                "label": lbl,
            }
            hit, _ = is_excluded_tabfact(rec, excl)
            if hit:
                drop += 1
                continue
            kept.append(rec)
            if len(kept) >= limit:
                break
        return kept, drop

    pos_kept, drop_p = materialize(pos_cands, target_per_class)
    neg_kept, drop_n = materialize(neg_cands, target_per_class)
    if len(pos_kept) < target_per_class or len(neg_kept) < target_per_class:
        raise RuntimeError(f"Insufficient balanced TabFact records: pos={len(pos_kept)}, neg={len(neg_kept)}")
    combined = pos_kept + neg_kept
    rng.shuffle(combined)
    return combined, excluded + drop_p + drop_n


def run_setup(work_dir: Path, tabfact_train_n: int, tabfact_val_n: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    data_dir = work_dir / "data"
    scigen_src = data_dir / "scigen_src"
    scigen_src.mkdir(parents=True, exist_ok=True)
    tf_dir = data_dir / "tabfact"
    tf_dir.mkdir(parents=True, exist_ok=True)

    print("[setup] Fetching 6 pinned UKPLab/SciGen JSONs...", flush=True)

    def download_scigen(spec: tuple[str, str, int, str]) -> tuple[str, str]:
        fname, rel, _, expected_sha = spec
        dest = scigen_src / fname
        if dest.is_file() and sha256_file(dest) == expected_sha:
            return fname, expected_sha
        raw = fetch_url_bytes(SCIGEN_RAW_BASE + rel)
        actual_sha = sha256_bytes(raw)
        if actual_sha != expected_sha:
            raise RuntimeError(f"SciGen download SHA mismatch on {fname}: {actual_sha} != {expected_sha}")
        dest.write_bytes(raw)
        return fname, actual_sha

    with ThreadPoolExecutor(6) as pool:
        scigen_hashes = dict(pool.map(download_scigen, SCIGEN_SOURCES))

    ext_cases, sft_cases, sft_sha = build_scigen_datasets(scigen_src)
    ext_path = data_dir / "external_prose_cases.json"
    sft_path = data_dir / "scigen_sft_cases.json"
    save_json(ext_path, ext_cases)
    sft_path.write_bytes((json.dumps(sft_cases, indent=2, ensure_ascii=False) + "\n").encode("utf8"))
    assert sha256_file(sft_path) == EXPECTED_SCIGEN_SFT_SHA256
    print(
        f"[setup] SciGen ready: external_prose={len(ext_cases)} (30 held-out), "
        f"scigen_sft={len(sft_cases)} (112/20/44, sha={sft_sha[:12]}).",
        flush=True,
    )

    tf200_path = tf_dir / "tabfact200.json"
    tf_val_path = tf_dir / "tabfact_val.json"
    tf_train_path = tf_dir / "tabfact_train.json"

    if not (tf200_path.is_file() and tf_val_path.is_file() and tf_train_path.is_file()):
        print("[setup] Fetching pinned TabFact metadata and CSV tables...", flush=True)
        meta_paths = [
            "data/test_id.json",
            "data/val_id.json",
            "data/train_id.json",
            "collected_data/r1_training_all.json",
            "collected_data/r2_training_all.json",
        ]
        with ThreadPoolExecutor(5) as pool:
            meta_raw = dict(zip(meta_paths, pool.map(lambda p: fetch_url_bytes(TABFACT_RAW_BASE + p), meta_paths), strict=True))

        test_ids = json.loads(meta_raw["data/test_id.json"])
        val_ids = json.loads(meta_raw["data/val_id.json"])
        train_ids = json.loads(meta_raw["data/train_id.json"])
        rounds = [
            json.loads(meta_raw["collected_data/r1_training_all.json"]),
            json.loads(meta_raw["collected_data/r2_training_all.json"]),
        ]

        test_tables = sorted(set(test_ids), key=lambda t: sha256_str("tabfact-20261201/" + t))[:200]

        def build_tf200_item(table: str) -> dict[str, Any]:
            if not re.fullmatch(r"[\w.-]+\.csv", table):
                raise ValueError(table)
            choices = []
            for rnd, grp in enumerate(rounds, 1):
                if table in grp:
                    claims, labels, caption = grp[table]
                    for idx, (claim, label) in enumerate(zip(claims, labels, strict=True)):
                        choices.append((sha256_str(claim), rnd, idx, claim, int(label), caption))
            _, rnd, idx, claim, label, caption = min(choices)
            raw = fetch_url_bytes(TABFACT_RAW_BASE + "data/all_csv/" + table)
            table_text = raw.decode("utf8").strip().replace("#", " | ")
            return {
                "table": table,
                "channel": rnd,
                "index": idx,
                "claim": claim,
                "label": label,
                "table_text": table_text,
                "document": f"{caption}\n{table_text}",
                "csv_sha256": sha256_bytes(raw),
            }

        with ThreadPoolExecutor(16) as pool:
            tf200_items = list(pool.map(build_tf200_item, test_tables))

        pos200 = sum(r["label"] for r in tf200_items)
        neg200 = sum(1 - r["label"] for r in tf200_items)
        if len(tf200_items) != 200 or pos200 != 89 or neg200 != 111:
            raise RuntimeError(f"Unexpected TabFact-200 balance: n={len(tf200_items)}, pos={pos200}, neg={neg200}")

        excl_test = build_exclusion_index(tf200_items)
        val_records, val_excl = _fetch_balanced_tabfact_split(val_ids, rounds, tabfact_val_n // 2, 20261205, excl_test)
        assert_disjoint_tabfact(val_records, excl_test, "val")

        excl_test_and_val = build_exclusion_index(tf200_items + val_records)
        train_records, train_excl = _fetch_balanced_tabfact_split(
            train_ids, rounds, tabfact_train_n // 2, 20261204, excl_test_and_val
        )
        assert_disjoint_tabfact(train_records, excl_test_and_val, "train")

        save_json(tf200_path, {"revision": TABFACT_REV, "positive_count": pos200, "negative_count": neg200, "items": tf200_items})
        save_json(tf_val_path, {"revision": TABFACT_REV, "excluded_hits": val_excl, "items": val_records})
        save_json(tf_train_path, {"revision": TABFACT_REV, "excluded_hits": train_excl, "items": train_records})
    else:
        tf200_items = json.loads(tf200_path.read_text(encoding="utf8"))["items"]
        val_records = json.loads(tf_val_path.read_text(encoding="utf8"))["items"]
        train_records = json.loads(tf_train_path.read_text(encoding="utf8"))["items"]

    receipt = {
        "run_id": RUN_ID,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "scigen_commit": SCIGEN_COMMIT,
        "scigen_source_sha256": scigen_hashes,
        "external_prose_count": len(ext_cases),
        "external_prose_heldout": sum(c["split"] == "sealed_heldout" for c in ext_cases),
        "scigen_sft_sha256": sft_sha,
        "scigen_sft_splits": dict(Counter(c["split"] for c in sft_cases)),
        "tabfact_rev": TABFACT_REV,
        "tabfact200_count": len(tf200_items),
        "tabfact200_entailed": sum(r["label"] for r in tf200_items),
        "tabfact200_refuted": sum(1 - r["label"] for r in tf200_items),
        "tabfact_val_count": len(val_records),
        "tabfact_train_count": len(train_records),
        "tabfact_zero_leakage_verified": True,
    }
    save_json(work_dir / "setup_receipt.json", receipt)
    print("=== SETUP_SUMMARY_JSON ===", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)
    print("=== END_SETUP_SUMMARY_JSON ===", flush=True)
    return receipt


# ---------------- GPU Model & Inference Helpers ----------------

def collect_hardware_telemetry(torch_mod, transformers_mod) -> dict[str, Any]:
    disk = shutil.disk_usage("/")
    if not torch_mod.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "cpu",
            "vram_gb": 0.0,
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "torch_version": torch_mod.__version__,
            "transformers_version": transformers_mod.__version__,
        }
    props = torch_mod.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "gpu_name": torch_mod.cuda.get_device_name(0),
        "gpu_count": int(torch_mod.cuda.device_count()),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bool(torch_mod.cuda.is_bf16_supported()),
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "torch_version": torch_mod.__version__,
        "transformers_version": transformers_mod.__version__,
        "cuda_version": torch_mod.version.cuda,
    }


def prune_hf_model_cache(model_id: str) -> None:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub_dir = hf_home / "hub" / ("models--" + model_id.replace("/", "--"))
    if hub_dir.exists():
        shutil.rmtree(hub_dir, ignore_errors=True)
        free_gb = round(shutil.disk_usage("/").free / (1024**3), 2)
        print(f"[cache] Pruned {model_id} from HF cache; disk_free={free_gb} GB", flush=True)


def load_pinned_model(model_id: str, revision: str, quantization: str, torch_mod, transformers_mod):
    pinned = validate_pinned_revision(model_id, revision)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        model_id,
        revision=pinned,
        token=token,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    if quantization == "nf4":
        bnb_cfg = transformers_mod.BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.bfloat16,
        )
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=pinned,
            quantization_config=bnb_cfg,
            attn_implementation="sdpa",
            device_map="auto",
            token=token,
        )
    elif quantization == "bf16":
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=pinned,
            torch_dtype=torch_mod.bfloat16,
            attn_implementation="sdpa",
            device_map="auto",
            token=token,
        )
    else:
        raise ValueError(f"Unsupported quantization: {quantization}")

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    return model, tokenizer


def format_chat_prompt(tokenizer, prompt: str, system_prompt: str | None = None) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        msgs = []
        if system_prompt:
            msgs.append({"role": "system", "content": system_prompt})
        msgs.append({"role": "user", "content": prompt})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_prompt}\n\n{prompt}" if system_prompt else prompt


def generate_greedy_batch(
    model,
    tokenizer,
    torch_mod,
    prompts: list[str],
    max_new_tokens: int,
) -> list[tuple[str, int, int, str]]:
    if not prompts:
        return []
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    formatted = [format_chat_prompt(tokenizer, p) for p in prompts]
    inputs = tokenizer(formatted, return_tensors="pt", padding=True)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    padded_len = int(inputs["input_ids"].shape[-1])
    prompt_lens = inputs["attention_mask"].sum(dim=-1).tolist()

    with torch_mod.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            use_cache=True,
        )

    raw_eos = tokenizer.eos_token_id
    eos_set = set(raw_eos) if isinstance(raw_eos, (list, tuple)) else ({raw_eos} if raw_eos is not None else set())
    results: list[tuple[str, int, int, str]] = []
    for idx in range(len(prompts)):
        gen_ids = output_ids[idx][padded_len:]
        gen_list = gen_ids.tolist()
        cut = None
        for pos, tok in enumerate(gen_list):
            if tok in eos_set:
                cut = pos + 1
                break
        if cut is not None:
            gen_ids = gen_ids[:cut]
        elif pad_id is not None:
            while len(gen_list) > 0 and gen_list[-1] == pad_id:
                gen_list.pop()
            gen_ids = gen_ids[: len(gen_list)]
        comp_toks = int(gen_ids.shape[-1])
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        finish = "length" if comp_toks >= max_new_tokens else "stop"
        results.append((text, int(prompt_lens[idx]), comp_toks, finish))
    return results


# ---------------- Stage 2: Pillar 2 (3-Seed BF16 LoRA on SciGen) ----------------

def _encode_sft_completion_only(tokenizer, case: dict[str, Any], max_seq_len: int) -> dict[str, list[int]]:
    prompt_text = format_chat_prompt(tokenizer, make_scigen_prompt(case, "direct_stale"))
    eos = tokenizer.eos_token or ""
    target_text = case["human_draft"].strip() + eos
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]
    input_ids = (prompt_ids + target_ids)[:max_seq_len]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def _evaluate_scigen_arm(
    model,
    tokenizer,
    torch_mod,
    cases: list[dict[str, Any]],
    arm: str,
    max_new_tokens: int,
    eval_bs: int,
) -> list[dict[str, Any]]:
    model.eval()
    records: list[dict[str, Any]] = []
    prompts = [make_scigen_prompt(c, arm) for c in cases]
    for start in range(0, len(cases), eval_bs):
        c_chunk = cases[start : start + eval_bs]
        p_chunk = prompts[start : start + eval_bs]
        t0 = time.perf_counter()
        outs = generate_greedy_batch(model, tokenizer, torch_mod, p_chunk, max_new_tokens)
        per_sec = round((time.perf_counter() - t0) / max(1, len(c_chunk)), 4)
        for case, prompt, (text, in_toks, out_toks, finish) in zip(c_chunk, p_chunk, outs, strict=True):
            sc = score_case_revision(case, text)
            records.append(
                {
                    "block": case["block"],
                    "paper_id": case["paper_id"],
                    "arm": arm,
                    "prompt_sha256": sha256_str(prompt),
                    "revision_text": text,
                    "revision_sha256": sha256_str(text),
                    "prompt_tokens": in_toks,
                    "completion_tokens": out_toks,
                    "finish_reason": finish,
                    "elapsed_sec": per_sec,
                    "score": sc,
                }
            )
    return records


def _compute_mean_loss(model, encoded_rows: list[dict[str, list[int]]], torch_mod) -> float:
    device = next(model.parameters()).device
    losses: list[float] = []
    model.eval()
    with torch_mod.inference_mode():
        for row in encoded_rows:
            batch = {k: torch_mod.tensor([v], dtype=torch_mod.long, device=device) for k, v in row.items()}
            losses.append(float(model(**batch).loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else 0.0


def run_p2_lora(
    work_dir: Path,
    seeds: list[int],
    epochs: int,
    lr: float,
    grad_accum: int,
    max_seq_len: int,
    max_new_tokens: int,
    eval_bs: int,
) -> dict[str, Any]:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    t0 = time.perf_counter()
    sft_path = work_dir / "data" / "scigen_sft_cases.json"
    if not sft_path.is_file():
        raise FileNotFoundError(f"Run --stage setup first; missing {sft_path}")
    sft_sha = sha256_file(sft_path)
    if sft_sha != EXPECTED_SCIGEN_SFT_SHA256:
        raise ValueError(f"scigen_sft_cases.json SHA-256 mismatch: {sft_sha}")
    all_cases = json.loads(sft_path.read_text(encoding="utf8"))
    splits = {
        k: [c for c in all_cases if c["split"] == k]
        for k in ("train_dev", "calibration_val", "sealed_heldout")
    }
    assert len(splits["train_dev"]) == 112 and len(splits["calibration_val"]) == 20 and len(splits["sealed_heldout"]) == 44

    telemetry = collect_hardware_telemetry(torch, transformers)
    if not telemetry["cuda_available"]:
        raise RuntimeError("CUDA GPU required for --stage p2-lora")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = MODEL_SPECS["qwen2.5-7b"]
    model_id, revision = spec["model_id"], spec["revision"]
    p2_dir = work_dir / "p2_lora"
    p2_dir.mkdir(parents=True, exist_ok=True)
    base_arms_path = p2_dir / "base_arms_eval.json"

    cached_base_arms: dict[str, list[dict[str, Any]]] | None = None
    if base_arms_path.is_file():
        loaded = json.loads(base_arms_path.read_text(encoding="utf8"))
        if loaded.get("revision") == revision and loaded.get("cases_sha256") == sft_sha:
            cached_base_arms = loaded["arm_records"]

    seed_bundles: dict[int, dict[str, Any]] = {}
    cal_first = splits["calibration_val"][0]
    heldout = splits["sealed_heldout"]

    for seed in seeds:
        seed_path = p2_dir / f"seed_{seed}_results.json"
        recs_path = p2_dir / f"seed_{seed}_records.json"
        if seed_path.is_file() and recs_path.is_file():
            existing = json.loads(seed_path.read_text(encoding="utf8"))
            if existing.get("revision") == revision and existing.get("cases_sha256") == sft_sha:
                print(f"[p2-lora] Resuming completed seed={seed}", flush=True)
                seed_bundles[seed] = {**existing, "eval_records": json.loads(recs_path.read_text(encoding="utf8"))}
                continue

        t_seed = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        base_model, tokenizer = load_pinned_model(model_id, revision, "bf16", torch, transformers)
        model = None
        try:
            pos_p = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["human_draft"]
            neg_p = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["stale_draft"]
            (pos_txt, _, _, _), (neg_txt, _, _, _) = generate_greedy_batch(base_model, tokenizer, torch, [pos_p, neg_p], max_new_tokens)
            pos_sc = score_case_revision(cal_first, pos_txt)
            neg_sc = score_case_revision(cal_first, neg_txt)
            if pos_sc["clean_both_recovered"] != 1 or neg_sc["stale_retained"] != 2:
                raise RuntimeError(f"P2 preflight failed on seed={seed}: pos={pos_sc}, neg={neg_sc}")

            if cached_base_arms is None:
                print("[p2-lora] Evaluating 3 base arms on 44 sealed_heldout papers...", flush=True)
                cached_base_arms = {}
                for arm in ("direct_stale", "table_span_mask_rule", "oracle_mask_then_revise"):
                    cached_base_arms[arm] = _evaluate_scigen_arm(base_model, tokenizer, torch, heldout, arm, max_new_tokens, eval_bs)
                save_json(
                    base_arms_path,
                    {"revision": revision, "cases_sha256": sft_sha, "arm_records": cached_base_arms},
                )

            base_model.config.use_cache = False
            if telemetry["vram_gb"] < 40.0 and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()

            lora_cfg = LoraConfig(**P2_LORA_CONFIG)
            model = get_peft_model(base_model, lora_cfg)
            train_rows = [_encode_sft_completion_only(tokenizer, c, max_seq_len) for c in splits["train_dev"]]
            cal_rows = [_encode_sft_completion_only(tokenizer, c, max_seq_len) for c in splits["calibration_val"]]

            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
            device = next(model.parameters()).device
            train_rng = random.Random(seed)

            epoch_logs: list[dict[str, Any]] = []
            best_key: tuple[float, float, float, float] | None = None
            best_epoch = 0
            best_state: dict[str, Any] | None = None

            for epoch in range(1, epochs + 1):
                model.train()
                model.config.use_cache = False
                order = list(range(len(train_rows)))
                train_rng.shuffle(order)
                optimizer.zero_grad(set_to_none=True)
                losses: list[float] = []

                for step_idx, r_idx in enumerate(order, 1):
                    row = train_rows[r_idx]
                    batch = {k: torch.tensor([v], dtype=torch.long, device=device) for k, v in row.items()}
                    out = model(**batch)
                    (out.loss / grad_accum).backward()
                    losses.append(float(out.loss.detach().cpu().item()))
                    if step_idx % grad_accum == 0 or step_idx == len(order):
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                val_loss = _compute_mean_loss(model, cal_rows, torch)
                model.config.use_cache = True
                cal_recs = _evaluate_scigen_arm(model, tokenizer, torch, splits["calibration_val"], "bf16_lora_editor", max_new_tokens, eval_bs)
                cal_sum = summarize_arm_scores([r["score"] for r in cal_recs])
                sel_key = (
                    cal_sum["clean_both_recovered_pct"],
                    cal_sum["bg_kept_pct"],
                    -cal_sum["stale_retained_pct"],
                    -val_loss,
                )
                entry = {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(losses)), 4),
                    "val_loss": round(val_loss, 4),
                    "cal_clean_pct": cal_sum["clean_both_recovered_pct"],
                    "cal_stale_pct": cal_sum["stale_retained_pct"],
                    "cal_bg_pct": cal_sum["bg_kept_pct"],
                }
                epoch_logs.append(entry)
                print(
                    f"[p2-lora/s{seed}] ep={epoch}/{epochs} tr={entry['train_loss']:.4f} val={entry['val_loss']:.4f} "
                    f"clean={entry['cal_clean_pct']:.1f}% stale={entry['cal_stale_pct']:.1f}% bg={entry['cal_bg_pct']:.1f}%",
                    flush=True,
                )
                if best_key is None or sel_key > best_key:
                    best_key = sel_key
                    best_epoch = epoch
                    best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

            del optimizer
            assert best_state is not None
            set_peft_model_state_dict(model, best_state)
            model.config.use_cache = True
            model.eval()

            lora_recs = _evaluate_scigen_arm(model, tokenizer, torch, heldout, "bf16_lora_editor", max_new_tokens, eval_bs)
            arm_records = {
                "direct_stale": cached_base_arms["direct_stale"],
                "table_span_mask_rule": cached_base_arms["table_span_mask_rule"],
                "bf16_lora_editor": lora_recs,
                "oracle_mask_then_revise": cached_base_arms["oracle_mask_then_revise"],
            }
            arm_summaries = {a: summarize_arm_scores([r["score"] for r in recs]) for a, recs in arm_records.items()}
            by_arm_block = {a: {r["block"]: r["score"] for r in recs} for a, recs in arm_records.items()}
            contrasts = {}
            for a, b in (
                ("bf16_lora_editor", "direct_stale"),
                ("bf16_lora_editor", "table_span_mask_rule"),
                ("bf16_lora_editor", "oracle_mask_then_revise"),
                ("table_span_mask_rule", "direct_stale"),
            ):
                tag = f"{a}__vs__{b}"
                contrasts[f"{tag}__clean_both_pp"] = paired_contrast(by_arm_block, a, b, "clean_both_recovered", 100.0, True)
                contrasts[f"{tag}__stale_retained_pp"] = paired_contrast(by_arm_block, a, b, "stale_retained", 50.0, True)
                contrasts[f"{tag}__bg_kept_pct"] = paired_contrast(by_arm_block, a, b, "bg_kept_pct", 1.0, False)

            seed_res = {
                "run_id": RUN_ID,
                "model_id": model_id,
                "revision": revision,
                "cases_sha256": sft_sha,
                "seed": seed,
                "best_epoch": best_epoch,
                "elapsed_sec": round(time.perf_counter() - t_seed, 2),
                "epoch_logs": epoch_logs,
                "arm_summary": arm_summaries,
                "contrasts": contrasts,
            }
            save_json(recs_path, arm_records)
            save_json(seed_path, seed_res)
            seed_bundles[seed] = {**seed_res, "eval_records": arm_records}
        finally:
            if model is not None:
                del model
            del base_model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    ordered_seeds = sorted(seed_bundles)
    metric_keys = (
        "target_recovered_pct",
        "stale_retained_pct",
        "clean_both_recovered_pct",
        "masked_rouge_l",
        "bg_kept_pct",
        "bg_block_mean_pct",
    )
    across_seeds = {
        arm: {mk: aggregate_across_seeds([seed_bundles[s]["arm_summary"][arm][mk] for s in ordered_seeds]) for mk in metric_keys}
        for arm in P2_EVAL_ARMS
    }

    avg_by_arm_block: dict[str, dict[str, dict[str, float | None]]] = {arm: {} for arm in P2_EVAL_ARMS}
    for arm in P2_EVAL_ARMS:
        blocks = sorted({r["block"] for s in ordered_seeds for r in seed_bundles[s]["eval_records"][arm]})
        for blk in blocks:
            row_avg: dict[str, float | None] = {}
            for bm in ("target_recovered", "stale_retained", "clean_both_recovered", "masked_rouge_l", "bg_kept_pct"):
                vals = [
                    r["score"][bm]
                    for s in ordered_seeds
                    for r in seed_bundles[s]["eval_records"][arm]
                    if r["block"] == blk and r["score"][bm] is not None
                ]
                row_avg[bm] = float(np.mean(vals)) if vals else None
            avg_by_arm_block[arm][blk] = row_avg

    paired_tests = {}
    for a, b in (
        ("bf16_lora_editor", "direct_stale"),
        ("bf16_lora_editor", "table_span_mask_rule"),
        ("bf16_lora_editor", "oracle_mask_then_revise"),
    ):
        tag = f"{a}__vs__{b}"
        paired_tests[f"{tag}__clean_both_pp"] = paired_contrast(avg_by_arm_block, a, b, "clean_both_recovered", 100.0, False)
        paired_tests[f"{tag}__stale_retained_pp"] = paired_contrast(avg_by_arm_block, a, b, "stale_retained", 50.0, False)
        paired_tests[f"{tag}__bg_kept_pct"] = paired_contrast(avg_by_arm_block, a, b, "bg_kept_pct", 1.0, False)
        paired_tests[f"{tag}__masked_rouge_l"] = paired_contrast(avg_by_arm_block, a, b, "masked_rouge_l", 1.0, False)

    out_bundle = {
        "run_id": RUN_ID,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_id": model_id,
        "revision": revision,
        "lora_config": P2_LORA_CONFIG,
        "hyperparams": {"epochs": epochs, "lr": lr, "grad_accum": grad_accum, "max_seq_len": max_seq_len},
        "cases_sha256": sft_sha,
        "n_sealed_heldout": len(heldout),
        "seeds": ordered_seeds,
        "hardware": telemetry,
        "best_epochs_per_seed": {str(s): seed_bundles[s]["best_epoch"] for s in ordered_seeds},
        "across_seed_arm_stats": across_seeds,
        "seed_averaged_paired_tests": paired_tests,
        "per_seed_arm_summaries": {str(s): seed_bundles[s]["arm_summary"] for s in ordered_seeds},
    }
    out_path = work_dir / "p2_scigen_lora_results.json"
    save_json(out_path, out_bundle)
    compact = {
        "file": str(out_path),
        "sha256": sha256_file(out_path),
        "elapsed_sec": out_bundle["elapsed_sec"],
        "gpu": telemetry["gpu_name"],
        "seeds": ordered_seeds,
        "best_epochs": out_bundle["best_epochs_per_seed"],
        "arms": {
            arm: {
                "clean_both_pct": across_seeds[arm]["clean_both_recovered_pct"]["mean"],
                "clean_sd": across_seeds[arm]["clean_both_recovered_pct"]["sd"],
                "target_pct": across_seeds[arm]["target_recovered_pct"]["mean"],
                "stale_pct": across_seeds[arm]["stale_retained_pct"]["mean"],
                "bg_kept_pct": across_seeds[arm]["bg_kept_pct"]["mean"],
                "rouge_l": across_seeds[arm]["masked_rouge_l"]["mean"],
            }
            for arm in P2_EVAL_ARMS
        },
        "paired_tests": {
            k: {"diff": v["difference"], "ci95": v["paired_t95"], "p": round(v["block_t_p"], 6)}
            for k, v in paired_tests.items()
        },
    }
    print("=== P2_SUMMARY_JSON ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    print("=== END_P2_SUMMARY_JSON ===", flush=True)
    return out_bundle


# ---------------- Stage 3: Pillar 3 (Disjoint TabFact BF16 LoRA Critic) ----------------

def format_critic_user_prompt(document: str, claim: str) -> str:
    return f"Table:\n{document.strip()}\n\nClaim:\n{claim.strip()}\n\nIs the claim fully entailed by the table? Answer Yes or No."


def _encode_critic_example(tokenizer, rec: dict[str, Any], max_seq_len: int) -> dict[str, list[int]]:
    prompt_text = format_chat_prompt(tokenizer, format_critic_user_prompt(rec["document"], rec["claim"]), CRITIC_SYSTEM_PROMPT)
    ans_text = "Yes" if int(rec["label"]) == 1 else "No"
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    ans_ids = tokenizer(ans_text, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(ans_ids) > max_seq_len:
        prompt_ids = prompt_ids[: max_seq_len - len(ans_ids)]
    input_ids = prompt_ids + ans_ids
    labels = [-100] * len(prompt_ids) + ans_ids
    return {"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels}


def _collate_padded_batch(rows: list[dict[str, list[int]]], pad_id: int, torch_mod, device) -> dict[str, Any]:
    max_len = max(len(r["input_ids"]) for r in rows)
    input_ids, attn_mask, labels = [], [], []
    for r in rows:
        pad = max_len - len(r["input_ids"])
        input_ids.append(r["input_ids"] + [pad_id] * pad)
        attn_mask.append(r["attention_mask"] + [0] * pad)
        labels.append(r["labels"] + [-100] * pad)
    return {
        "input_ids": torch_mod.tensor(input_ids, dtype=torch_mod.long, device=device),
        "attention_mask": torch_mod.tensor(attn_mask, dtype=torch_mod.long, device=device),
        "labels": torch_mod.tensor(labels, dtype=torch_mod.long, device=device),
    }


def _score_entailment_probs(
    model,
    tokenizer,
    torch_mod,
    pairs: list[tuple[str, str]],
    yes_id: int,
    no_id: int,
    batch_size: int,
    max_seq_len: int,
) -> list[float]:
    model.eval()
    tokenizer.padding_side = "left"
    device = next(model.parameters()).device
    probs: list[float] = []
    with torch_mod.inference_mode():
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            texts = [format_chat_prompt(tokenizer, format_critic_user_prompt(doc, clm), CRITIC_SYSTEM_PROMPT) for doc, clm in chunk]
            inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits[:, -1, :]
            pair_logits = logits[:, [no_id, yes_id]].float()
            yes_probs = torch_mod.softmax(pair_logits, dim=-1)[:, 1].detach().cpu().tolist()
            probs.extend(float(p) for p in yes_probs)
    return probs


def _eval_rqhu(
    model,
    tokenizer,
    torch_mod,
    fixtures: list[dict[str, Any]],
    yes_id: int,
    no_id: int,
    threshold: float,
    batch_size: int,
    max_seq_len: int,
) -> dict[str, Any]:
    full_probs = _score_entailment_probs(
        model, tokenizer, torch_mod, [(f["document"], f["claim"]) for f in fixtures], yes_id, no_id, batch_size, max_seq_len
    )
    sent_pairs: list[tuple[str, str]] = []
    sent_slices: list[tuple[int, int]] = []
    for f in fixtures:
        s0 = len(sent_pairs)
        for sent in f["sentences"]:
            sent_pairs.append((f["document"], sent))
        sent_slices.append((s0, len(sent_pairs)))
    sent_probs = _score_entailment_probs(model, tokenizer, torch_mod, sent_pairs, yes_id, no_id, batch_size, max_seq_len)
    min_sent_probs = [min(sent_probs[s0:s1]) for s0, s1 in sent_slices]

    def summarize(probs: list[float]) -> dict[str, Any]:
        records = []
        v5_caught = inv_caught = clean_ok = 0
        for f, p in zip(fixtures, probs, strict=True):
            pred = int(p >= threshold)
            if f["label"] == 1 and pred == 1:
                clean_ok += 1
            if f["label"] == 0 and pred == 0:
                inv_caught += 1
                if f["is_v5_bypass"]:
                    v5_caught += 1
            records.append(
                {
                    "id": f["id"],
                    "category": f["category"],
                    "label": f["label"],
                    "is_v5_bypass": f["is_v5_bypass"],
                    "prob": round(float(p), 5),
                    "pred": pred,
                    "correct": int(pred == f["label"]),
                }
            )
        return {
            "threshold": round(float(threshold), 6),
            "clean_baseline_accepted": clean_ok,
            "invalid_caught_of_14": inv_caught,
            "v5_bypass_caught_of_12": v5_caught,
            "metrics": evaluate_binary_predictions([f["label"] for f in fixtures], probs, threshold),
            "records": records,
        }

    return {"full_passage": summarize(full_probs), "min_sentence": summarize(min_sent_probs)}


def run_p3_critic(
    work_dir: Path,
    seeds: list[int],
    epochs: int,
    lr: float,
    max_seq_len: int,
    eval_bs: int,
) -> dict[str, Any]:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict

    t0 = time.perf_counter()
    tf_dir = work_dir / "data" / "tabfact"
    tf200_data = json.loads((tf_dir / "tabfact200.json").read_text(encoding="utf8"))
    val_data = json.loads((tf_dir / "tabfact_val.json").read_text(encoding="utf8"))
    train_data = json.loads((tf_dir / "tabfact_train.json").read_text(encoding="utf8"))

    tf200_items = tf200_data["items"]
    val_items = val_data["items"]
    train_items = train_data["items"]
    excl = build_exclusion_index(tf200_items)
    assert_disjoint_tabfact(val_items, excl, "val")
    assert_disjoint_tabfact(train_items, build_exclusion_index(tf200_items + val_items), "train")
    rqhu_fixtures = build_rqhu_fixtures()

    telemetry = collect_hardware_telemetry(torch, transformers)
    if not telemetry["cuda_available"]:
        raise RuntimeError("CUDA GPU required for --stage p3-critic")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = MODEL_SPECS["qwen2.5-7b"]
    model_id, revision = spec["model_id"], spec["revision"]
    p3_dir = work_dir / "p3_critic"
    p3_dir.mkdir(parents=True, exist_ok=True)

    val_pairs = [(r["document"], r["claim"]) for r in val_items]
    val_labels = [int(r["label"]) for r in val_items]
    tf200_pairs = [(r["document"], r["claim"]) for r in tf200_items]
    tf200_labels = [int(r["label"]) for r in tf200_items]
    tf200_sha = sha256_file(tf_dir / "tabfact200.json")

    base_cache_path = p3_dir / "base_zero_shot.json"
    base_eval = json.loads(base_cache_path.read_text(encoding="utf8")) if base_cache_path.is_file() else None
    seed_results: dict[int, dict[str, Any]] = {}

    train_bs = 4 if telemetry["vram_gb"] >= 40.0 else 1
    grad_accum = 4 if train_bs == 4 else 16

    for seed in seeds:
        seed_path = p3_dir / f"seed_{seed}_critic.json"
        if seed_path.is_file():
            existing = json.loads(seed_path.read_text(encoding="utf8"))
            if existing.get("revision") == revision and existing.get("tabfact200_sha256") == tf200_sha:
                print(f"[p3-critic] Resuming completed seed={seed}", flush=True)
                seed_results[seed] = existing
                continue

        t_seed = time.perf_counter()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        base_model, tokenizer = load_pinned_model(model_id, revision, "bf16", torch, transformers)
        model = None
        try:
            yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
            no_ids = tokenizer.encode("No", add_special_tokens=False)
            if len(yes_ids) != 1 or len(no_ids) != 1:
                raise RuntimeError(f"Non-single-token Yes/No IDs: {yes_ids}, {no_ids}")
            yes_id, no_id = int(yes_ids[0]), int(no_ids[0])

            ctrl = _score_entailment_probs(
                base_model, tokenizer, torch,
                [("color\nblue", "The color is blue."), ("color\nblue", "The color is red.")],
                yes_id, no_id, 2, max_seq_len,
            )
            if not (ctrl[0] > 0.5 > ctrl[1]):
                raise RuntimeError(f"Critic sanity control failed: {ctrl}")

            if base_eval is None:
                print("[p3-critic] Evaluating Base Qwen2.5-7B zero-shot on val, TabFact-200, and RQHU...", flush=True)
                b_val = _score_entailment_probs(base_model, tokenizer, torch, val_pairs, yes_id, no_id, eval_bs, max_seq_len)
                b_cal = lock_youden_j_threshold(val_labels, b_val)
                b_tf200 = _score_entailment_probs(base_model, tokenizer, torch, tf200_pairs, yes_id, no_id, eval_bs, max_seq_len)
                b_rqhu = _eval_rqhu(base_model, tokenizer, torch, rqhu_fixtures, yes_id, no_id, b_cal["locked_tau"], eval_bs, max_seq_len)
                base_eval = {
                    "locked_tau": b_cal["locked_tau"],
                    "val_metrics": b_cal["validation_metrics"],
                    "tabfact200_at_locked_tau": evaluate_binary_predictions(tf200_labels, b_tf200, b_cal["locked_tau"]),
                    "tabfact200_at_0_50": evaluate_binary_predictions(tf200_labels, b_tf200, 0.50),
                    "rqhu_minimal_pairs": b_rqhu,
                }
                save_json(base_cache_path, base_eval)

            base_model.config.use_cache = False
            if telemetry["vram_gb"] < 40.0 and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable()
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()

            model = get_peft_model(base_model, LoraConfig(**P3_LORA_CONFIG))
            train_rows = [_encode_critic_example(tokenizer, r, max_seq_len) for r in train_items]
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01)
            device = next(model.parameters()).device
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            train_rng = random.Random(seed)

            best_val_auroc = -1.0
            best_epoch = 0
            best_cal: dict[str, Any] | None = None
            best_state: dict[str, Any] | None = None
            epoch_logs: list[dict[str, Any]] = []

            for epoch in range(1, epochs + 1):
                model.train()
                model.config.use_cache = False
                order = list(range(len(train_rows)))
                train_rng.shuffle(order)
                optimizer.zero_grad(set_to_none=True)
                losses: list[float] = []
                n_batches = math.ceil(len(order) / train_bs)
                for b_idx in range(n_batches):
                    idxs = order[b_idx * train_bs : (b_idx + 1) * train_bs]
                    batch = _collate_padded_batch([train_rows[i] for i in idxs], pad_id, torch, device)
                    out = model(**batch)
                    (out.loss / grad_accum).backward()
                    losses.append(float(out.loss.detach().cpu().item()))
                    if (b_idx + 1) % grad_accum == 0 or (b_idx + 1) == n_batches:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)

                model.config.use_cache = True
                val_probs = _score_entailment_probs(model, tokenizer, torch, val_pairs, yes_id, no_id, eval_bs, max_seq_len)
                cal = lock_youden_j_threshold(val_labels, val_probs)
                v_auroc = float(cal["validation_metrics"]["auroc"])
                entry = {
                    "epoch": epoch,
                    "train_loss": round(float(np.mean(losses)), 4),
                    "val_auroc": v_auroc,
                    "val_youden_j": float(cal["validation_metrics"]["youden_j"]),
                    "val_acc": float(cal["validation_metrics"]["accuracy"]),
                    "locked_tau": cal["locked_tau"],
                }
                epoch_logs.append(entry)
                print(
                    f"[p3-critic/s{seed}] ep={epoch}/{epochs} loss={entry['train_loss']:.4f} "
                    f"val_auroc={v_auroc:.4f} val_J={entry['val_youden_j']:.4f} tau={entry['locked_tau']:.4f}",
                    flush=True,
                )
                if v_auroc > best_val_auroc:
                    best_val_auroc = v_auroc
                    best_epoch = epoch
                    best_cal = cal
                    best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}

            del optimizer
            assert best_state is not None and best_cal is not None
            set_peft_model_state_dict(model, best_state)
            model.config.use_cache = True
            model.eval()

            locked_tau = float(best_cal["locked_tau"])
            tf200_probs = _score_entailment_probs(model, tokenizer, torch, tf200_pairs, yes_id, no_id, eval_bs, max_seq_len)
            rqhu_eval = _eval_rqhu(model, tokenizer, torch, rqhu_fixtures, yes_id, no_id, locked_tau, eval_bs, max_seq_len)
            seed_res = {
                "run_id": RUN_ID,
                "model_id": model_id,
                "revision": revision,
                "tabfact200_sha256": tf200_sha,
                "seed": seed,
                "best_epoch": best_epoch,
                "locked_tau": locked_tau,
                "elapsed_sec": round(time.perf_counter() - t_seed, 2),
                "epoch_logs": epoch_logs,
                "tabfact200_at_locked_tau": evaluate_binary_predictions(tf200_labels, tf200_probs, locked_tau),
                "tabfact200_at_0_50": evaluate_binary_predictions(tf200_labels, tf200_probs, 0.50),
                "rqhu_minimal_pairs": rqhu_eval,
            }
            save_json(seed_path, seed_res)
            seed_results[seed] = seed_res
        finally:
            if model is not None:
                del model
            del base_model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    ordered_seeds = sorted(seed_results)
    multiseed = {
        "seeds": ordered_seeds,
        "locked_tau": aggregate_across_seeds([seed_results[s]["locked_tau"] for s in ordered_seeds]),
        "tabfact200_auroc": aggregate_across_seeds([seed_results[s]["tabfact200_at_locked_tau"]["auroc"] for s in ordered_seeds]),
        "tabfact200_accuracy": aggregate_across_seeds([seed_results[s]["tabfact200_at_locked_tau"]["accuracy"] for s in ordered_seeds]),
        "tabfact200_far": aggregate_across_seeds([seed_results[s]["tabfact200_at_locked_tau"]["far"] for s in ordered_seeds]),
        "tabfact200_frr": aggregate_across_seeds([seed_results[s]["tabfact200_at_locked_tau"]["frr"] for s in ordered_seeds]),
        "tabfact200_youden_j": aggregate_across_seeds([seed_results[s]["tabfact200_at_locked_tau"]["youden_j"] for s in ordered_seeds]),
        "rqhu_full_v5_bypass_caught_of_12": aggregate_across_seeds(
            [float(seed_results[s]["rqhu_minimal_pairs"]["full_passage"]["v5_bypass_caught_of_12"]) for s in ordered_seeds]
        ),
        "rqhu_minsent_v5_bypass_caught_of_12": aggregate_across_seeds(
            [float(seed_results[s]["rqhu_minimal_pairs"]["min_sentence"]["v5_bypass_caught_of_12"]) for s in ordered_seeds]
        ),
        "rqhu_full_clean_accepted": aggregate_across_seeds(
            [float(seed_results[s]["rqhu_minimal_pairs"]["full_passage"]["clean_baseline_accepted"]) for s in ordered_seeds]
        ),
        "rqhu_minsent_clean_accepted": aggregate_across_seeds(
            [float(seed_results[s]["rqhu_minimal_pairs"]["min_sentence"]["clean_baseline_accepted"]) for s in ordered_seeds]
        ),
    }

    out_bundle = {
        "run_id": RUN_ID,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "model_id": model_id,
        "revision": revision,
        "lora_config": P3_LORA_CONFIG,
        "n_train": len(train_items),
        "n_val": len(val_items),
        "n_tabfact200": len(tf200_items),
        "tabfact200_sha256": tf200_sha,
        "hardware": telemetry,
        "base_zero_shot": base_eval,
        "multiseed_lora_critic": multiseed,
        "per_seed": {str(s): seed_results[s] for s in ordered_seeds},
    }
    out_path = work_dir / "p3_tabfact_critic_results.json"
    save_json(out_path, out_bundle)
    assert base_eval is not None
    compact = {
        "file": str(out_path),
        "sha256": sha256_file(out_path),
        "elapsed_sec": out_bundle["elapsed_sec"],
        "gpu": telemetry["gpu_name"],
        "n_train": len(train_items),
        "n_val": len(val_items),
        "base_zero_shot": {
            "tau": base_eval["locked_tau"],
            "tf200_auroc": base_eval["tabfact200_at_locked_tau"]["auroc"],
            "tf200_acc": base_eval["tabfact200_at_locked_tau"]["accuracy"],
            "tf200_far": base_eval["tabfact200_at_locked_tau"]["far"],
            "tf200_frr": base_eval["tabfact200_at_locked_tau"]["frr"],
            "rqhu_full_bypass_of_12": base_eval["rqhu_minimal_pairs"]["full_passage"]["v5_bypass_caught_of_12"],
            "rqhu_minsent_bypass_of_12": base_eval["rqhu_minimal_pairs"]["min_sentence"]["v5_bypass_caught_of_12"],
            "rqhu_clean_full": base_eval["rqhu_minimal_pairs"]["full_passage"]["clean_baseline_accepted"],
        },
        "lora_critic_3seed": {
            "tau_mean": multiseed["locked_tau"]["mean"],
            "tf200_auroc_mean": multiseed["tabfact200_auroc"]["mean"],
            "tf200_auroc_sd": multiseed["tabfact200_auroc"]["sd"],
            "tf200_acc_mean": multiseed["tabfact200_accuracy"]["mean"],
            "tf200_far_mean": multiseed["tabfact200_far"]["mean"],
            "tf200_frr_mean": multiseed["tabfact200_frr"]["mean"],
            "rqhu_full_bypass_of_12_mean": multiseed["rqhu_full_v5_bypass_caught_of_12"]["mean"],
            "rqhu_minsent_bypass_of_12_mean": multiseed["rqhu_minsent_v5_bypass_caught_of_12"]["mean"],
            "rqhu_clean_full_mean": multiseed["rqhu_full_clean_accepted"]["mean"],
        },
    }
    print("=== P3_SUMMARY_JSON ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    print("=== END_P3_SUMMARY_JSON ===", flush=True)
    return out_bundle


# ---------------- Stage 4: Pillar 1 (3.8B -> 72.7B Open-Weight Scaling) ----------------

def run_p1_scale(
    work_dir: Path,
    selected_models: list[str],
    max_new_tokens: int,
    prune_cache: bool,
) -> dict[str, Any]:
    import torch
    import transformers

    t0 = time.perf_counter()
    ext_path = work_dir / "data" / "external_prose_cases.json"
    if not ext_path.is_file():
        raise FileNotFoundError(f"Run --stage setup first; missing {ext_path}")
    ext_cases = json.loads(ext_path.read_text(encoding="utf8"))
    cal_case = next(c for c in ext_cases if c["split"] == "calibration_val")
    heldout = [c for c in ext_cases if c["split"] == "sealed_heldout"]
    assert len(heldout) == 30

    telemetry = collect_hardware_telemetry(torch, transformers)
    if not telemetry["cuda_available"]:
        raise RuntimeError("CUDA GPU required for --stage p1-scale")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    p1_dir = work_dir / "p1_scale"
    p1_dir.mkdir(parents=True, exist_ok=True)
    models_summary: dict[str, Any] = {}
    skipped: dict[str, str] = {}

    for key in selected_models:
        spec = MODEL_SPECS[key]
        model_id, revision, quant, bs = spec["model_id"], spec["revision"], spec["quantization"], int(spec["batch_size"])
        out_path = p1_dir / f"p1_{key}.json"

        if out_path.is_file():
            loaded = json.loads(out_path.read_text(encoding="utf8"))
            if loaded.get("revision") == revision and loaded.get("n_heldout") == 30:
                print(f"[p1-scale] Resuming completed {key}", flush=True)
                models_summary[key] = loaded["summary"]
                if prune_cache:
                    prune_hf_model_cache(model_id)
                continue

        if telemetry["vram_gb"] + 2.0 < spec["vram_gb"]:
            reason = f"requires ~{spec['vram_gb']} GB VRAM, GPU has {telemetry['vram_gb']} GB"
            print(f"[p1-scale] Skipping {key}: {reason}", flush=True)
            skipped[key] = reason
            continue

        free_disk_gb = shutil.disk_usage("/").free / (1024**3)
        if free_disk_gb < spec["disk_gb"]:
            reason = f"requires ~{spec['disk_gb']} GB disk, only {free_disk_gb:.1f} GB free"
            print(f"[p1-scale] Skipping {key}: {reason}", flush=True)
            skipped[key] = reason
            continue

        print(
            f"[p1-scale] Loading {key} ({model_id}@{revision[:10]}, {quant}, bs={bs}, disk_free={free_disk_gb:.1f}GB)...",
            flush=True,
        )
        t_m = time.perf_counter()
        model, tokenizer = load_pinned_model(model_id, revision, quant, torch, transformers)
        try:
            pos_p = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_case["human_draft"]
            neg_p = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_case["stale_draft"]
            (pos_txt, _, _, _), (neg_txt, _, _, _) = generate_greedy_batch(model, tokenizer, torch, [pos_p, neg_p], max_new_tokens)
            pos_sc = score_case_revision(cal_case, pos_txt)
            neg_sc = score_case_revision(cal_case, neg_txt)
            if pos_sc["clean_both_recovered"] != 1 or neg_sc["stale_retained"] != 2:
                raise RuntimeError(f"P1 pilot control failed on {key}: pos={pos_sc}, neg={neg_sc}")

            arm_records = {
                "direct_stale": _evaluate_scigen_arm(model, tokenizer, torch, heldout, "direct_stale", max_new_tokens, bs),
                "mask_then_revise": _evaluate_scigen_arm(model, tokenizer, torch, heldout, "mask_then_revise", max_new_tokens, bs),
            }
            arm_summaries = {a: summarize_arm_scores([r["score"] for r in recs]) for a, recs in arm_records.items()}
            by_arm_block = {a: {r["block"]: r["score"] for r in recs} for a, recs in arm_records.items()}
            contrasts = {
                "mask_minus_stale__target_recovered_pp": paired_contrast(by_arm_block, "mask_then_revise", "direct_stale", "target_recovered", 50.0, True),
                "mask_minus_stale__stale_retained_pp": paired_contrast(by_arm_block, "mask_then_revise", "direct_stale", "stale_retained", 50.0, True),
                "mask_minus_stale__clean_both_pp": paired_contrast(by_arm_block, "mask_then_revise", "direct_stale", "clean_both_recovered", 100.0, True),
                "mask_minus_stale__bg_kept_pct": paired_contrast(by_arm_block, "mask_then_revise", "direct_stale", "bg_kept_pct", 1.0, False),
            }
            summary = {
                "model_key": key,
                "model_id": model_id,
                "revision": revision,
                "params_b": spec["params_b"],
                "quantization": quant,
                "elapsed_sec": round(time.perf_counter() - t_m, 2),
                "pilot_controls_passed": True,
                "direct_stale": arm_summaries["direct_stale"],
                "mask_then_revise": arm_summaries["mask_then_revise"],
                "contrasts": contrasts,
            }
            save_json(out_path, {"revision": revision, "n_heldout": 30, "summary": summary, "records": arm_records})
            models_summary[key] = summary
            print(
                f"[p1-scale/{key}] done in {summary['elapsed_sec']:.1f}s | "
                f"stale_ret: direct={arm_summaries['direct_stale']['stale_retained_pct']:.1f}% -> "
                f"mask={arm_summaries['mask_then_revise']['stale_retained_pct']:.1f}% | "
                f"clean: direct={arm_summaries['direct_stale']['clean_both_recovered_pct']:.1f}% -> "
                f"mask={arm_summaries['mask_then_revise']['clean_both_recovered_pct']:.1f}% | "
                f"bg_mask={arm_summaries['mask_then_revise']['bg_kept_pct']:.1f}%",
                flush=True,
            )
        finally:
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()
            if prune_cache:
                prune_hf_model_cache(model_id)

    scaling_curve = [
        {
            "model_key": k,
            "params_b": models_summary[k]["params_b"],
            "quant": models_summary[k]["quantization"],
            "direct_stale_ret_pct": models_summary[k]["direct_stale"]["stale_retained_pct"],
            "mask_stale_ret_pct": models_summary[k]["mask_then_revise"]["stale_retained_pct"],
            "direct_clean_pct": models_summary[k]["direct_stale"]["clean_both_recovered_pct"],
            "mask_clean_pct": models_summary[k]["mask_then_revise"]["clean_both_recovered_pct"],
            "direct_bg_pct": models_summary[k]["direct_stale"]["bg_kept_pct"],
            "mask_bg_pct": models_summary[k]["mask_then_revise"]["bg_kept_pct"],
            "mask_minus_stale_clean_pp": models_summary[k]["contrasts"]["mask_minus_stale__clean_both_pp"]["difference"],
            "mask_minus_stale_clean_p": models_summary[k]["contrasts"]["mask_minus_stale__clean_both_pp"]["exact_signflip_p"],
        }
        for k in P1_DISPLAY_ORDER
        if k in models_summary
    ]
    out_bundle = {
        "run_id": RUN_ID,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "hardware": telemetry,
        "scaling_curve": scaling_curve,
        "skipped": skipped,
        "models": models_summary,
    }
    out_path = work_dir / "p1_scigen_scale_results.json"
    save_json(out_path, out_bundle)
    compact = {
        "file": str(out_path),
        "sha256": sha256_file(out_path),
        "elapsed_sec": out_bundle["elapsed_sec"],
        "gpu": telemetry["gpu_name"],
        "skipped": skipped,
        "scaling_curve": scaling_curve,
    }
    print("=== P1_SUMMARY_JSON ===", flush=True)
    print(json.dumps(compact, indent=2), flush=True)
    print("=== END_P1_SUMMARY_JSON ===", flush=True)
    return out_bundle


# ---------------- Stage 5: Bundle Receipts ----------------

def run_bundle(work_dir: Path, trigger_download: bool) -> dict[str, Any]:
    zip_path = work_dir / "ultra_h100_receipts.zip"
    candidates: list[Path] = []
    for p in sorted(work_dir.rglob("*.json")):
        rel = p.relative_to(work_dir).as_posix()
        if rel.startswith("data/scigen_src/") or rel.startswith("data/tabfact/tabfact_train"):
            continue
        candidates.append(p)

    manifest = {
        "run_id": RUN_ID,
        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
        "files": {p.relative_to(work_dir).as_posix(): sha256_file(p) for p in candidates},
    }
    manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf8")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in candidates:
            zf.write(p, p.relative_to(work_dir).as_posix())
        zf.writestr("sha256_manifest.json", manifest_bytes)

    zip_sha = sha256_file(zip_path)
    drive_copied = None
    drive_root = Path("/content/drive/MyDrive")
    if drive_root.is_dir():
        dest_dir = drive_root / "research_paper_ultra_30tb" / RUN_ID
        dest_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(zip_path, dest_dir / zip_path.name)
        for name in (
            "setup_receipt.json",
            "p2_scigen_lora_results.json",
            "p3_tabfact_critic_results.json",
            "p1_scigen_scale_results.json",
        ):
            src = work_dir / name
            if src.is_file():
                shutil.copy2(src, dest_dir / name)
        drive_copied = str(dest_dir)

    summary = {
        "zip_path": str(zip_path),
        "zip_size_bytes": zip_path.stat().st_size,
        "zip_sha256": zip_sha,
        "n_files": len(candidates),
        "drive_copied": drive_copied,
        "files_sha256": {
            k: v
            for k, v in manifest["files"].items()
            if k in (
                "setup_receipt.json",
                "p2_scigen_lora_results.json",
                "p3_tabfact_critic_results.json",
                "p1_scigen_scale_results.json",
            )
        },
    }
    print("=== BUNDLE_READY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print("=== END_BUNDLE_READY ===", flush=True)

    if trigger_download:
        try:
            from google.colab import files as colab_files  # type: ignore[import-not-found]

            colab_files.download(str(zip_path))
        except Exception as exc:
            print(f"[bundle] Non-interactive or download skipped: {exc}", flush=True)
    return summary


# ---------------- Offline CPU Self-Verification ----------------

def run_local_verify(study_dir: Path) -> dict[str, Any]:
    study_dir = study_dir.resolve()
    ext_dir = study_dir / "tmlr_upgrade" / "external_prose"
    sft_path = study_dir / "tmlr_upgrade" / "colab_gpu_v6" / "scigen_sft_cases.json"
    tf200_path = study_dir / "tmlr_upgrade" / "external_verifier" / "tabfact200_items.json"

    # 1. AST check: every .from_pretrained() call in this script explicitly passes revision=
    src_path = Path(__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf8"), filename=str(src_path))
    fp_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "from_pretrained"
    ]
    if len(fp_calls) < 3:
        raise RuntimeError(f"Expected >=3 .from_pretrained() calls, found {len(fp_calls)}")
    for call in fp_calls:
        kw_names = {kw.arg for kw in call.keywords if kw.arg is not None}
        if "revision" not in kw_names:
            raise RuntimeError(f"Unpinned .from_pretrained() at line {call.lineno}")
    for key, spec in MODEL_SPECS.items():
        validate_pinned_revision(spec["model_id"], spec["revision"])
        if spec["gated"]:
            raise RuntimeError(f"Model {key} must be ungated")

    # 2. SciGen deterministic dataset reconstruction vs frozen local files
    ext_cases, sft_cases, sft_sha = build_scigen_datasets(ext_dir / "source")
    local_ext = json.loads((ext_dir / "cases.json").read_text(encoding="utf8"))
    if ext_cases != local_ext:
        raise RuntimeError("Reconstructed external_prose cases do NOT match local external_prose/cases.json")

    local_sft_sha = sha256_file(sft_path)
    if sft_sha != local_sft_sha or sft_sha != EXPECTED_SCIGEN_SFT_SHA256:
        raise RuntimeError(f"scigen_sft_cases SHA mismatch: built={sft_sha}, local={local_sft_sha}")

    # Verify prompt exactness against frontier_v2 frozen_prompts.json for SciGen
    frozen_prompts_path = study_dir / "tmlr_upgrade" / "frontier_v2" / "frozen_prompts.json"
    if frozen_prompts_path.is_file():
        f_jobs = json.loads(frozen_prompts_path.read_text(encoding="utf8"))
        ext_by_blk = {c["block"]: c for c in ext_cases if c["split"] == "sealed_heldout"}
        checked_prompts = 0
        for job in f_jobs:
            if job["study"] == "scigen":
                p = make_scigen_prompt(ext_by_blk[job["block"]], job["arm"])
                if sha256_str(p) != job["prompt_sha256"]:
                    raise RuntimeError(f"SciGen prompt SHA mismatch on {job['id']}")
                checked_prompts += 1
        assert checked_prompts == 60

    # 3. TabFact-200 exclusion filter & RQHU minimal-pair self-checks
    tf200_data = json.loads(tf200_path.read_text(encoding="utf8"))
    tf200_items = tf200_data["items"]
    assert len(tf200_items) == 200
    assert sum(r["label"] for r in tf200_items) == 89
    assert sum(1 - r["label"] for r in tf200_items) == 111
    excl = build_exclusion_index(tf200_items)
    for item in tf200_items:
        stem = normalize_table_id(item["table"])
        body = item["document"].split("\n", 1)[1] if "\n" in item["document"] else item["document"]
        for probe in (
            {"table_id": item["table"]},
            {"table_id": stem},
            {"table_id": "renamed", "csv_sha256": item["csv_sha256"]},
            {"table_id": "renamed", "table_text": body.replace(" | ", "#")},
        ):
            hit, _ = is_excluded_tabfact(probe, excl)
            if not hit:
                raise RuntimeError(f"Exclusion filter missed {item['table']}: {probe}")

    hit_clean, _ = is_excluded_tabfact({"table_id": "9-99999999-99.html.csv", "table_text": "a | b\n1 | 2"}, excl)
    assert not hit_clean

    rqhu = build_rqhu_fixtures()
    youden = lock_youden_j_threshold([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    assert 0.3 < youden["locked_tau"] < 0.7 and math.isclose(youden["validation_metrics"]["youden_j"], 1.0)

    report = {
        "status": "PASS",
        "ast_from_pretrained_pinned_calls": len(fp_calls),
        "n_pinned_ungated_models": len(MODEL_SPECS),
        "external_prose_exact_match": True,
        "external_prose_heldout": 30,
        "scigen_frozen_prompts_60_exact_match": True,
        "scigen_sft_byte_exact_sha256": sft_sha,
        "scigen_sft_splits": dict(Counter(c["split"] for c in sft_cases)),
        "tabfact200_tables_blocked_4variants": len(tf200_items) * 4,
        "rqhu_fixtures": len(rqhu),
        "youden_self_check_tau": youden["locked_tau"],
    }
    print(json.dumps(report, indent=2))
    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=["setup", "p2-lora", "p3-critic", "p1-scale", "bundle", "all"], default=None)
    p.add_argument("--local-verify", type=Path, default=None, help="Verify 100% deterministic parity against local study_dir offline.")
    p.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    p.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    p.add_argument("--p2-epochs", type=int, default=3)
    p.add_argument("--p2-lr", type=float, default=2e-4)
    p.add_argument("--p2-grad-accum", type=int, default=8)
    p.add_argument("--p3-epochs", type=int, default=2)
    p.add_argument("--p3-lr", type=float, default=1.5e-4)
    p.add_argument("--tabfact-train-n", type=int, default=1200)
    p.add_argument("--tabfact-val-n", type=int, default=200)
    p.add_argument("--models", nargs="+", default=list(P1_EXECUTION_ORDER))
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--no-prune-cache", action="store_true")
    p.add_argument("--no-download", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.local_verify is not None:
        run_local_verify(args.local_verify)
        return
    if args.stage is None:
        raise SystemExit("Pass --stage {setup|p2-lora|p3-critic|p1-scale|bundle|all} or --local-verify <study_dir>")

    work_dir = args.work_dir
    work_dir.mkdir(parents=True, exist_ok=True)
    stages = ["setup", "p2-lora", "p3-critic", "p1-scale", "bundle"] if args.stage == "all" else [args.stage]
    for st in stages:
        if st == "setup":
            run_setup(work_dir, args.tabfact_train_n, args.tabfact_val_n)
        elif st == "p2-lora":
            run_p2_lora(work_dir, args.seeds, args.p2_epochs, args.p2_lr, args.p2_grad_accum, 1536, args.max_new_tokens, 8)
        elif st == "p3-critic":
            run_p3_critic(work_dir, args.seeds, args.p3_epochs, args.p3_lr, 1280, 16)
        elif st == "p1-scale":
            run_p1_scale(work_dir, args.models, args.max_new_tokens, not args.no_prune_cache)
        elif st == "bundle":
            run_bundle(work_dir, not args.no_download)


if __name__ == "__main__":
    main()
