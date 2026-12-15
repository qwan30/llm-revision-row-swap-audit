"""Google AI Ultra H100 Pillar 3: Disjoint TabFact BF16 LoRA tabular entailment & comparative critic."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import numpy as np
from scipy import stats
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ultra_drive_vault  # noqa: E402

RUN_ID = "ultra-h100-p3-tabfact-critic-20261204"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
DEFAULT_SEEDS = (101, 202, 303)
H100_80GB_CU_PER_HR = 14.5

TABFACT_GITHUB_REV = "2ab782ba42b5808076ac91fec846473aa5315a79"
TABFACT_GITHUB_BASE = "https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/" + TABFACT_GITHUB_REV + "/"
HF_TABFACT_CANDIDATES: tuple[tuple[str, str | None], ...] = (
    ("ibm-research/tabfact", None),
    ("ibm-research/tab_fact", None),
    ("tab_fact", "tab_fact"),
    ("wenhu/tab_fact", None),
)

LORA_CONFIG: dict[str, Any] = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
}

DEFAULT_MAX_TRAIN_SAMPLES = 12000
DEFAULT_MAX_VAL_SAMPLES = 2000
DEFAULT_EPOCHS = 2
DEFAULT_LR = 1.5e-4
DEFAULT_GRAD_ACCUM = 16
DEFAULT_MAX_SEQ_LEN = 1280
DEFAULT_EVAL_BATCH_SIZE = 16
DEFAULT_ATTN_IMPL = "sdpa"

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

# 1 clean valid baseline + 14 minimal-pair adversarial mutations (12 V5_schema bypasses + 2 controls)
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


def normalize_table_id(raw_id: object) -> str:
    """Canonicalize TabFact table identifiers across .html.csv, .csv, .html, and path variants."""
    text = str(raw_id or "").strip().replace("\\", "/")
    if "/" in text:
        text = text.rsplit("/", 1)[-1]
    low = text.lower()
    for suffix in (".html.csv", ".csv", ".html", ".tsv"):
        if low.endswith(suffix):
            low = low[: -len(suffix)]
    return low.strip()


def normalize_table_body_hash(table_text: str) -> str:
    """Hash table rows after canonicalizing delimiters (# vs |) and whitespace."""
    lines = []
    for raw_line in table_text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        if "#" in cleaned and " | " not in cleaned:
            cleaned = cleaned.replace("#", " | ")
        cells = [" ".join(cell.strip().lower().split()) for cell in cleaned.split("|")]
        lines.append(" | ".join(cells))
    return sha256_bytes("\n".join(lines).encode("utf8"))


def build_tabfact200_exclusion_index(tabfact200_path: Path) -> dict[str, Any]:
    """Load TabFact-200 and build exact ID, normalized stem, CSV SHA-256, and body-hash exclusion sets."""
    data = json.loads(tabfact200_path.read_text(encoding="utf8"))
    items = data["items"]
    if len(items) != 200 or len({r["table"] for r in items}) != 200:
        raise ValueError(f"Expected 200 distinct TabFact-200 tables, got {len(items)}")
    pos = sum(int(r["label"]) for r in items)
    neg = sum(1 - int(r["label"]) for r in items)
    if pos != 89 or neg != 111:
        raise ValueError(f"Expected TabFact-200 balance 89 entailed / 111 refuted, got {pos}/{neg}")

    raw_ids: set[str] = set()
    norm_ids: set[str] = set()
    csv_hashes: set[str] = set()
    body_hashes: set[str] = set()
    for item in items:
        raw_tid = str(item["table"]).strip()
        raw_ids.add(raw_tid)
        raw_ids.add(raw_tid.lower())
        norm_ids.add(normalize_table_id(raw_tid))
        if item.get("csv_sha256"):
            csv_hashes.add(str(item["csv_sha256"]).lower())
        doc = str(item["document"])
        table_only = doc.split("\n", 1)[1] if "\n" in doc else doc
        body_hashes.add(normalize_table_body_hash(table_only))

    return {
        "items_path": str(tabfact200_path),
        "items_sha256": sha256_file(tabfact200_path),
        "n_tables": len(items),
        "positive_count": pos,
        "negative_count": neg,
        "raw_table_ids": raw_ids,
        "normalized_table_ids": norm_ids,
        "csv_sha256s": csv_hashes,
        "body_hashes": body_hashes,
        "items": items,
    }


def is_excluded_tabfact_record(record: dict[str, Any], exclusion_index: dict[str, Any]) -> tuple[bool, str | None]:
    """Return (True, reason) if a candidate TabFact record collides with any of the 200 test tables."""
    for key in ("table_id", "table", "table_name"):
        val = record.get(key)
        if val is not None and str(val).strip():
            raw = str(val).strip()
            if raw in exclusion_index["raw_table_ids"] or raw.lower() in exclusion_index["raw_table_ids"]:
                return True, f"raw_table_id:{raw}"
            norm = normalize_table_id(raw)
            if norm and norm in exclusion_index["normalized_table_ids"]:
                return True, f"normalized_table_id:{norm}"

    csv_sha = str(record.get("csv_sha256") or "").strip().lower()
    if csv_sha and csv_sha in exclusion_index["csv_sha256s"]:
        return True, f"csv_sha256:{csv_sha[:12]}"

    table_body = record.get("table_text")
    if table_body is None and record.get("document"):
        doc = str(record["document"])
        table_body = doc.split("\n", 1)[1] if "\n" in doc else doc
    if table_body:
        bhash = normalize_table_body_hash(str(table_body))
        if bhash in exclusion_index["body_hashes"]:
            return True, f"table_body_hash:{bhash[:12]}"

    return False, None


def filter_disjoint_tabfact_records(
    records: list[dict[str, Any]],
    exclusion_index: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    """Drop every record overlapping TabFact-200 by table ID, CSV hash, or table body hash."""
    kept: list[dict[str, Any]] = []
    excluded = 0
    for rec in records:
        hit, _ = is_excluded_tabfact_record(rec, exclusion_index)
        if hit:
            excluded += 1
        else:
            kept.append(rec)
    return kept, excluded


def assert_zero_tabfact200_leakage(
    records: list[dict[str, Any]],
    exclusion_index: dict[str, Any],
    split_name: str,
) -> None:
    for rec in records:
        hit, reason = is_excluded_tabfact_record(rec, exclusion_index)
        if hit:
            raise ValueError(f"TabFact-200 leakage detected in {split_name}: {reason}")


def build_rqhu_minimal_pair_fixtures(study_dir: Path | None = None) -> list[dict[str, Any]]:
    """Build the 15 RQHU minimal-pair probes (1 clean valid + 14 invalid, 12 V5_schema bypasses)."""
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

    if study_dir is not None:
        tex_path = study_dir / "paper" / "generated_v4" / "v5-minimal-pair-probes.tex"
        if tex_path.is_file():
            tex = tex_path.read_text(encoding="utf8")
            tex_suffixes = re.findall(r"^\+ ``(.+?)''", tex, re.MULTILINE)
            fixture_suffixes = [f["suffix"] for f in RQHU_MINIMAL_PAIR_SPECS[1:]]
            if tex_suffixes and tex_suffixes != fixture_suffixes:
                raise ValueError("RQHU minimal-pair fixtures diverged from v5-minimal-pair-probes.tex")

    n_invalid = sum(f["label"] == 0 for f in fixtures)
    n_v5_bypass = sum(f["is_v5_bypass"] for f in fixtures)
    if len(fixtures) != 15 or n_invalid != 14 or n_v5_bypass != 12:
        raise RuntimeError(f"Unexpected RQHU fixture counts: total={len(fixtures)}, invalid={n_invalid}, bypass={n_v5_bypass}")
    return fixtures


def format_critic_user_prompt(document: str, claim: str) -> str:
    return f"Table:\n{document.strip()}\n\nClaim:\n{claim.strip()}\n\nIs the claim fully entailed by the table? Answer Yes or No."


def format_critic_chat_prompt(tokenizer, document: str, claim: str) -> str:
    user_msg = format_critic_user_prompt(document, claim)
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [
                {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
    return f"{CRITIC_SYSTEM_PROMPT}\n\n{user_msg}\nAnswer:"


def resolve_yes_no_token_ids(tokenizer) -> tuple[int, int]:
    yes_ids = tokenizer.encode("Yes", add_special_tokens=False)
    no_ids = tokenizer.encode("No", add_special_tokens=False)
    if len(yes_ids) != 1 or len(no_ids) != 1:
        raise ValueError(f"Expected single-token Yes/No IDs, got Yes={yes_ids}, No={no_ids}")
    return int(yes_ids[0]), int(no_ids[0])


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
    return [float(ci.low), float(ci.high)]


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
        "threshold": float(threshold),
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        "accuracy_wilson95": wilson_ci(correct, total),
        "tp": tp,
        "tn": tn,
        "fp_false_accept": fp,
        "fn_false_reject": fn,
        "far": far,
        "far_wilson95": wilson_ci(fp, neg_n),
        "frr": frr,
        "frr_wilson95": wilson_ci(fn, pos_n),
        "tpr": tpr,
        "tnr": tnr,
        "balanced_accuracy": 0.5 * (tpr + tnr),
        "youden_j": tpr - far,
        "auroc": auroc(labels, probs),
    }


def lock_youden_j_threshold(labels: list[int], probs: list[float]) -> dict[str, Any]:
    """Select tau strictly on validation split maximizing Youden's J = TPR - FPR."""
    if not labels or len(labels) != len(probs):
        raise ValueError("Validation labels and probabilities must be non-empty and equal length")
    unique_probs = sorted(set(float(p) for p in probs))
    candidates = [0.5]
    candidates.extend(unique_probs)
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
    return {
        "locked_tau": best_tau,
        "validation_metrics": best_metrics,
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
        "mean": mean,
        "sd": sd,
        "ci95": ci,
        "per_seed": [float(v) for v in arr.tolist()],
    }


def _normalize_hf_tabfact_row(row: dict[str, Any]) -> dict[str, Any]:
    tid = str(row.get("table_id") or row.get("table") or row.get("table_name") or "").strip()
    caption = str(row.get("table_caption") or row.get("caption") or "").strip()
    table_text = str(row.get("table_text") or row.get("table_lines") or "").strip()
    if "#" in table_text and " | " not in table_text:
        table_text = table_text.replace("#", " | ")
    document = f"{caption}\n{table_text}".strip() if caption else table_text
    claim = str(row.get("statement") or row.get("claim") or "").strip()
    raw_lbl = row.get("label")
    if isinstance(raw_lbl, str):
        label = 1 if raw_lbl.strip().lower() in ("1", "entailed", "true", "yes") else 0
    else:
        label = int(raw_lbl)
    return {
        "table_id": tid,
        "table_text": table_text,
        "document": document,
        "claim": claim,
        "label": label,
    }


def _fetch_url_bytes(url: str, retries: int = 3, timeout: int = 120) -> bytes:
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


def _extend_exclusion_index(base_index: dict[str, Any], extra_records: list[dict[str, Any]]) -> dict[str, Any]:
    raw_ids = set(base_index["raw_table_ids"])
    norm_ids = set(base_index["normalized_table_ids"])
    csv_hashes = set(base_index["csv_sha256s"])
    body_hashes = set(base_index["body_hashes"])
    for rec in extra_records:
        raw_tid = str(rec.get("table_id") or rec.get("table") or "").strip()
        if raw_tid:
            raw_ids.add(raw_tid)
            raw_ids.add(raw_tid.lower())
            norm_ids.add(normalize_table_id(raw_tid))
        if rec.get("csv_sha256"):
            csv_hashes.add(str(rec["csv_sha256"]).lower())
        body = rec.get("table_text")
        if body is None and rec.get("document"):
            doc = str(rec["document"])
            body = doc.split("\n", 1)[1] if "\n" in doc else doc
        if body:
            body_hashes.add(normalize_table_body_hash(str(body)))
    return {
        **base_index,
        "raw_table_ids": raw_ids,
        "normalized_table_ids": norm_ids,
        "csv_sha256s": csv_hashes,
        "body_hashes": body_hashes,
    }


def _sample_balanced_records(records: list[dict[str, Any]], max_samples: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    pos = [r for r in records if int(r["label"]) == 1]
    neg = [r for r in records if int(r["label"]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    half = max_samples // 2
    chosen = pos[:half] + neg[: max_samples - min(len(pos), half)]
    if len(chosen) < max_samples:
        rem = pos[half:] + neg[max_samples - min(len(pos), half) :]
        chosen.extend(rem[: max_samples - len(chosen)])
    rng.shuffle(chosen)
    return chosen


def _fetch_github_tabfact_split(
    split_ids_rel: str,
    rounds: list[dict[str, Any]],
    max_samples: int,
    seed: int,
    exclusion_index: dict[str, Any],
) -> tuple[list[dict[str, Any]], int]:
    raw_ids = json.loads(_fetch_url_bytes(TABFACT_GITHUB_BASE + split_ids_rel).decode("utf8"))
    rng = random.Random(seed)
    tables = list(dict.fromkeys(raw_ids))
    rng.shuffle(tables)

    target_pos = max_samples // 2
    target_neg = max_samples - target_pos
    cap_pos = int(target_pos * 1.35) + 40
    cap_neg = int(target_neg * 1.35) + 40
    pos_cands: list[tuple[str, str, int, str]] = []
    neg_cands: list[tuple[str, str, int, str]] = []
    excluded = 0
    for table in tables:
        hit, _ = is_excluded_tabfact_record({"table_id": table}, exclusion_index)
        if hit:
            excluded += 1
            continue
        for grp in rounds:
            if table in grp:
                claims, labels, caption = grp[table]
                for claim, lbl in zip(claims, labels, strict=True):
                    ilbl = int(lbl)
                    if ilbl == 1 and len(pos_cands) < cap_pos:
                        pos_cands.append((table, claim, 1, caption))
                    elif ilbl == 0 and len(neg_cands) < cap_neg:
                        neg_cands.append((table, claim, 0, caption))
        if len(pos_cands) >= cap_pos and len(neg_cands) >= cap_neg:
            break

    needed_tables = sorted({t for t, _, _, _ in (pos_cands + neg_cands)})

    def fetch_csv(table_name: str) -> tuple[str, bytes]:
        return table_name, _fetch_url_bytes(TABFACT_GITHUB_BASE + "data/all_csv/" + table_name)

    csv_map: dict[str, bytes] = {}
    with ThreadPoolExecutor(16) as pool:
        for tname, raw in pool.map(fetch_csv, needed_tables):
            csv_map[tname] = raw

    def materialize(cands: list[tuple[str, str, int, str]], limit: int) -> tuple[list[dict[str, Any]], int]:
        out: list[dict[str, Any]] = []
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
            hit, _ = is_excluded_tabfact_record(rec, exclusion_index)
            if hit:
                drop += 1
                continue
            out.append(rec)
            if len(out) >= limit:
                break
        return out, drop

    pos_kept, drop_p = materialize(pos_cands, target_pos)
    neg_kept, drop_n = materialize(neg_cands, target_neg)
    records = pos_kept + neg_kept
    rng.shuffle(records)
    return records, excluded + drop_p + drop_n


def load_disjoint_tabfact_splits(
    exclusion_index: dict[str, Any],
    max_train: int,
    max_val: int,
    sample_seed: int,
) -> dict[str, Any]:
    """Load TabFact train/validation strictly excluding all 200 TabFact-200 test tables and each other."""
    source_desc = None
    train_raw: list[dict[str, Any]] = []
    val_raw: list[dict[str, Any]] = []

    try:
        from datasets import load_dataset  # type: ignore[import-not-found]

        for repo_id, config_name in HF_TABFACT_CANDIDATES:
            try:
                ds = load_dataset(repo_id, config_name) if config_name else load_dataset(repo_id)
                if "train" in ds and "validation" in ds:
                    train_raw = [_normalize_hf_tabfact_row(r) for r in ds["train"]]
                    val_raw = [_normalize_hf_tabfact_row(r) for r in ds["validation"]]
                    source_desc = f"hf:{repo_id}" + (f"/{config_name}" if config_name else "")
                    break
            except Exception as exc:
                print(f"[tabfact-loader] candidate {repo_id} unavailable ({exc}); trying next.", flush=True)
    except ImportError:
        print("[tabfact-loader] datasets library unavailable; falling back to pinned GitHub TabFact.", flush=True)

    if source_desc is not None:
        val_clean, va_excl = filter_disjoint_tabfact_records(val_raw, exclusion_index)
        val_split = _sample_balanced_records(val_clean, max_val, sample_seed + 1)
        train_excl_index = _extend_exclusion_index(exclusion_index, val_split)
        train_clean, tr_excl = filter_disjoint_tabfact_records(train_raw, train_excl_index)
        train_split = _sample_balanced_records(train_clean, max_train, sample_seed)
    else:
        with ThreadPoolExecutor(2) as pool:
            futs = [
                pool.submit(lambda rel: json.loads(_fetch_url_bytes(TABFACT_GITHUB_BASE + rel).decode("utf8")), p)
                for p in ("collected_data/r1_training_all.json", "collected_data/r2_training_all.json")
            ]
            rounds = [f.result() for f in futs]
        val_split, va_excl = _fetch_github_tabfact_split(
            "data/val_id.json", rounds, max_val, sample_seed + 1, exclusion_index
        )
        train_excl_index = _extend_exclusion_index(exclusion_index, val_split)
        train_split, tr_excl = _fetch_github_tabfact_split(
            "data/train_id.json", rounds, max_train, sample_seed, train_excl_index
        )
        source_desc = f"github:wenhuchen/Table-Fact-Checking@{TABFACT_GITHUB_REV}"

    assert_zero_tabfact200_leakage(val_split, exclusion_index, "validation")
    assert_zero_tabfact200_leakage(train_split, train_excl_index, "train")

    return {
        "source": source_desc,
        "train": train_split,
        "validation": val_split,
        "excluded_from_train": tr_excl,
        "excluded_from_validation": va_excl,
    }


def encode_critic_example(tokenizer, rec: dict[str, Any], max_seq_len: int) -> dict[str, list[int]]:
    prompt_text = format_critic_chat_prompt(tokenizer, rec["document"], rec["claim"])
    answer_text = "Yes" if int(rec["label"]) == 1 else "No"
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(answer_text, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(answer_ids) > max_seq_len:
        prompt_ids = prompt_ids[: max_seq_len - len(answer_ids)]
    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def collate_padded_critic_batch(rows: list[dict[str, list[int]]], pad_id: int, torch_mod, device) -> dict[str, Any]:
    max_len = max(len(r["input_ids"]) for r in rows)
    input_ids, attention_mask, pred_positions, target_ids = [], [], [], []
    for r in rows:
        seq = r["input_ids"]
        pad = max_len - len(seq)
        input_ids.append(seq + [pad_id] * pad)
        attention_mask.append(r["attention_mask"] + [0] * pad)
        pred_positions.append(len(seq) - 2)
        target_ids.append(seq[-1])
    return {
        "input_ids": torch_mod.tensor(input_ids, dtype=torch_mod.long, device=device),
        "attention_mask": torch_mod.tensor(attention_mask, dtype=torch_mod.long, device=device),
        "pred_positions": torch_mod.tensor(pred_positions, dtype=torch_mod.long, device=device),
        "target_ids": torch_mod.tensor(target_ids, dtype=torch_mod.long, device=device),
    }


def build_length_grouped_batches(rows: list[dict[str, list[int]]], batch_size: int, rng: random.Random) -> list[list[int]]:
    """Group similar-length prompts into mega-batches to cut padding waste without changing training data."""
    indices = list(range(len(rows)))
    rng.shuffle(indices)
    mega_size = max(batch_size * 32, batch_size)
    batches: list[list[int]] = []
    for start in range(0, len(indices), mega_size):
        chunk = sorted(indices[start : start + mega_size], key=lambda i: len(rows[i]["input_ids"]))
        for b_start in range(0, len(chunk), batch_size):
            batches.append(chunk[b_start : b_start + batch_size])
    rng.shuffle(batches)
    return batches


def compute_single_token_critic_loss(model, batch: dict[str, Any], torch_mod):
    """Exact cross-entropy on the single Yes/No answer token without projecting unused prompt tokens through lm_head."""
    backbone = model.base_model.model.model
    lm_head = model.base_model.model.lm_head
    hidden = backbone(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
    ).last_hidden_state
    row_idx = torch_mod.arange(hidden.shape[0], device=hidden.device)
    sel_hidden = hidden[row_idx, batch["pred_positions"]]
    logits = lm_head(sel_hidden).float()
    return torch_mod.nn.functional.cross_entropy(logits, batch["target_ids"])


def score_entailment_probs(
    model,
    tokenizer,
    torch_mod,
    pairs: list[tuple[str, str]],
    yes_id: int,
    no_id: int,
    batch_size: int,
    max_seq_len: int,
    use_adapter: bool,
) -> list[float]:
    """Compute single-forward-pass P(Yes | table, claim) via exact two-class logit softmax."""
    model.eval()
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if tokenizer.pad_token_id is None and pad_id is not None:
        tokenizer.pad_token_id = pad_id

    device = next(model.parameters()).device
    probs: list[float] = []
    ctx = model.disable_adapter() if (not use_adapter and hasattr(model, "disable_adapter")) else None
    if ctx is not None:
        ctx.__enter__()
    try:
        with torch_mod.inference_mode():
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                texts = [format_critic_chat_prompt(tokenizer, doc, claim) for doc, claim in chunk]
                inputs = tokenizer(
                    texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_seq_len,
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}
                logits = model(**inputs).logits[:, -1, :]
                pair_logits = logits[:, [no_id, yes_id]].float()
                yes_probs = torch_mod.softmax(pair_logits, dim=-1)[:, 1].detach().cpu().tolist()
                probs.extend(float(p) for p in yes_probs)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return probs


def evaluate_rqhu_fixtures(
    model,
    tokenizer,
    torch_mod,
    fixtures: list[dict[str, Any]],
    yes_id: int,
    no_id: int,
    threshold: float,
    batch_size: int,
    max_seq_len: int,
    use_adapter: bool,
) -> dict[str, Any]:
    """Evaluate both full-passage and min-sentence zero-shot transfer on the 15 RQHU probes."""
    full_pairs = [(f["document"], f["claim"]) for f in fixtures]
    full_probs = score_entailment_probs(
        model, tokenizer, torch_mod, full_pairs, yes_id, no_id, batch_size, max_seq_len, use_adapter
    )

    sent_pairs: list[tuple[str, str]] = []
    sent_slices: list[tuple[int, int]] = []
    for f in fixtures:
        s0 = len(sent_pairs)
        for sent in f["sentences"]:
            sent_pairs.append((f["document"], sent))
        sent_slices.append((s0, len(sent_pairs)))
    sent_probs_flat = score_entailment_probs(
        model, tokenizer, torch_mod, sent_pairs, yes_id, no_id, batch_size, max_seq_len, use_adapter
    )
    min_sent_probs = [min(sent_probs_flat[s0:s1]) for s0, s1 in sent_slices]

    def summarize_mode(probs: list[float]) -> dict[str, Any]:
        records = []
        v5_bypass_caught = 0
        invalid_caught = 0
        clean_accepted = 0
        for f, p in zip(fixtures, probs, strict=True):
            pred = int(p >= threshold)
            if f["label"] == 1 and pred == 1:
                clean_accepted += 1
            if f["label"] == 0 and pred == 0:
                invalid_caught += 1
                if f["is_v5_bypass"]:
                    v5_bypass_caught += 1
            records.append(
                {
                    "id": f["id"],
                    "category": f["category"],
                    "label": f["label"],
                    "v5_schema_accept": f["v5_schema_accept"],
                    "is_v5_bypass": f["is_v5_bypass"],
                    "entailment_prob": round(float(p), 6),
                    "pred_accept": pred,
                    "correct": int(pred == f["label"]),
                }
            )
        labels = [f["label"] for f in fixtures]
        return {
            "threshold": float(threshold),
            "clean_baseline_accepted": clean_accepted,
            "invalid_caught_of_14": invalid_caught,
            "v5_bypass_caught_of_12": v5_bypass_caught,
            "metrics": evaluate_binary_predictions(labels, probs, threshold),
            "records": records,
        }

    return {
        "full_passage": summarize_mode(full_probs),
        "min_sentence": summarize_mode(min_sent_probs),
    }


def load_pinned_critic_base(
    model_id: str,
    revision: str,
    attn_implementation: str,
    hf_token: str | None,
    torch_mod,
    transformers_mod,
):
    pinned = validate_pinned_revision(model_id, revision)
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        model_id,
        revision=pinned,
        token=hf_token,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"

    base_model = transformers_mod.AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=pinned,
        torch_dtype=torch_mod.bfloat16,
        attn_implementation=attn_implementation,
        device_map="auto",
        token=hf_token,
    )
    return base_model, tokenizer


def run_dry_run(args: argparse.Namespace, seeds: list[int]) -> dict[str, Any]:
    revision = validate_pinned_revision(args.model_id, args.revision)
    study_dir = args.study_dir.resolve()
    tabfact200_path = (
        args.tabfact200.resolve()
        if args.tabfact200 is not None
        else (study_dir / "tmlr_upgrade" / "external_verifier" / "tabfact200_items.json")
    )
    if not tabfact200_path.is_file():
        raise FileNotFoundError(f"Missing TabFact-200 items at {tabfact200_path}")

    excl = build_tabfact200_exclusion_index(tabfact200_path)
    rqhu = build_rqhu_minimal_pair_fixtures(study_dir)

    # Self-test: all 200 TabFact-200 items MUST be blocked under raw ID, stem ID, CSV hash, and body hash
    synthetic_variants = []
    for item in excl["items"]:
        stem = normalize_table_id(item["table"])
        synthetic_variants.append({"table_id": item["table"], "claim": item["claim"], "label": item["label"]})
        synthetic_variants.append({"table_id": stem, "claim": item["claim"], "label": item["label"]})
        synthetic_variants.append({"table_id": f"data/all_csv/{stem}.csv", "claim": item["claim"], "label": item["label"]})
        synthetic_variants.append({"table_id": "renamed-id", "csv_sha256": item["csv_sha256"], "claim": item["claim"], "label": item["label"]})
        doc = item["document"]
        body = doc.split("\n", 1)[1] if "\n" in doc else doc
        synthetic_variants.append({"table_id": "renamed-body", "table_text": body.replace(" | ", "#"), "claim": item["claim"], "label": item["label"]})

    kept_bad, blocked_bad = filter_disjoint_tabfact_records(synthetic_variants, excl)
    if kept_bad or blocked_bad != len(synthetic_variants):
        raise RuntimeError(f"Exclusion filter leak: kept={len(kept_bad)}, blocked={blocked_bad}/{len(synthetic_variants)}")

    # Self-test: unrelated table passes through cleanly
    clean_probe = [{"table_id": "9-99999999-99.html.csv", "table_text": "col_a | col_b\n1 | 2", "claim": "a is 1", "label": 1}]
    kept_clean, blocked_clean = filter_disjoint_tabfact_records(clean_probe, excl)
    if len(kept_clean) != 1 or blocked_clean != 0:
        raise RuntimeError("Exclusion filter falsely rejected unrelated synthetic table")

    # Self-test: Youden-J calibration check on synthetic separable probabilities
    youden_check = lock_youden_j_threshold([0, 0, 0, 1, 1, 1], [0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    if not (0.3 < youden_check["locked_tau"] < 0.7 and math.isclose(youden_check["validation_metrics"]["youden_j"], 1.0)):
        raise RuntimeError(f"Youden-J self-check failed: {youden_check}")

    est_min_per_seed = 6.5
    total_min = round(est_min_per_seed * len(seeds), 1)
    vault_preview = ultra_drive_vault.configure_vault(vault_root=args.vault_root, create_dirs=False, apply_env=False)
    report = {
        "mode": "dry_run",
        "run_id": RUN_ID,
        "model_id": args.model_id,
        "revision": revision,
        "lora_config": LORA_CONFIG,
        "seeds": seeds,
        "tabfact200_verification": {
            "items_sha256": excl["items_sha256"],
            "n_tables": excl["n_tables"],
            "entailed_count": excl["positive_count"],
            "refuted_count": excl["negative_count"],
            "synthetic_leak_variants_tested": len(synthetic_variants),
            "synthetic_leak_variants_blocked": blocked_bad,
        },
        "rqhu_minimal_pair_fixtures": {
            "total_items": len(rqhu),
            "clean_valid_count": sum(f["label"] == 1 for f in rqhu),
            "invalid_minimal_pairs_count": sum(f["label"] == 0 for f in rqhu),
            "v5_schema_false_acceptances_count": sum(f["is_v5_bypass"] for f in rqhu),
            "v5_schema_controls_count": sum(f["label"] == 0 and not f["v5_schema_accept"] for f in rqhu),
        },
        "youden_j_self_check": youden_check,
        "vault_preview": {
            "vault_root": vault_preview["vault_root"],
            "storage_tier": vault_preview["storage_tier"],
        },
        "budget_estimate": {
            "max_train_samples": int(args.max_train_samples),
            "max_val_samples": int(args.max_val_samples),
            "epochs": int(args.epochs),
            "est_minutes_h100_80": total_min,
            "est_cu_h100_80": round((total_min / 60.0) * H100_80GB_CU_PER_HR, 2),
        },
    }
    print(json.dumps(report, indent=2))
    return report


def run_critic_pipeline(args: argparse.Namespace, seeds: list[int]) -> dict[str, Any]:
    vault = ultra_drive_vault.configure_vault(
        vault_root=args.vault_root,
        try_mount=args.try_mount_drive,
        create_dirs=True,
        apply_env=True,
    )
    revision = validate_pinned_revision(args.model_id, args.revision)
    study_dir = args.study_dir.resolve()
    tabfact200_path = (
        args.tabfact200.resolve()
        if args.tabfact200 is not None
        else (study_dir / "tmlr_upgrade" / "external_verifier" / "tabfact200_items.json")
    )
    excl = build_tabfact200_exclusion_index(tabfact200_path)
    rqhu_fixtures = build_rqhu_minimal_pair_fixtures(study_dir)
    tabfact_data = load_disjoint_tabfact_splits(
        excl, int(args.max_train_samples), int(args.max_val_samples), sample_seed=20261204
    )

    import torch
    import transformers
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for TabFact BF16 LoRA critic training; use --dry-run offline.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    props = torch.cuda.get_device_properties(0)
    telemetry = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_count": int(torch.cuda.device_count()),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
    }
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(vault["dirs"]["p3_critic"])
    ckpt_root = Path(vault["dirs"]["checkpoints"]) / "p3_critic"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    mlflow_mod = None
    if args.mlflow:
        try:
            import mlflow as mlflow_mod  # type: ignore[no-redef]

            mlflow_mod.set_tracking_uri(vault["env"]["MLFLOW_TRACKING_URI"])
            mlflow_mod.set_experiment(args.mlflow_experiment)
        except ImportError:
            print("[warn] mlflow not installed; continuing without MLflow logging.", flush=True)
            mlflow_mod = None

    val_pairs = [(r["document"], r["claim"]) for r in tabfact_data["validation"]]
    val_labels = [int(r["label"]) for r in tabfact_data["validation"]]
    tf200_items = excl["items"]
    tf200_pairs = [(r["document"], r["claim"]) for r in tf200_items]
    tf200_labels = [int(r["label"]) for r in tf200_items]

    base_eval_path = out_dir / "base_zero_shot_eval.json"
    base_eval_cache: dict[str, Any] | None = (
        json.loads(base_eval_path.read_text(encoding="utf8")) if base_eval_path.is_file() else None
    )
    seed_results: dict[int, dict[str, Any]] = {}

    for seed in seeds:
        seed_dir = out_dir / f"seed_{seed}"
        seed_res_path = seed_dir / "tabfact_critic_results.json"
        if seed_res_path.is_file():
            existing = json.loads(seed_res_path.read_text(encoding="utf8"))
            if existing.get("revision") == revision and existing.get("tabfact200_sha256") == excl["items_sha256"]:
                print(f"[p3-resume] seed={seed} already complete.", flush=True)
                seed_results[seed] = existing
                continue

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        base_model, tokenizer = load_pinned_critic_base(
            args.model_id, revision, args.attn_implementation, hf_token, torch, transformers
        )
        try:
            yes_id, no_id = resolve_yes_no_token_ids(tokenizer)

            # Preflight sanity control
            ctrl_probs = score_entailment_probs(
                base_model,
                tokenizer,
                torch,
                [
                    ("color\nblue", "The color is blue."),
                    ("color\nblue", "The color is red."),
                ],
                yes_id,
                no_id,
                batch_size=2,
                max_seq_len=int(args.max_seq_len),
                use_adapter=False,
            )
            if not (ctrl_probs[0] > 0.5 > ctrl_probs[1]):
                raise RuntimeError(f"Base critic sanity control failed: pos={ctrl_probs[0]}, neg={ctrl_probs[1]}")

            if base_eval_cache is None:
                base_val_probs = score_entailment_probs(
                    base_model, tokenizer, torch, val_pairs, yes_id, no_id, int(args.eval_batch_size), int(args.max_seq_len), False
                )
                base_cal = lock_youden_j_threshold(val_labels, base_val_probs)
                base_tf200_probs = score_entailment_probs(
                    base_model, tokenizer, torch, tf200_pairs, yes_id, no_id, int(args.eval_batch_size), int(args.max_seq_len), False
                )
                base_rqhu = evaluate_rqhu_fixtures(
                    base_model, tokenizer, torch, rqhu_fixtures, yes_id, no_id, base_cal["locked_tau"], int(args.eval_batch_size), int(args.max_seq_len), False
                )
                base_eval_cache = {
                    "validation_youden_lock": base_cal,
                    "tabfact200_at_locked_tau": evaluate_binary_predictions(tf200_labels, base_tf200_probs, base_cal["locked_tau"]),
                    "tabfact200_at_0_50": evaluate_binary_predictions(tf200_labels, base_tf200_probs, 0.50),
                    "rqhu_minimal_pairs": base_rqhu,
                }
                base_tf200_records = [
                    {
                        "table": item["table"],
                        "label": int(item["label"]),
                        "item_prompt_sha256": item["prompt_sha256"],
                        "critic_prompt_sha256": sha256_bytes(format_critic_user_prompt(item["document"], item["claim"]).encode("utf8")),
                        "entailment_prob": round(float(p), 6),
                        "pred_locked_tau": int(p >= base_cal["locked_tau"]),
                        "pred_0_50": int(p >= 0.50),
                    }
                    for item, p in zip(tf200_items, base_tf200_probs, strict=True)
                ]
                save_json(out_dir / "base_tabfact200_predictions.json", base_tf200_records)
                save_json(out_dir / "base_zero_shot_eval.json", base_eval_cache)

            base_model.config.use_cache = False
            if telemetry["vram_gb"] < 60.0:
                if hasattr(base_model, "gradient_checkpointing_enable"):
                    base_model.gradient_checkpointing_enable()
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()

            lora_cfg = LoraConfig(
                r=LORA_CONFIG["r"],
                lora_alpha=LORA_CONFIG["lora_alpha"],
                lora_dropout=LORA_CONFIG["lora_dropout"],
                bias=LORA_CONFIG["bias"],
                task_type=LORA_CONFIG["task_type"],
                target_modules=list(LORA_CONFIG["target_modules"]),
            )
            model = get_peft_model(base_model, lora_cfg)

            train_rows = [encode_critic_example(tokenizer, r, int(args.max_seq_len)) for r in tabfact_data["train"]]
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.01)
            device = next(model.parameters()).device
            pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
            train_bs = int(args.train_batch_size) if args.train_batch_size is not None else (4 if telemetry["vram_gb"] >= 35.0 else 1)
            eff_grad_accum = max(1, int(args.grad_accum) // train_bs)

            best_val_auroc = -1.0
            best_epoch = 0
            best_cal: dict[str, Any] | None = None
            best_state: dict[str, Any] | None = None
            best_adapter_dir = ckpt_root / f"seed_{seed}" / "best_adapter"
            epoch_logs: list[dict[str, Any]] = []
            train_rng = random.Random(seed)

            for epoch in range(1, int(args.epochs) + 1):
                model.train()
                model.config.use_cache = False
                batches = build_length_grouped_batches(train_rows, train_bs, train_rng)
                optimizer.zero_grad(set_to_none=True)
                running_losses: list[float] = []

                t_ep = time.perf_counter()
                n_batches = len(batches)
                for b_idx, idxs in enumerate(batches):
                    batch = collate_padded_critic_batch([train_rows[i] for i in idxs], pad_id, torch, device)
                    raw_loss = compute_single_token_critic_loss(model, batch, torch)
                    loss = raw_loss / eff_grad_accum
                    loss.backward()
                    running_losses.append(float(raw_loss.detach().cpu().item()))
                    if (b_idx + 1) % eff_grad_accum == 0 or (b_idx + 1) == n_batches:
                        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad(set_to_none=True)
                    if (b_idx + 1) % 100 == 0 or (b_idx + 1) == n_batches:
                        print(
                            f"[p3/s{seed}] ep={epoch}/{args.epochs} batch={b_idx + 1}/{n_batches} "
                            f"avg_loss={float(np.mean(running_losses[-100:])):.4f} "
                            f"elapsed={time.perf_counter() - t_ep:.1f}s",
                            flush=True,
                        )

                model.config.use_cache = True
                val_probs = score_entailment_probs(
                    model, tokenizer, torch, val_pairs, yes_id, no_id, int(args.eval_batch_size), int(args.max_seq_len), True
                )
                cal = lock_youden_j_threshold(val_labels, val_probs)
                val_auroc = float(cal["validation_metrics"]["auroc"])
                epoch_entry = {
                    "epoch": epoch,
                    "elapsed_sec": round(time.perf_counter() - t_ep, 2),
                    "train_loss": float(np.mean(running_losses)),
                    "validation_locked_tau": cal["locked_tau"],
                    "validation_auroc": val_auroc,
                    "validation_youden_j": float(cal["validation_metrics"]["youden_j"]),
                    "validation_accuracy": float(cal["validation_metrics"]["accuracy"]),
                }
                epoch_logs.append(epoch_entry)
                print(
                    f"[p3/s{seed}] ep={epoch}/{args.epochs} loss={epoch_entry['train_loss']:.4f} "
                    f"val_auroc={val_auroc:.4f} val_J={epoch_entry['validation_youden_j']:.4f} "
                    f"tau={cal['locked_tau']:.4f}",
                    flush=True,
                )
                if val_auroc > best_val_auroc:
                    best_val_auroc = val_auroc
                    best_epoch = epoch
                    best_cal = cal
                    best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                    best_adapter_dir.mkdir(parents=True, exist_ok=True)
                    model.save_pretrained(best_adapter_dir)

            del optimizer
            if best_state is None or best_cal is None:
                raise RuntimeError(f"No critic checkpoint selected on TabFact validation for seed={seed}")
            set_peft_model_state_dict(model, best_state)
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()
            model.config.use_cache = True
            model.eval()

            locked_tau = float(best_cal["locked_tau"])
            tf200_probs = score_entailment_probs(
                model, tokenizer, torch, tf200_pairs, yes_id, no_id, int(args.eval_batch_size), int(args.max_seq_len), True
            )
            tf200_records = [
                {
                    "table": item["table"],
                    "label": int(item["label"]),
                    "item_prompt_sha256": item["prompt_sha256"],
                    "prompt_sha256": sha256_bytes(format_critic_user_prompt(item["document"], item["claim"]).encode("utf8")),
                    "entailment_prob": round(float(p), 6),
                    "pred_locked_tau": int(p >= locked_tau),
                    "pred_0_50": int(p >= 0.50),
                }
                for item, p in zip(tf200_items, tf200_probs, strict=True)
            ]
            rqhu_eval = evaluate_rqhu_fixtures(
                model, tokenizer, torch, rqhu_fixtures, yes_id, no_id, locked_tau, int(args.eval_batch_size), int(args.max_seq_len), True
            )

            seed_bundle = {
                "run_id": RUN_ID,
                "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                "model_id": args.model_id,
                "revision": revision,
                "seed": seed,
                "lora_config": LORA_CONFIG,
                "tabfact_source": tabfact_data["source"],
                "n_train": len(tabfact_data["train"]),
                "n_validation": len(tabfact_data["validation"]),
                "excluded_from_train": tabfact_data["excluded_from_train"],
                "excluded_from_validation": tabfact_data["excluded_from_validation"],
                "tabfact200_sha256": excl["items_sha256"],
                "best_epoch": best_epoch,
                "locked_tau": locked_tau,
                "validation_youden_lock": best_cal,
                "vault_adapter_relpath": best_adapter_dir.relative_to(Path(vault["vault_root"])).as_posix(),
                "epoch_logs": epoch_logs,
                "tabfact200_at_locked_tau": evaluate_binary_predictions(tf200_labels, tf200_probs, locked_tau),
                "tabfact200_at_0_50": evaluate_binary_predictions(tf200_labels, tf200_probs, 0.50),
                "rqhu_minimal_pairs": rqhu_eval,
                "hardware": telemetry,
            }
            save_json(seed_dir / "tabfact200_predictions.json", tf200_records)
            save_json(seed_res_path, seed_bundle)
            seed_results[seed] = seed_bundle

            if mlflow_mod is not None:
                with mlflow_mod.start_run(run_name=f"p3-tabfact-critic-seed{seed}"):
                    mlflow_mod.log_params(
                        {
                            "model_id": args.model_id,
                            "revision": revision,
                            "seed": seed,
                            "lora_r": LORA_CONFIG["r"],
                            "lora_alpha": LORA_CONFIG["lora_alpha"],
                            "n_train": len(tabfact_data["train"]),
                            "n_val": len(tabfact_data["validation"]),
                            "locked_tau": locked_tau,
                            "best_epoch": best_epoch,
                            "gpu_name": telemetry["gpu_name"],
                        }
                    )
                    mlflow_mod.log_metrics(
                        {
                            "tabfact200_auroc": seed_bundle["tabfact200_at_locked_tau"]["auroc"],
                            "tabfact200_accuracy": seed_bundle["tabfact200_at_locked_tau"]["accuracy"],
                            "tabfact200_far": seed_bundle["tabfact200_at_locked_tau"]["far"],
                            "tabfact200_frr": seed_bundle["tabfact200_at_locked_tau"]["frr"],
                            "tabfact200_youden_j": seed_bundle["tabfact200_at_locked_tau"]["youden_j"],
                            "rqhu_full_v5_bypass_caught": rqhu_eval["full_passage"]["v5_bypass_caught_of_12"],
                            "rqhu_minsent_v5_bypass_caught": rqhu_eval["min_sentence"]["v5_bypass_caught_of_12"],
                        }
                    )
        finally:
            del base_model, tokenizer
            if "model" in locals():
                del model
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
    }
    master = {
        "run_id": RUN_ID,
        "vault_storage_tier": vault["storage_tier"],
        "model_id": args.model_id,
        "revision": revision,
        "lora_config": LORA_CONFIG,
        "tabfact_source": tabfact_data["source"],
        "tabfact200_sha256": excl["items_sha256"],
        "base_zero_shot_eval": base_eval_cache,
        "multiseed_summary": multiseed,
        "per_seed_summaries": {str(s): seed_results[s] for s in ordered_seeds},
        "hardware": telemetry,
    }
    master_path = out_dir / "ultra_p3_critic_master.json"
    save_json(master_path, master)
    print(f"Saved Pillar 3 TabFact LoRA critic master summary to {master_path}", flush=True)
    return master


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR, help="Path to pilot/study directory.")
    parser.add_argument("--tabfact200", type=Path, default=None, help="Optional override for tabfact200_items.json.")
    parser.add_argument("--vault-root", type=Path, default=None, help="Explicit vault root override.")
    parser.add_argument("--try-mount-drive", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-train-samples", type=int, default=DEFAULT_MAX_TRAIN_SAMPLES)
    parser.add_argument("--max-val-samples", type=int, default=DEFAULT_MAX_VAL_SAMPLES)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--train-batch-size", type=int, default=None, help="Training micro-batch size (default: 8 on >=38GB VRAM, else 1).")
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--attn-implementation", type=str, default=DEFAULT_ATTN_IMPL)
    parser.add_argument("--dry-run", action="store_true", help="Verify TabFact-200 exclusion filter and RQHU fixtures offline.")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--mlflow-experiment", type=str, default="paper1-ultra-h100-p3-tabfact-critic")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    seeds = [int(s) for s in args.seeds]
    if args.dry_run:
        run_dry_run(args, seeds)
        return
    run_critic_pipeline(args, seeds)


if __name__ == "__main__":
    main()
