"""Google AI Ultra H100 Pillar 2: Multi-seed (101, 202, 303) BF16 LoRA on Qwen2.5-7B and 14B."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ultra_drive_vault  # noqa: E402

RUN_ID = "ultra-h100-p2-bf16-lora-20261204"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ANY_PLACEHOLDER_RE = re.compile(r"<VAL_\d+>")
H100_80GB_CU_PER_HR = 14.5

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "params_b": 7.6,
        "bf16_train_vram_gb": 22.0,
        "default_eval_batch_size": 8,
        "gated": False,
        "est_minutes_per_seed_h100": 4.0,
    },
    "qwen2.5-14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "params_b": 14.8,
        "bf16_train_vram_gb": 38.0,
        "default_eval_batch_size": 8,
        "gated": False,
        "est_minutes_per_seed_h100": 7.5,
    },
}

DEFAULT_SEEDS = (101, 202, 303)
LORA_CONFIG: dict[str, Any] = {
    "r": 32,
    "lora_alpha": 64,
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

DEFAULT_EPOCHS = 3
DEFAULT_LR = 1.5e-4
DEFAULT_MAX_SEQ_LEN = 1536
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_GRAD_ACCUM = 8
DEFAULT_ATTN_IMPL = "sdpa"
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261204

EVAL_ARMS = (
    "direct_stale",
    "table_span_mask_rule",
    "bf16_lora_editor",
    "oracle_mask_then_revise",
)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_support_modules(study_dir: Path):
    study_dir = study_dir.resolve()
    ext_prose_dir = study_dir / "tmlr_upgrade" / "external_prose"
    for p in (str(study_dir), str(ext_prose_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    scigen_build = _load_module("ultra_p2_scigen_build", ext_prose_dir / "build.py")
    scigen_scorer = _load_module("ultra_p2_scigen_scorer", ext_prose_dir / "scorer.py")
    verify_freeze_mod = _load_module("ultra_p2_verify_freeze", study_dir / "verify_freeze.py")
    return scigen_build, scigen_scorer, verify_freeze_mod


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


def resolve_selected_models(requested: list[str]) -> list[str]:
    if not requested or "all" in requested:
        return list(MODEL_SPECS)
    out: list[str] = []
    for key in requested:
        if key not in MODEL_SPECS:
            raise ValueError(f"Unknown model key {key!r}; valid choices: {sorted([*MODEL_SPECS, 'all'])}")
        if key not in out:
            out.append(key)
    return out


def resolve_dataset_paths(
    study_dir: Path,
    cases_override: Path | None,
    lineage_override: Path | None,
) -> tuple[Path, Path, Path]:
    study_dir = study_dir.resolve()
    colab_v6_dir = study_dir / "tmlr_upgrade" / "colab_gpu_v6"
    cases_path = cases_override.resolve() if cases_override is not None else (colab_v6_dir / "scigen_sft_cases.json")
    lineage_path = lineage_override.resolve() if lineage_override is not None else (colab_v6_dir / "scigen_sft_lineage.tsv")
    existing_cases_path = study_dir / "tmlr_upgrade" / "external_prose" / "cases.json"
    return cases_path, lineage_path, existing_cases_path


def compute_row_decimal_sets(case: dict[str, Any], scigen_scorer) -> tuple[set[Decimal], set[Decimal]]:
    target_idx = int(case["target_row_index"])
    target_row_decs: set[Decimal] = set()
    other_row_decs: set[Decimal] = set()
    for row_idx, row in enumerate(case["rows"]):
        for cell in row:
            _, decs = scigen_scorer.extract_numbers(str(cell))
            if row_idx == target_idx:
                target_row_decs |= decs
            else:
                other_row_decs |= decs
    return target_row_decs, other_row_decs


def extract_background_numbers(case: dict[str, Any], scigen_scorer) -> list[tuple[int, int, str, Decimal]]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[tuple[int, int, str, Decimal]] = []
    for match in scigen_scorer.NUMBER_RE.finditer(case["human_draft"]):
        if (match.start() < s0[1] and match.end() > s0[0]) or (match.start() < s1[1] and match.end() > s1[0]):
            continue
        dec = scigen_scorer._to_decimal(match.group(0))
        if dec is not None:
            out.append((match.start(), match.end(), match.group(0).replace("−", "-"), dec))
    return out


def table_span_mask_audit(case: dict[str, Any], scigen_scorer) -> dict[str, Any]:
    """Deterministically mask draft numbers in (other_row_decs - target_row_decs) with <VAL_i>."""
    target_row_decs, other_row_decs = compute_row_decimal_sets(case, scigen_scorer)
    mask_decs = other_row_decs - target_row_decs
    draft = case["stale_draft"]

    parts: list[str] = []
    masked_spans: list[dict[str, Any]] = []
    cursor = 0
    val_index = 0
    for match in scigen_scorer.NUMBER_RE.finditer(draft):
        dec = scigen_scorer._to_decimal(match.group(0))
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
    planted_stale_masked = sum(1 for d in stale_decs if masked_dec_counter[d] > 0)

    bg_items = extract_background_numbers(case, scigen_scorer)
    bg_false_masked = sum(1 for _, _, _, d in bg_items if d in mask_decs)
    return {
        "masked_draft": masked_draft,
        "masked_spans": masked_spans,
        "n_masked": len(masked_spans),
        "planted_stale_masked": planted_stale_masked,
        "planted_stale_total": len(stale_decs),
        "bg_false_masked": bg_false_masked,
        "bg_total": len(bg_items),
        "bg_preserved": len(bg_items) - bg_false_masked,
        "other_row_only_decs": sorted(str(d) for d in mask_decs),
    }


def make_arm_prompt(case: dict[str, Any], arm: str, scigen_build, scigen_scorer) -> str:
    table_txt = scigen_build.format_table(case["headers"], case["rows"])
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

    if arm == "oracle_mask_then_revise":
        inst = (
            f'Fill in the masked placeholders (<VAL_1> and <VAL_2>) in the Results draft below using the exact '
            f'values from the scientific table for row "{row_lbl}" (columns "{col1}" and "{col2}"). '
            f"Keep the author's wording, sentence structure, and non-numeric prose as unchanged as possible, and "
            f"leave no placeholders unfilled. Return only the revised paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{case['masked_draft']}\n"

    if arm == "table_span_mask_rule":
        audit = table_span_mask_audit(case, scigen_scorer)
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

    raise ValueError(f"Unknown arm: {arm}")


def build_sft_example(case: dict[str, Any], scigen_build, scigen_scorer) -> dict[str, Any]:
    prompt = make_arm_prompt(case, "direct_stale", scigen_build, scigen_scorer)
    return {
        "block": case["block"],
        "split": case["split"],
        "paper_id": case["paper_id"],
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": case["human_draft"]},
        ],
        "prompt_sha256": sha256_bytes(prompt.encode("utf8")),
        "target_sha256": sha256_bytes(case["human_draft"].encode("utf8")),
    }


def score_case_revision(case: dict[str, Any], revision: str, scigen_scorer) -> dict[str, Any]:
    base = scigen_scorer.score_revision(case, revision)
    any_placeholder = int(bool(ANY_PLACEHOLDER_RE.search(revision)))
    clean_strict = int(base["target_recovered"] == 2 and base["stale_retained"] == 0 and any_placeholder == 0)

    bg_items = extract_background_numbers(case, scigen_scorer)
    _, rev_decs = scigen_scorer.extract_numbers(revision)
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


def run_verify_freeze_lineage_gate(study_dir: Path, lineage_path: Path, verify_freeze_mod) -> str:
    """Verify lineage via both verify_freeze.verify_lineage and `verify_freeze.py --lineage-only`."""
    verify_freeze_mod.verify_lineage(lineage_path)
    proc = subprocess.run(
        [sys.executable, str(study_dir / "verify_freeze.py"), "--lineage-only", str(lineage_path)],
        cwd=study_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or "PASS lineage" not in proc.stdout:
        raise RuntimeError(f"verify_freeze.py --lineage-only failed:\n{proc.stdout}\n{proc.stderr}")
    return proc.stdout.strip()


def load_and_verify_splits(
    study_dir: Path,
    cases_path: Path,
    lineage_path: Path,
    existing_cases_path: Path,
    verify_freeze_mod,
) -> tuple[dict[str, list[dict[str, Any]]], str]:
    if not cases_path.is_file():
        raise FileNotFoundError(
            f"Missing scigen_sft_cases.json at {cases_path}. Pass --study-dir or --cases explicitly."
        )
    if not lineage_path.is_file():
        raise FileNotFoundError(
            f"Missing scigen_sft_lineage.tsv at {lineage_path}. Pass --study-dir or --lineage explicitly."
        )
    lineage_stdout = run_verify_freeze_lineage_gate(study_dir, lineage_path, verify_freeze_mod)

    cases = json.loads(cases_path.read_text(encoding="utf8"))
    existing = json.loads(existing_cases_path.read_text(encoding="utf8"))
    ex_papers = {re.sub(r"v\d+$", "", str(c["paper_id"])).lower() for c in existing}
    ex_sources = {str(c["source_id"]) for c in existing}
    sft_papers = {re.sub(r"v\d+$", "", str(c["paper_id"])).lower() for c in cases}
    sft_sources = {str(c["source_id"]) for c in cases}
    if sft_papers & ex_papers:
        raise ValueError(f"Paper overlap with external_prose: {sorted(sft_papers & ex_papers)[:5]}")
    if sft_sources & ex_sources:
        raise ValueError(f"Source overlap with external_prose: {sorted(sft_sources & ex_sources)[:5]}")

    by_split: dict[str, list[dict[str, Any]]] = {"train_dev": [], "calibration_val": [], "sealed_heldout": []}
    for c in cases:
        by_split[c["split"]].append(c)
    if len(by_split["train_dev"]) != 112 or len(by_split["calibration_val"]) != 20 or len(by_split["sealed_heldout"]) != 44:
        counts = {k: len(v) for k, v in by_split.items()}
        raise ValueError(f"Expected 112/20/44 disjoint splits, got {counts}")
    return by_split, lineage_stdout


def exact_signflip_p(int_diffs: list[int]) -> float:
    dist = {0: 1}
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
        "arm_a": arm_a,
        "arm_b": arm_b,
        "metric": metric,
        "n_blocks": len(diff),
        f"{arm_a}_mean": float(va.mean() * scale) if len(va) else 0.0,
        f"{arm_b}_mean": float(vb.mean() * scale) if len(vb) else 0.0,
        "difference": avg,
        "paired_t95": ci,
        "block_bootstrap95": boot,
        "block_t_p": tp,
        "exact_signflip_p": flip_p,
    }


def summarize_arm_scores(scores: list[dict[str, Any]]) -> dict[str, Any]:
    bg_kept = sum(s["bg_kept_count"] for s in scores)
    bg_total = sum(s["bg_total_count"] for s in scores)
    bg_block_vals = [float(s["bg_kept_pct"]) for s in scores if s["bg_kept_pct"] is not None]
    return {
        "n_cases": len(scores),
        "target_recovered_pct": float(np.mean([s["target_recovered"] * 50.0 for s in scores])),
        "target_recovered_count": int(sum(s["target_recovered"] for s in scores)),
        "stale_retained_pct": float(np.mean([s["stale_retained"] * 50.0 for s in scores])),
        "stale_retained_count": int(sum(s["stale_retained"] for s in scores)),
        "clean_both_recovered_pct": float(np.mean([s["clean_both_recovered"] * 100.0 for s in scores])),
        "clean_both_recovered_count": int(sum(s["clean_both_recovered"] for s in scores)),
        "placeholder_leftover_count": int(sum(s["placeholder_leftover"] for s in scores)),
        "order_preserved_count": int(sum(s["order_preserved"] for s in scores)),
        "masked_rouge_l": float(np.mean([s["masked_rouge_l"] for s in scores])),
        "masked_token_f1": float(np.mean([s["masked_token_f1"] for s in scores])),
        "bg_kept_count": int(bg_kept),
        "bg_total_count": int(bg_total),
        "bg_kept_pct": (100.0 * bg_kept / bg_total) if bg_total else 0.0,
        "bg_block_mean_pct": float(np.mean(bg_block_vals)) if bg_block_vals else 0.0,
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
        "mean": mean,
        "sd": sd,
        "ci95": ci,
        "min": float(arr.min()) if n else 0.0,
        "max": float(arr.max()) if n else 0.0,
        "per_seed": [float(v) for v in arr.tolist()],
    }


def aggregate_multiseed_model_results(seed_bundles: dict[int, dict[str, Any]]) -> dict[str, Any]:
    """Compute across-seed mean/SD/95% CI and seed-averaged block-level paired tests."""
    ordered_seeds = sorted(seed_bundles)
    metric_keys = (
        "target_recovered_pct",
        "stale_retained_pct",
        "clean_both_recovered_pct",
        "masked_rouge_l",
        "masked_token_f1",
        "bg_kept_pct",
        "bg_block_mean_pct",
    )
    across_seeds_arms: dict[str, dict[str, Any]] = {}
    for arm in EVAL_ARMS:
        across_seeds_arms[arm] = {
            mk: aggregate_across_seeds([seed_bundles[s]["arm_summary"][arm][mk] for s in ordered_seeds])
            for mk in metric_keys
        }

    # Build seed-averaged block-level score matrix for paired block tests over the 44 held-out papers
    avg_by_arm_block: dict[str, dict[str, dict[str, float | None]]] = {arm: {} for arm in EVAL_ARMS}
    block_metrics = ("target_recovered", "stale_retained", "clean_both_recovered", "masked_rouge_l", "bg_kept_pct")
    for arm in EVAL_ARMS:
        blocks = sorted({r["block"] for s in ordered_seeds for r in seed_bundles[s]["eval_records"][arm]})
        for blk in blocks:
            row_avg: dict[str, float | None] = {}
            for bm in block_metrics:
                vals = [
                    r["score"][bm]
                    for s in ordered_seeds
                    for r in seed_bundles[s]["eval_records"][arm]
                    if r["block"] == blk and r["score"][bm] is not None
                ]
                row_avg[bm] = float(np.mean(vals)) if vals else None
            avg_by_arm_block[arm][blk] = row_avg

    contrast_pairs = (
        ("bf16_lora_editor", "direct_stale"),
        ("bf16_lora_editor", "table_span_mask_rule"),
        ("bf16_lora_editor", "oracle_mask_then_revise"),
        ("table_span_mask_rule", "direct_stale"),
        ("oracle_mask_then_revise", "direct_stale"),
    )
    seed_averaged_block_tests: dict[str, Any] = {}
    for a, b in contrast_pairs:
        tag = f"{a}__vs__{b}"
        seed_averaged_block_tests[f"{tag}__target_recovered_pp"] = paired_contrast(
            avg_by_arm_block, a, b, "target_recovered", 50.0, False
        )
        seed_averaged_block_tests[f"{tag}__stale_retained_pp"] = paired_contrast(
            avg_by_arm_block, a, b, "stale_retained", 50.0, False
        )
        seed_averaged_block_tests[f"{tag}__clean_both_pp"] = paired_contrast(
            avg_by_arm_block, a, b, "clean_both_recovered", 100.0, False
        )
        seed_averaged_block_tests[f"{tag}__masked_rouge_l"] = paired_contrast(
            avg_by_arm_block, a, b, "masked_rouge_l", 1.0, False
        )
        seed_averaged_block_tests[f"{tag}__bg_kept_pct"] = paired_contrast(
            avg_by_arm_block, a, b, "bg_kept_pct", 1.0, False
        )

    return {
        "seeds": ordered_seeds,
        "across_seed_arm_stats": across_seeds_arms,
        "seed_averaged_paired_block_tests": seed_averaged_block_tests,
    }


def format_chat_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def encode_completion_only_example(
    tokenizer,
    case: dict[str, Any],
    max_length: int,
    scigen_build,
    scigen_scorer,
) -> dict[str, list[int]]:
    prompt_text = format_chat_prompt(tokenizer, make_arm_prompt(case, "direct_stale", scigen_build, scigen_scorer))
    eos = tokenizer.eos_token or ""
    target_text = case["human_draft"].strip() + eos
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    target_ids = tokenizer(target_text, add_special_tokens=False)["input_ids"]

    input_ids = (prompt_ids + target_ids)[:max_length]
    prompt_len = min(len(prompt_ids), len(input_ids))
    labels = [-100] * prompt_len + input_ids[prompt_len:]
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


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
    if tokenizer.pad_token_id is None and pad_id is not None:
        tokenizer.pad_token_id = pad_id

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

    results: list[tuple[str, int, int, str]] = []
    raw_eos = tokenizer.eos_token_id
    eos_set = set(raw_eos) if isinstance(raw_eos, (list, tuple)) else ({raw_eos} if raw_eos is not None else set())
    for idx in range(len(prompts)):
        gen_ids = output_ids[idx][padded_len:]
        gen_list = gen_ids.tolist()
        cut = next((pos + 1 for pos, tok in enumerate(gen_list) if tok in eos_set), None)
        if cut is not None:
            gen_ids = gen_ids[:cut]
        elif pad_id is not None:
            while len(gen_list) > 0 and gen_list[-1] == pad_id:
                gen_list.pop()
            gen_ids = gen_ids[: len(gen_list)]
        completion_tokens = int(gen_ids.shape[-1])
        text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        finish_reason = "length" if completion_tokens >= max_new_tokens else "stop"
        results.append((text, int(prompt_lens[idx]), completion_tokens, finish_reason))
    return results


def compute_mean_loss(model, encoded_rows: list[dict[str, list[int]]], torch_mod) -> float:
    device = next(model.parameters()).device
    losses: list[float] = []
    model.eval()
    with torch_mod.inference_mode():
        for row in encoded_rows:
            batch = {k: torch_mod.tensor([v], dtype=torch_mod.long, device=device) for k, v in row.items()}
            out = model(**batch)
            losses.append(float(out.loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else 0.0


def evaluate_arm_cases(
    model,
    tokenizer,
    torch_mod,
    cases: list[dict[str, Any]],
    arm: str,
    max_new_tokens: int,
    eval_batch_size: int,
    use_adapter: bool,
    scigen_build,
    scigen_scorer,
) -> list[dict[str, Any]]:
    model.eval()
    records: list[dict[str, Any]] = []
    ctx = model.disable_adapter() if (not use_adapter and hasattr(model, "disable_adapter")) else None
    if ctx is not None:
        ctx.__enter__()
    try:
        prompts = [make_arm_prompt(case, arm, scigen_build, scigen_scorer) for case in cases]
        for start in range(0, len(cases), eval_batch_size):
            chunk_cases = cases[start : start + eval_batch_size]
            chunk_prompts = prompts[start : start + eval_batch_size]
            t0 = time.perf_counter()
            outs = generate_greedy_batch(model, tokenizer, torch_mod, chunk_prompts, max_new_tokens)
            per_sec = round((time.perf_counter() - t0) / max(1, len(chunk_cases)), 4)
            for case, prompt, (text, in_toks, out_toks, finish) in zip(chunk_cases, chunk_prompts, outs, strict=True):
                sc = score_case_revision(case, text, scigen_scorer)
                records.append(
                    {
                        "block": case["block"],
                        "paper_id": case["paper_id"],
                        "arm": arm,
                        "use_adapter": use_adapter,
                        "prompt_sha256": sha256_bytes(prompt.encode("utf8")),
                        "revision_text": text,
                        "revision_sha256": sha256_bytes(text.encode("utf8")),
                        "prompt_tokens": in_toks,
                        "completion_tokens": out_toks,
                        "finish_reason": finish,
                        "elapsed_sec": per_sec,
                        "score": sc,
                    }
                )
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return records


def load_pinned_bf16_base(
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
    if getattr(base_model, "generation_config", None) is not None:
        base_model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(base_model.generation_config, attr):
                setattr(base_model.generation_config, attr, None)
    return base_model, tokenizer


def run_dry_run(
    args: argparse.Namespace,
    selected_models: list[str],
    seeds: list[int],
    scigen_build,
    scigen_scorer,
    verify_freeze_mod,
) -> dict[str, Any]:
    cases_path, lineage_path, existing_path = resolve_dataset_paths(args.study_dir, args.cases, args.lineage)
    splits, lineage_msg = load_and_verify_splits(
        args.study_dir.resolve(), cases_path, lineage_path, existing_path, verify_freeze_mod
    )

    for key in selected_models:
        spec = MODEL_SPECS[key]
        validate_pinned_revision(spec["model_id"], spec["revision"])

    rule_audit: dict[str, Any] = {}
    for split_name, items in splits.items():
        planted_caught = planted_total = bg_false = bg_total = 0
        for case in items:
            audit = table_span_mask_audit(case, scigen_scorer)
            planted_caught += audit["planted_stale_masked"]
            planted_total += audit["planted_stale_total"]
            bg_false += audit["bg_false_masked"]
            bg_total += audit["bg_total"]
            for arm in EVAL_ARMS:
                prompt = make_arm_prompt(case, arm, scigen_build, scigen_scorer)
                if not prompt.strip():
                    raise RuntimeError(f"Empty prompt for {case['block']}/{arm}")
        rule_audit[split_name] = {
            "n_cases": len(items),
            "planted_stale_caught": planted_caught,
            "planted_stale_total": planted_total,
            "planted_stale_catch_pct": round(100.0 * planted_caught / planted_total, 2) if planted_total else 0.0,
            "bg_false_masked": bg_false,
            "bg_total": bg_total,
            "bg_false_mask_pct": round(100.0 * bg_false / bg_total, 2) if bg_total else 0.0,
        }

    train_examples = [build_sft_example(c, scigen_build, scigen_scorer) for c in splits["train_dev"]]
    cal_examples = [build_sft_example(c, scigen_build, scigen_scorer) for c in splits["calibration_val"]]
    for case in splits["sealed_heldout"]:
        h_sc = score_case_revision(case, case["human_draft"], scigen_scorer)
        s_sc = score_case_revision(case, case["stale_draft"], scigen_scorer)
        m_sc = score_case_revision(case, case["masked_draft"], scigen_scorer)
        if h_sc["clean_both_recovered"] != 1 or s_sc["stale_retained"] != 2 or m_sc["placeholder_leftover"] != 1:
            raise RuntimeError(f"Reference scorer failed on held-out {case['block']}")

    total_est_min = sum(MODEL_SPECS[k]["est_minutes_per_seed_h100"] * len(seeds) for k in selected_models)
    vault_preview = ultra_drive_vault.configure_vault(vault_root=args.vault_root, create_dirs=False, apply_env=False)
    report = {
        "mode": "dry_run",
        "run_id": RUN_ID,
        "models": {k: {"model_id": MODEL_SPECS[k]["model_id"], "revision": MODEL_SPECS[k]["revision"]} for k in selected_models},
        "seeds": seeds,
        "lora_config": LORA_CONFIG,
        "dtype": "bfloat16",
        "epochs": int(args.epochs),
        "lr": float(args.lr),
        "cases_sha256": sha256_file(cases_path),
        "lineage_sha256": sha256_file(lineage_path),
        "lineage_gate": lineage_msg,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "sft_formatted_counts": {"train_dev": len(train_examples), "calibration_val": len(cal_examples)},
        "table_span_mask_audit": rule_audit,
        "eval_arms": list(EVAL_ARMS),
        "vault_preview": {
            "vault_root": vault_preview["vault_root"],
            "storage_tier": vault_preview["storage_tier"],
        },
        "budget_estimate": {
            "total_runs": len(selected_models) * len(seeds),
            "est_minutes_h100_80": round(total_est_min, 1),
            "est_cu_h100_80": round((total_est_min / 60.0) * H100_80GB_CU_PER_HR, 2),
        },
    }
    print(json.dumps(report, indent=2))
    return report


def run_multiseed_pipeline(
    args: argparse.Namespace,
    selected_models: list[str],
    seeds: list[int],
    scigen_build,
    scigen_scorer,
    verify_freeze_mod,
) -> dict[str, Any]:
    vault = ultra_drive_vault.configure_vault(
        vault_root=args.vault_root,
        try_mount=args.try_mount_drive,
        create_dirs=True,
        apply_env=True,
    )
    cases_path, lineage_path, existing_path = resolve_dataset_paths(args.study_dir, args.cases, args.lineage)
    splits, lineage_msg = load_and_verify_splits(
        args.study_dir.resolve(), cases_path, lineage_path, existing_path, verify_freeze_mod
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
        raise RuntimeError("CUDA GPU required for BF16 LoRA training; use --dry-run offline.")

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
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(vault["dirs"]["p2_lora"])
    ckpt_root = Path(vault["dirs"]["checkpoints"]) / "p2_lora"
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

    cases_sha = sha256_file(cases_path)
    lineage_sha = sha256_file(lineage_path)
    heldout = splits["sealed_heldout"]
    cal_first = splits["calibration_val"][0]
    all_model_bundles: dict[str, Any] = {}

    for model_key in selected_models:
        spec = MODEL_SPECS[model_key]
        model_id = spec["model_id"]
        revision = validate_pinned_revision(model_id, spec["revision"])
        eval_bs = int(args.eval_batch_size) if args.eval_batch_size is not None else int(spec["default_eval_batch_size"])
        model_out_dir = out_dir / model_key
        model_out_dir.mkdir(parents=True, exist_ok=True)

        # Deterministic base-model baseline records cached once per model_key
        base_arms_path = model_out_dir / "base_arms_eval_records.json"
        cached_base_arms: dict[str, list[dict[str, Any]]] | None = None
        if base_arms_path.is_file():
            loaded_base = json.loads(base_arms_path.read_text(encoding="utf8"))
            if loaded_base.get("revision") == revision and loaded_base.get("cases_sha256") == cases_sha:
                cached_base_arms = loaded_base["arm_records"]

        seed_bundles: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            seed_dir = model_out_dir / f"seed_{seed}"
            seed_results_path = seed_dir / "bf16_lora_4arm_results.json"
            seed_records_path = seed_dir / "bf16_lora_eval_records.json"
            if seed_results_path.is_file() and seed_records_path.is_file():
                existing_res = json.loads(seed_results_path.read_text(encoding="utf8"))
                if existing_res.get("revision") == revision and existing_res.get("cases_sha256") == cases_sha:
                    print(f"[p2-resume] {model_key} seed={seed} already complete.", flush=True)
                    seed_bundles[seed] = {
                        **existing_res,
                        "eval_records": json.loads(seed_records_path.read_text(encoding="utf8")),
                    }
                    continue

            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

            base_model, tokenizer = load_pinned_bf16_base(
                model_id, revision, args.attn_implementation, hf_token, torch, transformers
            )
            try:
                pos_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["human_draft"]
                neg_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["stale_draft"]
                (pos_out, _, _, _), (neg_out, _, _, _) = generate_greedy_batch(
                    base_model, tokenizer, torch, [pos_prompt, neg_prompt], int(args.max_new_tokens)
                )
                pos_sc = score_case_revision(cal_first, pos_out, scigen_scorer)
                neg_sc = score_case_revision(cal_first, neg_out, scigen_scorer)
                if pos_sc["clean_both_recovered"] != 1 or neg_sc["stale_retained"] != 2:
                    raise RuntimeError(f"Preflight controls failed for {model_key}/seed={seed}: pos={pos_sc}, neg={neg_sc}")

                if cached_base_arms is None:
                    cached_base_arms = {}
                    for base_arm in ("direct_stale", "table_span_mask_rule", "oracle_mask_then_revise"):
                        cached_base_arms[base_arm] = evaluate_arm_cases(
                            base_model,
                            tokenizer,
                            torch,
                            heldout,
                            base_arm,
                            int(args.max_new_tokens),
                            eval_bs,
                            False,
                            scigen_build,
                            scigen_scorer,
                        )
                    save_json(
                        base_arms_path,
                        {
                            "run_id": RUN_ID,
                            "model_key": model_key,
                            "model_id": model_id,
                            "revision": revision,
                            "cases_sha256": cases_sha,
                            "arm_records": cached_base_arms,
                        },
                    )

                base_model.config.use_cache = False
                if telemetry["vram_gb"] < 55.0:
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

                train_rows = [
                    encode_completion_only_example(tokenizer, c, int(args.max_seq_len), scigen_build, scigen_scorer)
                    for c in splits["train_dev"]
                ]
                cal_rows = [
                    encode_completion_only_example(tokenizer, c, int(args.max_seq_len), scigen_build, scigen_scorer)
                    for c in splits["calibration_val"]
                ]

                trainable_params = [p for p in model.parameters() if p.requires_grad]
                optimizer = torch.optim.AdamW(trainable_params, lr=float(args.lr), weight_decay=0.01)
                device = next(model.parameters()).device

                epoch_logs: list[dict[str, Any]] = []
                best_key: tuple[float, float, float, float] | None = None
                best_epoch = 0
                best_state: dict[str, Any] | None = None
                best_adapter_dir = ckpt_root / model_key / f"seed_{seed}" / "best_adapter"
                train_rng = random.Random(seed)

                for epoch in range(1, int(args.epochs) + 1):
                    model.train()
                    model.config.use_cache = False
                    order = list(range(len(train_rows)))
                    train_rng.shuffle(order)
                    optimizer.zero_grad(set_to_none=True)
                    running_losses: list[float] = []

                    for step_idx, row_idx in enumerate(order, 1):
                        row = train_rows[row_idx]
                        batch = {k: torch.tensor([v], dtype=torch.long, device=device) for k, v in row.items()}
                        out = model(**batch)
                        loss = out.loss / int(args.grad_accum)
                        loss.backward()
                        running_losses.append(float(out.loss.detach().cpu().item()))
                        if step_idx % int(args.grad_accum) == 0 or step_idx == len(order):
                            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                            optimizer.step()
                            optimizer.zero_grad(set_to_none=True)

                    val_loss = compute_mean_loss(model, cal_rows, torch)
                    model.config.use_cache = True
                    cal_records = evaluate_arm_cases(
                        model,
                        tokenizer,
                        torch,
                        splits["calibration_val"],
                        "bf16_lora_editor",
                        int(args.max_new_tokens),
                        eval_bs,
                        True,
                        scigen_build,
                        scigen_scorer,
                    )
                    cal_summary = summarize_arm_scores([r["score"] for r in cal_records])
                    sel_key = (
                        cal_summary["clean_both_recovered_pct"],
                        cal_summary["bg_kept_pct"],
                        -cal_summary["stale_retained_pct"],
                        -val_loss,
                    )
                    epoch_entry = {
                        "epoch": epoch,
                        "train_loss": float(np.mean(running_losses)),
                        "calibration_val_loss": val_loss,
                        "calibration_val_summary": cal_summary,
                    }
                    epoch_logs.append(epoch_entry)
                    print(
                        f"[p2/{model_key}/s{seed}] ep={epoch}/{args.epochs} "
                        f"tr={epoch_entry['train_loss']:.4f} val={val_loss:.4f} "
                        f"clean={cal_summary['clean_both_recovered_pct']:.1f}% "
                        f"stale={cal_summary['stale_retained_pct']:.1f}% bg={cal_summary['bg_kept_pct']:.1f}%",
                        flush=True,
                    )
                    if best_key is None or sel_key > best_key:
                        best_key = sel_key
                        best_epoch = epoch
                        best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
                        best_adapter_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(best_adapter_dir)

                del optimizer
                if best_state is None:
                    raise RuntimeError(f"No BF16 LoRA checkpoint selected on calibration_val for {model_key}/seed={seed}")
                set_peft_model_state_dict(model, best_state)
                if hasattr(model, "gradient_checkpointing_disable"):
                    model.gradient_checkpointing_disable()
                model.config.use_cache = True
                model.eval()

                lora_records = evaluate_arm_cases(
                    model,
                    tokenizer,
                    torch,
                    heldout,
                    "bf16_lora_editor",
                    int(args.max_new_tokens),
                    eval_bs,
                    True,
                    scigen_build,
                    scigen_scorer,
                )
                arm_records = {
                    "direct_stale": cached_base_arms["direct_stale"],
                    "table_span_mask_rule": cached_base_arms["table_span_mask_rule"],
                    "bf16_lora_editor": lora_records,
                    "oracle_mask_then_revise": cached_base_arms["oracle_mask_then_revise"],
                }
                arm_summaries = {arm: summarize_arm_scores([r["score"] for r in recs]) for arm, recs in arm_records.items()}
                by_arm_block = {arm: {r["block"]: r["score"] for r in recs} for arm, recs in arm_records.items()}

                contrast_pairs = (
                    ("bf16_lora_editor", "direct_stale"),
                    ("bf16_lora_editor", "table_span_mask_rule"),
                    ("bf16_lora_editor", "oracle_mask_then_revise"),
                    ("table_span_mask_rule", "direct_stale"),
                    ("oracle_mask_then_revise", "direct_stale"),
                )
                contrasts: dict[str, Any] = {}
                for a, b in contrast_pairs:
                    tag = f"{a}__vs__{b}"
                    contrasts[f"{tag}__target_recovered_pp"] = paired_contrast(by_arm_block, a, b, "target_recovered", 50.0, True)
                    contrasts[f"{tag}__stale_retained_pp"] = paired_contrast(by_arm_block, a, b, "stale_retained", 50.0, True)
                    contrasts[f"{tag}__clean_both_pp"] = paired_contrast(by_arm_block, a, b, "clean_both_recovered", 100.0, True)
                    contrasts[f"{tag}__masked_rouge_l"] = paired_contrast(by_arm_block, a, b, "masked_rouge_l", 1.0, False)
                    contrasts[f"{tag}__bg_kept_pct"] = paired_contrast(by_arm_block, a, b, "bg_kept_pct", 1.0, False)

                training_receipt = {
                    "run_id": RUN_ID,
                    "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                    "model_key": model_key,
                    "model_id": model_id,
                    "revision": revision,
                    "dtype": "bfloat16",
                    "cases_sha256": cases_sha,
                    "lineage_sha256": lineage_sha,
                    "lineage_gate": lineage_msg,
                    "lora_config": LORA_CONFIG,
                    "seed": seed,
                    "epochs": int(args.epochs),
                    "lr": float(args.lr),
                    "grad_accum": int(args.grad_accum),
                    "max_seq_len": int(args.max_seq_len),
                    "max_new_tokens": int(args.max_new_tokens),
                    "best_epoch_on_calibration_val": best_epoch,
                    "vault_adapter_relpath": best_adapter_dir.relative_to(Path(vault["vault_root"])).as_posix(),
                    "preflight_controls": {"positive_control": pos_sc, "negative_control": neg_sc},
                    "epoch_logs": epoch_logs,
                    "hardware": telemetry,
                }
                eval_bundle = {
                    "run_id": RUN_ID,
                    "model_key": model_key,
                    "model_id": model_id,
                    "revision": revision,
                    "seed": seed,
                    "best_epoch_on_calibration_val": best_epoch,
                    "n_sealed_heldout": len(heldout),
                    "cases_sha256": cases_sha,
                    "lineage_sha256": lineage_sha,
                    "hardware": telemetry,
                    "arm_summary": arm_summaries,
                    "contrasts": contrasts,
                }
                save_json(seed_dir / "bf16_lora_training_receipt.json", training_receipt)
                save_json(seed_records_path, arm_records)
                save_json(seed_results_path, eval_bundle)

                seed_bundles[seed] = {**eval_bundle, "eval_records": arm_records}

                if mlflow_mod is not None:
                    with mlflow_mod.start_run(run_name=f"p2-{model_key}-seed{seed}"):
                        mlflow_mod.log_params(
                            {
                                "model_key": model_key,
                                "model_id": model_id,
                                "revision": revision,
                                "seed": seed,
                                "lora_r": LORA_CONFIG["r"],
                                "lora_alpha": LORA_CONFIG["lora_alpha"],
                                "lora_dropout": LORA_CONFIG["lora_dropout"],
                                "epochs": int(args.epochs),
                                "lr": float(args.lr),
                                "best_epoch": best_epoch,
                                "gpu_name": telemetry["gpu_name"],
                            }
                        )
                        for arm, s in arm_summaries.items():
                            mlflow_mod.log_metrics(
                                {
                                    f"{arm}_target_recovered_pct": s["target_recovered_pct"],
                                    f"{arm}_stale_retained_pct": s["stale_retained_pct"],
                                    f"{arm}_clean_both_recovered_pct": s["clean_both_recovered_pct"],
                                    f"{arm}_bg_kept_pct": s["bg_kept_pct"],
                                    f"{arm}_masked_rouge_l": s["masked_rouge_l"],
                                }
                            )
            finally:
                del base_model, tokenizer
                if "model" in locals():
                    del model
                gc.collect()
                torch.cuda.empty_cache()

        multiseed_agg = aggregate_multiseed_model_results(seed_bundles)
        model_summary = {
            "run_id": RUN_ID,
            "model_key": model_key,
            "model_id": model_id,
            "revision": revision,
            "lora_config": LORA_CONFIG,
            "cases_sha256": cases_sha,
            "lineage_sha256": lineage_sha,
            "hardware": telemetry,
            "per_seed_summaries": {str(s): seed_bundles[s]["arm_summary"] for s in sorted(seed_bundles)},
            "multiseed_aggregation": multiseed_agg,
        }
        save_json(model_out_dir / "multiseed_summary.json", model_summary)
        all_model_bundles[model_key] = model_summary

    master = {
        "run_id": RUN_ID,
        "vault_storage_tier": vault["storage_tier"],
        "lora_config": LORA_CONFIG,
        "seeds": seeds,
        "cases_sha256": cases_sha,
        "lineage_sha256": lineage_sha,
        "hardware": telemetry,
        "models": all_model_bundles,
    }
    master_path = out_dir / "ultra_p2_multiseed_master.json"
    save_json(master_path, master)
    print(f"Saved Pillar 2 multi-seed BF16 LoRA summary to {master_path}", flush=True)
    return master


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["all"], help="Models to train: all, qwen2.5-7b, qwen2.5-14b.")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR, help="Path to pilot/study directory.")
    parser.add_argument("--cases", type=Path, default=None, help="Optional override for scigen_sft_cases.json.")
    parser.add_argument("--lineage", type=Path, default=None, help="Optional override for scigen_sft_lineage.tsv.")
    parser.add_argument("--vault-root", type=Path, default=None, help="Explicit vault root override.")
    parser.add_argument("--try-mount-drive", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--attn-implementation", type=str, default=DEFAULT_ATTN_IMPL)
    parser.add_argument("--dry-run", action="store_true", help="Verify disjoint splits, lineage gate, and prompts offline.")
    parser.add_argument("--mlflow", action="store_true")
    parser.add_argument("--mlflow-experiment", type=str, default="paper1-ultra-h100-p2-bf16-lora")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = resolve_selected_models(args.models)
    seeds = [int(s) for s in args.seeds]
    scigen_build, scigen_scorer, verify_freeze_mod = load_support_modules(args.study_dir)
    if args.dry_run:
        run_dry_run(args, selected, seeds, scigen_build, scigen_scorer, verify_freeze_mod)
        return
    run_multiseed_pipeline(args, selected, seeds, scigen_build, scigen_scorer, verify_freeze_mod)


if __name__ == "__main__":
    main()
