"""Colab A100/L4 QLoRA context-editor training and 4-arm SciGen evaluation harness."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import re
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
UPGRADE = HERE.parent
STUDY = UPGRADE.parent
EXT_PROSE_DIR = UPGRADE / "external_prose"
CASES_PATH = HERE / "scigen_sft_cases.json"
LINEAGE_PATH = HERE / "scigen_sft_lineage.tsv"
EXISTING_CASES_PATH = EXT_PROSE_DIR / "cases.json"
DEFAULT_OUT_DIR = HERE / "outputs_qlora"

RUN_ID = "colab-scigen-qlora-v6-20261204"
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ANY_PLACEHOLDER_RE = re.compile(r"<VAL_\d+>")

LORA_CONFIG = {
    "r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
}
DEFAULT_SEED = 42
DEFAULT_EPOCHS = 3
DEFAULT_LR = 2e-4
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_GRAD_ACCUM = 8
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261204

EVAL_ARMS = (
    "direct_stale",
    "table_span_mask_rule",
    "qlora_context_editor",
    "oracle_mask_then_revise",
)

A100_80GB_CU_PER_HR = 11.8
L4_24GB_CU_PER_HR = 1.9


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_support_modules():
    for p in (str(STUDY), str(EXT_PROSE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    scigen_build = _load_module("scigen_build_qlora", EXT_PROSE_DIR / "build.py")
    scigen_scorer = _load_module("scigen_scorer_qlora", EXT_PROSE_DIR / "scorer.py")
    verify_freeze_mod = _load_module("verify_freeze_qlora", STUDY / "verify_freeze.py")
    return scigen_build, scigen_scorer, verify_freeze_mod


_SCIGEN_BUILD, _SCIGEN_SCORER, _VERIFY_FREEZE = load_support_modules()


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


def compute_row_decimal_sets(case: dict[str, Any]) -> tuple[set[Decimal], set[Decimal]]:
    target_idx = int(case["target_row_index"])
    target_row_decs: set[Decimal] = set()
    other_row_decs: set[Decimal] = set()
    for row_idx, row in enumerate(case["rows"]):
        for cell in row:
            _, decs = _SCIGEN_SCORER.extract_numbers(str(cell))
            if row_idx == target_idx:
                target_row_decs |= decs
            else:
                other_row_decs |= decs
    return target_row_decs, other_row_decs


def extract_background_numbers(case: dict[str, Any]) -> list[tuple[int, int, str, Decimal]]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[tuple[int, int, str, Decimal]] = []
    for match in _SCIGEN_SCORER.NUMBER_RE.finditer(case["human_draft"]):
        if (match.start() < s0[1] and match.end() > s0[0]) or (match.start() < s1[1] and match.end() > s1[0]):
            continue
        dec = _SCIGEN_SCORER._to_decimal(match.group(0))
        if dec is not None:
            out.append((match.start(), match.end(), match.group(0).replace("−", "-"), dec))
    return out


def table_span_mask_audit(case: dict[str, Any]) -> dict[str, Any]:
    """Deterministically mask draft numbers in (other_row_decs - target_row_decs) with <VAL_i>."""
    target_row_decs, other_row_decs = compute_row_decimal_sets(case)
    mask_decs = other_row_decs - target_row_decs
    draft = case["stale_draft"]

    parts: list[str] = []
    masked_spans: list[dict[str, Any]] = []
    cursor = 0
    val_index = 0
    for match in _SCIGEN_SCORER.NUMBER_RE.finditer(draft):
        dec = _SCIGEN_SCORER._to_decimal(match.group(0))
        if dec is not None and dec in mask_decs:
            val_index += 1
            token = f"<VAL_{val_index}>"
            parts.append(draft[cursor : match.start()])
            parts.append(token)
            cursor = match.end()
            masked_spans.append({
                "token": token,
                "start": match.start(),
                "end": match.end(),
                "original": match.group(0),
                "decimal": str(dec),
            })
    parts.append(draft[cursor:])
    masked_draft = "".join(parts)

    masked_dec_counter = Counter(Decimal(s["decimal"]) for s in masked_spans)
    stale_decs = [Decimal(v) for v in case["stale_values"]]
    planted_stale_masked = sum(1 for d in stale_decs if masked_dec_counter[d] > 0)

    bg_items = extract_background_numbers(case)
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


def table_span_mask(case: dict[str, Any]) -> str:
    """Return stale_draft with all (other_row_decs - target_row_decs) numbers replaced by <VAL_i>."""
    return table_span_mask_audit(case)["masked_draft"]


def make_arm_prompt(case: dict[str, Any], arm: str) -> str:
    table_txt = _SCIGEN_BUILD.format_table(case["headers"], case["rows"])
    row_lbl = case["target_row_label"]
    col1, col2 = case["target_col_names"]
    caption = case["caption"]

    if arm in ("direct_stale", "qlora_context_editor"):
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

    raise ValueError(f"Unknown arm: {arm}")


def build_sft_example(case: dict[str, Any]) -> dict[str, Any]:
    prompt = make_arm_prompt(case, "direct_stale")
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


def score_case_revision(case: dict[str, Any], revision: str) -> dict[str, Any]:
    base = _SCIGEN_SCORER.score_revision(case, revision)
    any_placeholder = int(bool(ANY_PLACEHOLDER_RE.search(revision)))
    clean_strict = int(base["target_recovered"] == 2 and base["stale_retained"] == 0 and any_placeholder == 0)

    bg_items = extract_background_numbers(case)
    _, rev_decs = _SCIGEN_SCORER.extract_numbers(revision)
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


def load_and_verify_splits(cases_path: Path = CASES_PATH, lineage_path: Path = LINEAGE_PATH) -> dict[str, list[dict[str, Any]]]:
    _VERIFY_FREEZE.verify_lineage(lineage_path)
    cases = json.loads(cases_path.read_text(encoding="utf8"))
    existing = json.loads(EXISTING_CASES_PATH.read_text(encoding="utf8"))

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
    if len(by_split["sealed_heldout"]) < 40:
        raise ValueError(f"Expected >= 40 sealed_heldout articles, got {len(by_split['sealed_heldout'])}")
    return by_split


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


def run_dry_run(args: argparse.Namespace) -> dict[str, Any]:
    revision = validate_pinned_revision(args.model_id, args.revision)
    splits = load_and_verify_splits(args.cases, args.lineage)

    rule_audit: dict[str, Any] = {}
    for split_name, items in splits.items():
        planted_caught = 0
        planted_total = 0
        bg_false = 0
        bg_total = 0
        for case in items:
            audit = table_span_mask_audit(case)
            planted_caught += audit["planted_stale_masked"]
            planted_total += audit["planted_stale_total"]
            bg_false += audit["bg_false_masked"]
            bg_total += audit["bg_total"]
            for arm in EVAL_ARMS:
                prompt = make_arm_prompt(case, arm)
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

    train_examples = [build_sft_example(c) for c in splits["train_dev"]]
    cal_examples = [build_sft_example(c) for c in splits["calibration_val"]]
    for case in splits["sealed_heldout"]:
        h_sc = score_case_revision(case, case["human_draft"])
        s_sc = score_case_revision(case, case["stale_draft"])
        m_sc = score_case_revision(case, case["masked_draft"])
        if h_sc["clean_both_recovered"] != 1 or s_sc["stale_retained"] != 2 or m_sc["placeholder_leftover"] != 1:
            raise RuntimeError(f"Reference scorer failed on held-out {case['block']}")

    est_a100_min = 9.0
    est_l4_min = 24.0
    report = {
        "mode": "dry_run",
        "run_id": RUN_ID,
        "model_id": args.model_id,
        "revision": revision,
        "cases_sha256": sha256_file(args.cases),
        "lineage_sha256": sha256_file(args.lineage),
        "lora_config": LORA_CONFIG,
        "seed": args.seed,
        "epochs": args.epochs,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "sft_formatted_counts": {"train_dev": len(train_examples), "calibration_val": len(cal_examples)},
        "table_span_mask_audit": rule_audit,
        "eval_arms": list(EVAL_ARMS),
        "budget_estimate": {
            "est_minutes_a100_80": est_a100_min,
            "est_cu_a100_80": round((est_a100_min / 60.0) * A100_80GB_CU_PER_HR, 2),
            "est_minutes_l4": est_l4_min,
            "est_cu_l4": round((est_l4_min / 60.0) * L4_24GB_CU_PER_HR, 2),
        },
    }
    print(json.dumps(report, indent=2))
    return report


def format_chat_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def encode_completion_only_example(tokenizer, case: dict[str, Any], max_length: int) -> dict[str, list[int]]:
    prompt_text = format_chat_prompt(tokenizer, make_arm_prompt(case, "direct_stale"))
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


def generate_greedy(model, tokenizer, torch_mod, prompt: str, max_new_tokens: int) -> tuple[str, int, int, str]:
    formatted = format_chat_prompt(tokenizer, prompt)
    inputs = tokenizer(formatted, return_tensors="pt")
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_tokens = int(inputs["input_ids"].shape[-1])
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    with torch_mod.inference_mode():
        output_ids = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=max_new_tokens,
            pad_token_id=pad_id,
            use_cache=True,
        )
    gen_ids = output_ids[0][prompt_tokens:]
    completion_tokens = int(gen_ids.shape[-1])
    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    finish_reason = "length" if completion_tokens >= max_new_tokens else "stop"
    return text, prompt_tokens, completion_tokens, finish_reason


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
    use_adapter: bool,
) -> list[dict[str, Any]]:
    model.eval()
    records: list[dict[str, Any]] = []
    ctx = model.disable_adapter() if (not use_adapter and hasattr(model, "disable_adapter")) else None
    if ctx is not None:
        ctx.__enter__()
    try:
        for case in cases:
            prompt = make_arm_prompt(case, arm)
            t0 = time.perf_counter()
            text, in_toks, out_toks, finish = generate_greedy(model, tokenizer, torch_mod, prompt, max_new_tokens)
            elapsed = round(time.perf_counter() - t0, 4)
            sc = score_case_revision(case, text)
            records.append({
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
                "elapsed_sec": elapsed,
                "score": sc,
            })
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)
    return records


def run_qlora_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    import transformers
    from peft import (
        LoraConfig,
        get_peft_model,
        get_peft_model_state_dict,
        prepare_model_for_kbit_training,
        set_peft_model_state_dict,
    )

    revision = validate_pinned_revision(args.model_id, args.revision)
    splits = load_and_verify_splits(args.cases, args.lineage)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for QLoRA training; use --dry-run offline.")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    props = torch.cuda.get_device_properties(0)
    telemetry = {
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_count": int(torch.cuda.device_count()),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_version": torch.version.cuda,
    }
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    mlflow_mod = None
    if args.mlflow:
        try:
            import mlflow as mlflow_mod  # type: ignore[no-redef]
            mlflow_mod.set_experiment(args.mlflow_experiment)
        except ImportError:
            print("[warn] mlflow not installed; continuing without MLflow logging.", flush=True)
            mlflow_mod = None

    tokenizer = transformers.AutoTokenizer.from_pretrained(
        args.model_id,
        revision=revision,
        token=hf_token,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    bnb_cfg = transformers.BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    base_model = transformers.AutoModelForCausalLM.from_pretrained(
        args.model_id,
        revision=revision,
        quantization_config=bnb_cfg,
        device_map="auto",
        token=hf_token,
    )
    if getattr(base_model, "generation_config", None) is not None:
        base_model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(base_model.generation_config, attr):
                setattr(base_model.generation_config, attr, None)

    cal_first = splits["calibration_val"][0]
    pos_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["human_draft"]
    neg_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + cal_first["stale_draft"]
    pos_out, _, _, _ = generate_greedy(base_model, tokenizer, torch, pos_prompt, args.max_new_tokens)
    neg_out, _, _, _ = generate_greedy(base_model, tokenizer, torch, neg_prompt, args.max_new_tokens)
    pos_sc = score_case_revision(cal_first, pos_out)
    neg_sc = score_case_revision(cal_first, neg_out)
    if pos_sc["clean_both_recovered"] != 1 or neg_sc["stale_retained"] != 2:
        raise RuntimeError(f"QLoRA preflight controls failed: pos={pos_sc}, neg={neg_sc}")

    base_model.config.use_cache = False
    base_model = prepare_model_for_kbit_training(base_model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
        task_type=LORA_CONFIG["task_type"],
        target_modules=list(LORA_CONFIG["target_modules"]),
    )
    model = get_peft_model(base_model, lora_cfg)

    train_rows = [encode_completion_only_example(tokenizer, c, args.max_seq_len) for c in splits["train_dev"]]
    cal_rows = [encode_completion_only_example(tokenizer, c, args.max_seq_len) for c in splits["calibration_val"]]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    device = next(model.parameters()).device

    epoch_logs: list[dict[str, Any]] = []
    best_key: tuple[float, float, float, float] | None = None
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    best_adapter_dir = out_dir / "best_adapter"
    train_rng = random.Random(args.seed)

    for epoch in range(1, args.epochs + 1):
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
            loss = out.loss / args.grad_accum
            loss.backward()
            running_losses.append(float(out.loss.detach().cpu().item()))
            if step_idx % args.grad_accum == 0 or step_idx == len(order):
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        val_loss = compute_mean_loss(model, cal_rows, torch)
        model.config.use_cache = True
        cal_records = evaluate_arm_cases(
            model, tokenizer, torch, splits["calibration_val"], "qlora_context_editor", args.max_new_tokens, True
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
            f"[qlora] epoch={epoch}/{args.epochs} train_loss={epoch_entry['train_loss']:.4f} "
            f"cal_loss={val_loss:.4f} cal_clean={cal_summary['clean_both_recovered_pct']:.1f}% "
            f"cal_stale={cal_summary['stale_retained_pct']:.1f}% cal_bg={cal_summary['bg_kept_pct']:.1f}%",
            flush=True,
        )
        if best_key is None or sel_key > best_key:
            best_key = sel_key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in get_peft_model_state_dict(model).items()}
            best_adapter_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(best_adapter_dir)

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()

    if best_state is None:
        raise RuntimeError("No QLoRA checkpoint selected on calibration_val")
    set_peft_model_state_dict(model, best_state)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()

    heldout = splits["sealed_heldout"]
    arm_records: dict[str, list[dict[str, Any]]] = {}
    arm_configs = (
        ("direct_stale", False),
        ("table_span_mask_rule", False),
        ("qlora_context_editor", True),
        ("oracle_mask_then_revise", False),
    )
    for arm, use_adapter in arm_configs:
        recs = evaluate_arm_cases(model, tokenizer, torch, heldout, arm, args.max_new_tokens, use_adapter)
        arm_records[arm] = recs
        summary = summarize_arm_scores([r["score"] for r in recs])
        print(
            f"[eval/{arm:23s}] rec={summary['target_recovered_pct']:.1f}% "
            f"stale={summary['stale_retained_pct']:.1f}% clean={summary['clean_both_recovered_pct']:.1f}% "
            f"bg={summary['bg_kept_pct']:.1f}% rL={summary['masked_rouge_l']:.3f}",
            flush=True,
        )

    arm_summaries = {arm: summarize_arm_scores([r["score"] for r in recs]) for arm, recs in arm_records.items()}
    by_arm_block = {arm: {r["block"]: r["score"] for r in recs} for arm, recs in arm_records.items()}

    contrast_pairs = (
        ("qlora_context_editor", "direct_stale"),
        ("qlora_context_editor", "table_span_mask_rule"),
        ("qlora_context_editor", "oracle_mask_then_revise"),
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
        "model_id": args.model_id,
        "revision": revision,
        "cases_sha256": sha256_file(args.cases),
        "lineage_sha256": sha256_file(args.lineage),
        "lora_config": LORA_CONFIG,
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "grad_accum": args.grad_accum,
        "max_seq_len": args.max_seq_len,
        "max_new_tokens": args.max_new_tokens,
        "best_epoch_on_calibration_val": best_epoch,
        "preflight_controls": {"positive_control": pos_sc, "negative_control": neg_sc},
        "epoch_logs": epoch_logs,
        "hardware": telemetry,
    }
    eval_bundle = {
        "run_id": RUN_ID,
        "model_id": args.model_id,
        "revision": revision,
        "best_epoch_on_calibration_val": best_epoch,
        "n_sealed_heldout": len(heldout),
        "cases_sha256": sha256_file(args.cases),
        "lineage_sha256": sha256_file(args.lineage),
        "hardware": telemetry,
        "arm_summary": arm_summaries,
        "contrasts": contrasts,
    }

    save_json(out_dir / "qlora_training_receipt.json", training_receipt)
    save_json(out_dir / "qlora_eval_records.json", arm_records)
    save_json(out_dir / "qlora_4arm_results.json", eval_bundle)

    if mlflow_mod is not None:
        with mlflow_mod.start_run(run_name="scigen-qlora-4arm"):
            mlflow_mod.log_params({
                "model_id": args.model_id,
                "revision": revision,
                "lora_r": LORA_CONFIG["r"],
                "lora_alpha": LORA_CONFIG["lora_alpha"],
                "lora_dropout": LORA_CONFIG["lora_dropout"],
                "seed": args.seed,
                "epochs": args.epochs,
                "best_epoch": best_epoch,
                "gpu_name": telemetry["gpu_name"],
            })
            for arm, s in arm_summaries.items():
                mlflow_mod.log_metrics({
                    f"{arm}_target_recovered_pct": s["target_recovered_pct"],
                    f"{arm}_stale_retained_pct": s["stale_retained_pct"],
                    f"{arm}_clean_both_pct": s["clean_both_recovered_pct"],
                    f"{arm}_bg_kept_pct": s["bg_kept_pct"],
                    f"{arm}_masked_rouge_l": s["masked_rouge_l"],
                })

    print(f"Saved 4-arm QLoRA results to {out_dir / 'qlora_4arm_results.json'}", flush=True)
    return eval_bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--revision", type=str, default=DEFAULT_REVISION)
    parser.add_argument("--cases", type=Path, default=CASES_PATH)
    parser.add_argument("--lineage", type=Path, default=LINEAGE_PATH)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--grad-accum", type=int, default=DEFAULT_GRAD_ACCUM)
    parser.add_argument("--max-seq-len", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--dry-run", action="store_true", help="Run CPU rule-check and dataset formatting verification offline.")
    parser.add_argument("--mlflow", action="store_true", help="Log parameters and metrics to MLflow when installed.")
    parser.add_argument("--mlflow-experiment", type=str, default="paper1-colab-scigen-qlora-v6")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.dry_run:
        run_dry_run(args)
        return
    run_qlora_pipeline(args)


if __name__ == "__main__":
    main()
