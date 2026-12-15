"""Google AI Ultra H100 (80GB HBM3) Pillar 1: Open-weight 3.8B-72.7B scaling ladder on 180 frozen prompts."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY_DIR = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import ultra_drive_vault  # noqa: E402

RUN_ID = "ultra-h100-p1-scaling-20261204"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_SEED = 42
DEFAULT_ATTN_IMPL = "sdpa"
H100_80GB_CU_PER_HR = 14.5

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "phi4-mini": {
        "model_id": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "params_b": 3.8,
        "quantization": "bf16",
        "vram_gb": 8.5,
        "default_batch_size": 8,
        "gated": False,
        "est_minutes_h100_80": 1.2,
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "params_b": 7.2,
        "quantization": "bf16",
        "vram_gb": 15.5,
        "default_batch_size": 8,
        "gated": False,
        "est_minutes_h100_80": 1.8,
    },
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "params_b": 7.6,
        "quantization": "bf16",
        "vram_gb": 16.0,
        "default_batch_size": 8,
        "gated": False,
        "est_minutes_h100_80": 1.8,
    },
    "qwen2.5-14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "params_b": 14.8,
        "quantization": "bf16",
        "vram_gb": 30.0,
        "default_batch_size": 8,
        "gated": False,
        "est_minutes_h100_80": 2.8,
    },
    "qwen2.5-32b": {
        "model_id": "Qwen/Qwen2.5-32B-Instruct",
        "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
        "params_b": 32.8,
        "quantization": "bf16",
        "vram_gb": 66.0,
        "default_batch_size": 4,
        "gated": False,
        "est_minutes_h100_80": 5.5,
    },
    "qwen2.5-72b-nf4": {
        "model_id": "Qwen/Qwen2.5-72B-Instruct",
        "revision": "495f39366efef23836d0cfae4fbe635880d2be31",
        "params_b": 72.7,
        "quantization": "nf4",
        "vram_gb": 41.0,
        "default_batch_size": 4,
        "gated": False,
        "est_minutes_h100_80": 9.5,
    },
}

MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "all": tuple(MODEL_SPECS),
    "h100-80": tuple(MODEL_SPECS),
    "bf16-only": tuple(k for k, v in MODEL_SPECS.items() if v["quantization"] == "bf16"),
    "qwen-ladder": ("qwen2.5-7b", "qwen2.5-14b", "qwen2.5-32b", "qwen2.5-72b-nf4"),
    "frontier-big": ("qwen2.5-32b", "qwen2.5-72b-nf4"),
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frontier_and_scigen(study_dir: Path):
    study_dir = study_dir.resolve()
    upgrade_dir = study_dir / "tmlr_upgrade"
    frontier_dir = upgrade_dir / "frontier_v2"
    ext_prose_dir = upgrade_dir / "external_prose"
    for p in (str(study_dir), str(study_dir / "study3b"), str(frontier_dir), str(ext_prose_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    fv2 = _load_module("ultra_p1_frontier_v2_mod", frontier_dir / "frontier_v2.py")
    scigen_scorer = _load_module("ultra_p1_scigen_scorer_mod", ext_prose_dir / "scorer.py")
    return fv2, scigen_scorer


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical_json(obj: object) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf8")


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
    if not requested:
        return list(MODEL_PRESETS["all"])
    resolved: list[str] = []
    for item in requested:
        if item in MODEL_PRESETS:
            for key in MODEL_PRESETS[item]:
                if key not in resolved:
                    resolved.append(key)
        elif item in MODEL_SPECS:
            if item not in resolved:
                resolved.append(item)
        else:
            valid = sorted([*MODEL_SPECS, *MODEL_PRESETS])
            raise ValueError(f"Unknown model or preset {item!r}; valid choices: {valid}")
    return resolved


def resolve_batch_size(model_key: str, override: int | None) -> int:
    if override is not None:
        if override < 1:
            raise ValueError(f"--batch-size must be >= 1, got {override}")
        return int(override)
    return int(MODEL_SPECS[model_key]["default_batch_size"])


def extract_background_numbers(case: dict[str, Any], scigen_scorer) -> list[tuple[str, Decimal]]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[tuple[str, Decimal]] = []
    for m in scigen_scorer.NUMBER_RE.finditer(case["human_draft"]):
        if (m.start() < s0[1] and m.end() > s0[0]) or (m.start() < s1[1] and m.end() > s1[0]):
            continue
        dec = scigen_scorer._to_decimal(m.group(0))
        if dec is not None:
            out.append((m.group(0).replace("−", "-"), dec))
    return out


def score_background_retention(case: dict[str, Any], revision: str, scigen_scorer) -> dict[str, Any]:
    bg = extract_background_numbers(case, scigen_scorer)
    _, rev_decs = scigen_scorer.extract_numbers(revision)
    kept = sum(1 for _, dec in bg if dec in rev_decs)
    total = len(bg)
    return {
        "bg_kept_count": kept,
        "bg_total_count": total,
        "bg_kept_pct": (100.0 * kept / total) if total > 0 else None,
    }


def summarize_model_outputs(
    model_key: str,
    texts_by_id: dict[str, str],
    jobs: list[dict[str, Any]],
    fv2,
    scigen_scorer,
    wave1: dict[str, Any],
    s3c: dict[str, Any],
    sg: dict[str, Any],
) -> dict[str, Any]:
    base = fv2.summarize_single_model(model_key, texts_by_id, jobs, wave1, s3c, sg)
    bg_by_arm: dict[str, dict[str, int]] = {
        "direct_stale": {"kept": 0, "total": 0},
        "mask_then_revise": {"kept": 0, "total": 0},
    }
    block_bg: dict[str, dict[str, float]] = {}
    for job in jobs:
        if job["study"] != "scigen":
            continue
        case = sg[job["block"]]
        bg = score_background_retention(case, texts_by_id[job["id"]], scigen_scorer)
        bg_by_arm[job["arm"]]["kept"] += bg["bg_kept_count"]
        bg_by_arm[job["arm"]]["total"] += bg["bg_total_count"]
        if bg["bg_total_count"] > 0:
            block_bg.setdefault(job["block"], {})[job["arm"]] = float(bg["bg_kept_pct"])

    bg_summary: dict[str, Any] = {}
    for arm, counts in bg_by_arm.items():
        tot = counts["total"]
        bg_summary[arm] = {
            "bg_kept_count": counts["kept"],
            "bg_total_count": tot,
            "bg_kept_pct": (100.0 * counts["kept"] / tot) if tot else 0.0,
        }
    paired_blocks = [
        vals["mask_then_revise"] - vals["direct_stale"]
        for vals in block_bg.values()
        if "mask_then_revise" in vals and "direct_stale" in vals
    ]
    bg_summary["n_blocks_with_bg"] = len(paired_blocks)
    bg_summary["mask_minus_stale_block_mean_pp"] = (
        sum(paired_blocks) / len(paired_blocks) if paired_blocks else 0.0
    )
    base["scigen_background_retention"] = bg_summary
    return base


def compute_h100_budget_estimate(
    selected_models: list[str],
    jobs: list[dict[str, Any]],
    batch_size_override: int | None = None,
) -> dict[str, Any]:
    total_prompt_bytes = sum(len(j["prompt"].encode("utf8")) for j in jobs)
    est_prompt_tokens = total_prompt_bytes // 4
    per_model: dict[str, Any] = {}
    total_min = 0.0
    for key in selected_models:
        spec = MODEL_SPECS[key]
        mins = float(spec["est_minutes_h100_80"])
        total_min += mins
        per_model[key] = {
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "params_b": spec["params_b"],
            "quantization": spec["quantization"],
            "vram_gb": spec["vram_gb"],
            "batch_size": resolve_batch_size(key, batch_size_override),
            "gated": spec["gated"],
            "est_minutes_h100_80": mins,
            "est_cu_h100_80": round((mins / 60.0) * H100_80GB_CU_PER_HR, 3),
        }
    return {
        "n_prompts_per_model": len(jobs),
        "by_study": dict(Counter(j["study"] for j in jobs)),
        "est_input_tokens_per_model": est_prompt_tokens,
        "selected_models": per_model,
        "total_est_minutes_h100_80": round(total_min, 1),
        "total_est_cu_h100_80": round((total_min / 60.0) * H100_80GB_CU_PER_HR, 2),
        "all_ungated": all(not MODEL_SPECS[k]["gated"] for k in selected_models),
    }


def collect_hardware_telemetry(torch_mod, transformers_mod) -> dict[str, Any]:
    if not torch_mod.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "cpu",
            "gpu_count": 0,
            "vram_gb": 0.0,
            "bf16_supported": False,
            "torch_version": getattr(torch_mod, "__version__", "unknown"),
            "transformers_version": getattr(transformers_mod, "__version__", "unknown"),
            "cuda_version": None,
        }
    props = torch_mod.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "gpu_name": torch_mod.cuda.get_device_name(0),
        "gpu_count": int(torch_mod.cuda.device_count()),
        "vram_gb": round(props.total_memory / (1024**3), 2),
        "bf16_supported": bool(torch_mod.cuda.is_bf16_supported()),
        "torch_version": getattr(torch_mod, "__version__", "unknown"),
        "transformers_version": getattr(transformers_mod, "__version__", "unknown"),
        "cuda_version": getattr(torch_mod.version, "cuda", None),
    }


def format_chat_prompt(tokenizer, prompt: str) -> str:
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
    return prompt


def generate_greedy_batch(
    model,
    tokenizer,
    torch_mod,
    prompts: list[str],
    max_new_tokens: int,
) -> list[tuple[str, int, int, str]]:
    """Run left-padded batched greedy decoding and return (text, prompt_toks, completion_toks, finish)."""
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


def run_pilot_controls(
    model,
    tokenizer,
    torch_mod,
    scigen_case: dict[str, Any],
    scigen_scorer,
) -> dict[str, Any]:
    pos_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + scigen_case["human_draft"]
    neg_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + scigen_case["stale_draft"]
    (pos_text, pos_in, pos_out, pos_fin), (neg_text, neg_in, neg_out, neg_fin) = generate_greedy_batch(
        model, tokenizer, torch_mod, [pos_prompt, neg_prompt], DEFAULT_MAX_NEW_TOKENS
    )

    pos_sc = scigen_scorer.score_revision(scigen_case, pos_text)
    neg_sc = scigen_scorer.score_revision(scigen_case, neg_text)
    if pos_sc["clean_both_recovered"] != 1 or pos_sc["masked_rouge_l"] < 0.90:
        raise RuntimeError(f"Positive control failed on {scigen_case['block']}: {pos_sc}")
    if neg_sc["stale_retained"] != 2 or neg_sc["target_recovered"] != 0:
        raise RuntimeError(f"Negative control failed on {scigen_case['block']}: {neg_sc}")
    return {
        "positive_control": {
            "status": "completed",
            "source_kind": "model",
            "outcome_class": "positive_control",
            "prompt_sha256": sha256_bytes(pos_prompt.encode("utf8")),
            "revision_sha256": sha256_bytes(pos_text.encode("utf8")),
            "prompt_tokens": pos_in,
            "completion_tokens": pos_out,
            "finish_reason": pos_fin,
            "score": pos_sc,
        },
        "negative_control": {
            "status": "completed",
            "source_kind": "model",
            "outcome_class": "negative_control",
            "prompt_sha256": sha256_bytes(neg_prompt.encode("utf8")),
            "revision_sha256": sha256_bytes(neg_text.encode("utf8")),
            "prompt_tokens": neg_in,
            "completion_tokens": neg_out,
            "finish_reason": neg_fin,
            "score": neg_sc,
        },
    }


def load_pinned_model(
    model_id: str,
    revision: str,
    quantization: str,
    attn_implementation: str,
    token: str | None,
    torch_mod,
    transformers_mod,
):
    pinned = validate_pinned_revision(model_id, revision)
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
            attn_implementation=attn_implementation,
            device_map="auto",
            token=token,
        )
    elif quantization == "bf16":
        model = transformers_mod.AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=pinned,
            torch_dtype=torch_mod.bfloat16,
            attn_implementation=attn_implementation,
            device_map="auto",
            token=token,
        )
    else:
        raise ValueError(f"Unsupported quantization mode: {quantization!r}")

    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    return model, tokenizer


def run_dry_run(
    args: argparse.Namespace,
    selected_models: list[str],
    fv2,
    scigen_scorer,
) -> dict[str, Any]:
    lock = fv2.verify_lock()
    jobs = fv2.read(fv2.INPUT)
    wave1, s3c, sg = fv2.load_all_cases()
    if len(jobs) != 180 or len({j["id"] for j in jobs}) != 180:
        raise ValueError(f"Expected 180 unique frozen prompts, got {len(jobs)}")
    for job in jobs:
        actual_sha = sha256_bytes(job["prompt"].encode("utf8"))
        if actual_sha != job["prompt_sha256"]:
            raise ValueError(f"Prompt SHA-256 mismatch on {job['id']}")
    for key in selected_models:
        spec = MODEL_SPECS[key]
        validate_pinned_revision(spec["model_id"], spec["revision"])
        if spec["gated"]:
            raise ValueError(f"Pillar 1 scaling ladder requires gated=False, found gated=True on {key}")

    first_sg = sg[sorted(sg)[0]]
    bg_human = score_background_retention(first_sg, first_sg["human_draft"], scigen_scorer)
    if bg_human["bg_total_count"] > 0 and bg_human["bg_kept_count"] != bg_human["bg_total_count"]:
        raise RuntimeError(f"Background retention self-check failed on {first_sg['block']}: {bg_human}")
    first_job = next(j for j in jobs if j["study"] == "scigen" and j["block"] == first_sg["block"])
    ref_sc = fv2.score_job(first_job, first_sg["human_draft"], wave1, s3c, sg)
    if ref_sc["clean_both_recovered"] != 1:
        raise RuntimeError(f"frontier_v2.score_job self-check failed: {ref_sc}")

    vault_preview = ultra_drive_vault.configure_vault(
        vault_root=args.vault_root,
        create_dirs=False,
        apply_env=False,
    )
    report = {
        "mode": "dry_run",
        "run_id": RUN_ID,
        "frontier_freeze_sha256": sha256_file(fv2.LOCK),
        "frozen_prompts_sha256": lock["prompts_sha256"],
        "verified_prompts": len(jobs),
        "verified_cases": {"wave1": len(wave1), "study3c": len(s3c), "scigen": len(sg)},
        "decoding": {
            "do_sample": False,
            "max_new_tokens": int(args.max_new_tokens),
            "attn_implementation": args.attn_implementation,
            "seed": int(args.seed),
            "batch_size_override": args.batch_size,
        },
        "vault_preview": {
            "vault_root": vault_preview["vault_root"],
            "storage_tier": vault_preview["storage_tier"],
        },
        "budget_estimate": compute_h100_budget_estimate(selected_models, jobs, args.batch_size),
    }
    print(json.dumps(report, indent=2))
    return report


def run_gpu_eval(
    args: argparse.Namespace,
    selected_models: list[str],
    fv2,
    scigen_scorer,
) -> dict[str, Any]:
    vault = ultra_drive_vault.configure_vault(
        vault_root=args.vault_root,
        try_mount=args.try_mount_drive,
        create_dirs=True,
        apply_env=True,
    )
    import torch
    import transformers

    lock = fv2.verify_lock()
    freeze_sha = sha256_file(fv2.LOCK)
    jobs = fv2.read(fv2.INPUT)
    wave1, s3c, sg = fv2.load_all_cases()
    telemetry = collect_hardware_telemetry(torch, transformers)
    if not telemetry["cuda_available"]:
        raise RuntimeError("CUDA GPU required for H100 scaling evaluation; use --dry-run offline.")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.output_dir) if args.output_dir is not None else Path(vault["dirs"]["p1_scaling"])
    out_dir.mkdir(parents=True, exist_ok=True)
    first_sg = sg[sorted(sg)[0]]

    mlflow_mod = None
    if args.mlflow:
        try:
            import mlflow as mlflow_mod  # type: ignore[no-redef]

            mlflow_mod.set_tracking_uri(vault["env"]["MLFLOW_TRACKING_URI"])
            mlflow_mod.set_experiment(args.mlflow_experiment)
        except ImportError:
            print("[warn] mlflow not installed; continuing without MLflow logging.", flush=True)
            mlflow_mod = None

    all_summaries: dict[str, Any] = {}
    summary_order: list[str] = []
    for key in selected_models:
        spec = MODEL_SPECS[key]
        model_id = spec["model_id"]
        revision = validate_pinned_revision(model_id, spec["revision"])
        quant = spec["quantization"]
        effective_key = key
        effective_vram = float(spec["vram_gb"])
        if args.nf4_32b_fallback and key == "qwen2.5-32b" and 22.0 <= telemetry["vram_gb"] < 64.0:
            effective_key = "qwen2.5-32b-nf4"
            quant = "nf4"
            effective_vram = 20.0
            print(
                f"[h100-p1] {key}: GPU VRAM={telemetry['vram_gb']} GB < 64 GB -> running explicit 4-bit NF4 as {effective_key}",
                flush=True,
            )
        batch_size = resolve_batch_size(key, args.batch_size)
        if not args.allow_offload and telemetry["vram_gb"] + 2.0 < effective_vram:
            print(
                f"[skip] {effective_key} needs ~{effective_vram} GB ({quant}), GPU has {telemetry['vram_gb']} GB "
                f"(pass --allow-offload to force).",
                flush=True,
            )
            continue

        out_path = out_dir / f"outputs_h100_{effective_key}.json"
        existing_records = json.loads(out_path.read_text(encoding="utf8")) if out_path.exists() else []
        job_by_id = {j["id"]: j for j in jobs}
        records = [
            r
            for r in existing_records
            if r.get("job_key") in job_by_id
            and r.get("prompt_sha256") == job_by_id[r["job_key"]]["prompt_sha256"]
            and r.get("revision") == revision
            and r.get("quantization") == quant
            and r.get("decoding", {}).get("max_new_tokens") == int(args.max_new_tokens)
        ]
        done_ids = {r["job_key"] for r in records}
        print(
            f"[h100-p1] {effective_key} ({model_id}@{revision[:10]}, {quant}, bs={batch_size}): "
            f"{len(records)}/{len(jobs)} cached",
            flush=True,
        )

        pilot_receipts = None
        if len(records) < len(jobs):
            model, tokenizer = load_pinned_model(
                model_id,
                revision,
                quant,
                args.attn_implementation,
                hf_token,
                torch,
                transformers,
            )
            try:
                pilot_receipts = run_pilot_controls(model, tokenizer, torch, first_sg, scigen_scorer)
                save_json(
                    out_dir / f"pilot_controls_h100_{effective_key}.json",
                    {
                        "run_id": RUN_ID,
                        "model_key": effective_key,
                        "model_id": model_id,
                        "revision": revision,
                        "quantization": quant,
                        "attn_implementation": args.attn_implementation,
                        "hardware": telemetry,
                        "controls": pilot_receipts,
                    },
                )
                decoding_cfg = {
                    "quantization": quant,
                    "dtype": "bfloat16",
                    "attn_implementation": args.attn_implementation,
                    "do_sample": False,
                    "max_new_tokens": int(args.max_new_tokens),
                    "seed": int(args.seed),
                    "batch_size": batch_size,
                }
                pending = [j for j in jobs if j["id"] not in done_ids]
                for start in range(0, len(pending), batch_size):
                    chunk = pending[start : start + batch_size]
                    t0 = time.perf_counter()
                    batch_out = generate_greedy_batch(
                        model,
                        tokenizer,
                        torch,
                        [j["prompt"] for j in chunk],
                        int(args.max_new_tokens),
                    )
                    batch_elapsed = time.perf_counter() - t0
                    per_item_sec = round(batch_elapsed / max(1, len(chunk)), 4)
                    now_utc = datetime.now(timezone.utc).isoformat()
                    for job, (text, in_toks, out_toks, finish) in zip(chunk, batch_out, strict=True):
                        req_obj = {
                            "model_id": model_id,
                            "revision": revision,
                            "quantization": quant,
                            "prompt_sha256": job["prompt_sha256"],
                            "decoding": decoding_cfg,
                        }
                        records.append(
                            {
                                "run_id": RUN_ID,
                                "run_binding": freeze_sha,
                                "job_key": job["id"],
                                "study": job["study"],
                                "block": job["block"],
                                "arm": job["arm"],
                                "model_key": effective_key,
                                "model_id": model_id,
                                "revision": revision,
                                "quantization": quant,
                                "dtype": "bfloat16",
                                "decoding": decoding_cfg,
                                "prompt_sha256": job["prompt_sha256"],
                                "request_sha256": sha256_bytes(canonical_json(req_obj)),
                                "revision_text": text,
                                "response_text": text,
                                "revision_sha256": sha256_bytes(text.encode("utf8")),
                                "prompt_tokens": in_toks,
                                "completion_tokens": out_toks,
                                "finish_reason": finish,
                                "elapsed_sec": per_item_sec,
                                "utc_timestamp": now_utc,
                                "hardware": telemetry,
                            }
                        )
                        done_ids.add(job["id"])
                    save_json(out_path, records)
                    print(
                        f"[h100-p1/{effective_key}] {len(records)}/{len(jobs)} "
                        f"(batch={len(chunk)} in {batch_elapsed:.2f}s)",
                        flush=True,
                    )
            finally:
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()
                if args.prune_hf_cache:
                    cache_tag = "models--" + model_id.replace("/", "--")
                    for root_dir in (Path(vault["dirs"]["hf_cache"]), Path.home() / ".cache" / "huggingface"):
                        if root_dir.is_dir():
                            for match in list(root_dir.rglob(cache_tag)):
                                if match.is_dir():
                                    shutil.rmtree(match, ignore_errors=True)
                    free_gb = round(shutil.disk_usage("/").free / (1024**3), 2)
                    print(f"[h100-p1/cache] pruned {model_id}; disk_free={free_gb} GB", flush=True)

        texts_by_id = {r["job_key"]: r["revision_text"] for r in records}
        summary = summarize_model_outputs(effective_key, texts_by_id, jobs, fv2, scigen_scorer, wave1, s3c, sg)
        summary["model_id"] = model_id
        summary["revision"] = revision
        summary["params_b"] = spec["params_b"]
        summary["quantization"] = quant
        summary["batch_size"] = batch_size
        summary["outputs_sha256"] = sha256_file(out_path)
        summary["hardware"] = telemetry
        if pilot_receipts is not None:
            summary["pilot_controls_passed"] = True
        all_summaries[effective_key] = summary
        summary_order.append(effective_key)

        if mlflow_mod is not None:
            with mlflow_mod.start_run(run_name=f"p1-h100-{effective_key}"):
                mlflow_mod.log_params(
                    {
                        "model_key": effective_key,
                        "model_id": model_id,
                        "revision": revision,
                        "params_b": spec["params_b"],
                        "quantization": quant,
                        "attn_implementation": args.attn_implementation,
                        "batch_size": batch_size,
                        "max_new_tokens": int(args.max_new_tokens),
                        "seed": int(args.seed),
                        "gpu_name": telemetry["gpu_name"],
                    }
                )
                mlflow_mod.log_metrics(
                    {
                        "wave1_stale_error_pp": summary["wave1"]["target_error_pp"]["stale_mean"],
                        "wave1_placeholder_error_pp": summary["wave1"]["target_error_pp"]["placeholder_mean"],
                        "wave1_contrast_pp": summary["wave1"]["target_error_pp"]["difference"],
                        "study3c_present_stale_pp": summary["study3c"]["target_slot_stale_pp"]["present_mean"],
                        "study3c_absent_stale_pp": summary["study3c"]["target_slot_stale_pp"]["absent_mean"],
                        "study3c_contrast_pp": summary["study3c"]["target_slot_stale_pp"]["difference"],
                        "scigen_direct_stale_retained_pp": summary["scigen"]["stale_retained_pp"]["direct_stale_mean"],
                        "scigen_mask_stale_retained_pp": summary["scigen"]["stale_retained_pp"]["mask_then_revise_mean"],
                        "scigen_mask_bg_kept_pct": summary["scigen_background_retention"]["mask_then_revise"]["bg_kept_pct"],
                    }
                )

    scaling_curve = [
        {
            "model_key": key,
            "params_b": all_summaries[key]["params_b"],
            "quantization": all_summaries[key]["quantization"],
            "wave1_stale_minus_placeholder_pp": all_summaries[key]["wave1"]["target_error_pp"]["difference"],
            "study3c_present_minus_absent_pp": all_summaries[key]["study3c"]["target_slot_stale_pp"]["difference"],
            "scigen_direct_stale_retained_pp": all_summaries[key]["scigen"]["stale_retained_pp"]["direct_stale_mean"],
            "scigen_mask_bg_kept_pct": all_summaries[key]["scigen_background_retention"]["mask_then_revise"]["bg_kept_pct"],
        }
        for key in summary_order
        if key in all_summaries
    ]
    bundle = {
        "run_id": RUN_ID,
        "frontier_freeze_sha256": freeze_sha,
        "frozen_prompts_sha256": lock["prompts_sha256"],
        "vault_storage_tier": vault["storage_tier"],
        "hardware": telemetry,
        "scaling_curve": scaling_curve,
        "models": all_summaries,
    }
    summary_path = out_dir / "ultra_p1_scaling_summary.json"
    save_json(summary_path, bundle)
    print(f"Saved Pillar 1 H100 scaling summary to {summary_path}", flush=True)
    return bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Model keys or presets (all, h100-80, bf16-only, qwen-ladder, frontier-big, phi4-mini, ...).",
    )
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR, help="Path to pilot/study directory.")
    parser.add_argument("--vault-root", type=Path, default=None, help="Explicit vault root override.")
    parser.add_argument("--try-mount-drive", action="store_true", help="Attempt Colab Drive mount before vault setup.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory override (defaults to vault p1_scaling).")
    parser.add_argument("--batch-size", type=int, default=None, help="Batch size override (default: 8 for <=14B, 4 for 32B/72B).")
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--attn-implementation", type=str, default=DEFAULT_ATTN_IMPL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--allow-offload", action="store_true")
    parser.add_argument("--prune-hf-cache", action="store_true", help="Prune each completed model from HF cache to preserve disk.")
    parser.add_argument("--nf4-32b-fallback", action="store_true", help="Run qwen2.5-32b in explicit 4-bit NF4 as qwen2.5-32b-nf4 on 24-63GB GPUs.")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt/freeze hashes and print H100 budget offline.")
    parser.add_argument("--mlflow", action="store_true", help="Log metrics to MLflow SQLite DB in the vault.")
    parser.add_argument("--mlflow-experiment", type=str, default="paper1-ultra-h100-p1-scaling")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = resolve_selected_models(args.models)
    fv2, scigen_scorer = load_frontier_and_scigen(args.study_dir)
    if args.dry_run:
        run_dry_run(args, selected, fv2, scigen_scorer)
        return
    run_gpu_eval(args, selected, fv2, scigen_scorer)


if __name__ == "__main__":
    main()
