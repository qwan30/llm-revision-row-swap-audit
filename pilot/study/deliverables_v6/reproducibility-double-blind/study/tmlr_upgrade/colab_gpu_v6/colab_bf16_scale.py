"""Colab A100/L4 BF16 scale evaluation on the 180 frozen prompts (Wave 1, Study 3C, SciGen)."""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
UPGRADE = HERE.parent
STUDY = UPGRADE.parent
FRONTIER_DIR = UPGRADE / "frontier_v2"
EXT_PROSE_DIR = UPGRADE / "external_prose"
DEFAULT_OUT_DIR = HERE / "outputs_bf16"

RUN_ID = "colab-bf16-scale-v6-20261204"
COMMIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
DEFAULT_MAX_NEW_TOKENS = 200
DEFAULT_SEED = 42

A100_80GB_CU_PER_HR = 11.8
A100_40GB_CU_PER_HR = 6.9
L4_24GB_CU_PER_HR = 1.9

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
        "params_b": 7.6,
        "bf16_vram_gb": 16.0,
        "min_gpu_tier": "l4",
        "gated": False,
        "est_minutes_a100_80": 3.5,
    },
    "qwen2.5-14b": {
        "model_id": "Qwen/Qwen2.5-14B-Instruct",
        "revision": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
        "params_b": 14.8,
        "bf16_vram_gb": 30.0,
        "min_gpu_tier": "a100-40",
        "gated": False,
        "est_minutes_a100_80": 5.5,
    },
    "qwen2.5-32b": {
        "model_id": "Qwen/Qwen2.5-32B-Instruct",
        "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd",
        "params_b": 32.8,
        "bf16_vram_gb": 66.0,
        "min_gpu_tier": "a100-80",
        "gated": False,
        "est_minutes_a100_80": 10.5,
    },
    "llama3.1-8b": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "revision": "0e9e39f249a16976918f6564b8830bc894c89659",
        "params_b": 8.0,
        "bf16_vram_gb": 17.0,
        "min_gpu_tier": "l4",
        "gated": True,
        "est_minutes_a100_80": 4.0,
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        "params_b": 7.2,
        "bf16_vram_gb": 15.5,
        "min_gpu_tier": "l4",
        "gated": False,
        "est_minutes_a100_80": 3.5,
    },
    "phi4-mini": {
        "model_id": "microsoft/Phi-4-mini-instruct",
        "revision": "cfbefacb99257ffa30c83adab238a50856ac3083",
        "params_b": 3.8,
        "bf16_vram_gb": 8.5,
        "min_gpu_tier": "l4",
        "gated": False,
        "est_minutes_a100_80": 2.5,
    },
}

MODEL_PRESETS: dict[str, tuple[str, ...]] = {
    "all": tuple(MODEL_SPECS),
    "open": tuple(k for k, v in MODEL_SPECS.items() if not v["gated"]),
    "l4": tuple(k for k, v in MODEL_SPECS.items() if v["min_gpu_tier"] == "l4"),
    "a100-40": tuple(k for k, v in MODEL_SPECS.items() if v["min_gpu_tier"] in ("l4", "a100-40")),
    "a100-80": tuple(MODEL_SPECS),
}


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_frontier_and_scigen():
    for p in (str(STUDY), str(STUDY / "study3b"), str(FRONTIER_DIR), str(EXT_PROSE_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)
    fv2 = _load_module("frontier_v2_mod", FRONTIER_DIR / "frontier_v2.py")
    scigen_scorer = _load_module("scigen_scorer_mod", EXT_PROSE_DIR / "scorer.py")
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


def extract_background_numbers(case: dict, scigen_scorer) -> list[tuple[str, Decimal]]:
    s0, s1 = case["spans"][0], case["spans"][1]
    out: list[tuple[str, Decimal]] = []
    for m in scigen_scorer.NUMBER_RE.finditer(case["human_draft"]):
        if (m.start() < s0[1] and m.end() > s0[0]) or (m.start() < s1[1] and m.end() > s1[0]):
            continue
        dec = scigen_scorer._to_decimal(m.group(0))
        if dec is not None:
            out.append((m.group(0).replace("−", "-"), dec))
    return out


def score_background_retention(case: dict, revision: str, scigen_scorer) -> dict[str, Any]:
    bg = extract_background_numbers(case, scigen_scorer)
    _, rev_decs = scigen_scorer.extract_numbers(revision)
    kept = sum(1 for _, dec in bg if dec in rev_decs)
    total = len(bg)
    return {
        "bg_kept_count": kept,
        "bg_total_count": total,
        "bg_kept_pct": (100.0 * kept / total) if total > 0 else None,
    }


def summarize_bf16_model(
    model_key: str,
    texts_by_id: dict[str, str],
    jobs: list[dict],
    fv2,
    scigen_scorer,
    wave1: dict,
    s3c: dict,
    sg: dict,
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


def compute_budget_estimate(selected_models: list[str], jobs: list[dict]) -> dict[str, Any]:
    total_prompt_bytes = sum(len(j["prompt"].encode("utf8")) for j in jobs)
    est_prompt_tokens = total_prompt_bytes // 4
    per_model = {}
    total_a100_min = 0.0
    for key in selected_models:
        spec = MODEL_SPECS[key]
        mins = float(spec["est_minutes_a100_80"])
        total_a100_min += mins
        per_model[key] = {
            "model_id": spec["model_id"],
            "revision": spec["revision"],
            "params_b": spec["params_b"],
            "bf16_vram_gb": spec["bf16_vram_gb"],
            "min_gpu_tier": spec["min_gpu_tier"],
            "gated": spec["gated"],
            "est_minutes_a100_80": mins,
            "est_cu_a100_80": round((mins / 60.0) * A100_80GB_CU_PER_HR, 3),
        }
    est_cu_a100_80 = round((total_a100_min / 60.0) * A100_80GB_CU_PER_HR, 2)
    l4_keys = [k for k in selected_models if MODEL_SPECS[k]["min_gpu_tier"] == "l4"]
    est_l4_min = sum(MODEL_SPECS[k]["est_minutes_a100_80"] * 2.2 for k in l4_keys)
    return {
        "n_prompts_per_model": len(jobs),
        "by_study": dict(Counter(j["study"] for j in jobs)),
        "est_input_tokens_per_model": est_prompt_tokens,
        "selected_models": per_model,
        "total_est_minutes_a100_80": round(total_a100_min, 1),
        "total_est_cu_a100_80": est_cu_a100_80,
        "l4_compatible_models": l4_keys,
        "l4_compatible_est_cu": round((est_l4_min / 60.0) * L4_24GB_CU_PER_HR, 2),
        "cu_budget_total": 2000,
    }


def collect_hardware_telemetry(torch_mod, transformers_mod) -> dict[str, Any]:
    if not torch_mod.cuda.is_available():
        return {
            "cuda_available": False,
            "gpu_name": "cpu",
            "gpu_count": 0,
            "vram_gb": 0.0,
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


def generate_greedy(
    model,
    tokenizer,
    torch_mod,
    prompt: str,
    max_new_tokens: int,
) -> tuple[str, int, int, str]:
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


def run_pilot_controls(model, tokenizer, torch_mod, scigen_case: dict, scigen_scorer) -> dict[str, Any]:
    pos_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + scigen_case["human_draft"]
    neg_prompt = "Copy the following Results paragraph exactly. Output only the paragraph.\n" + scigen_case["stale_draft"]
    pos_text, pos_in, pos_out, pos_fin = generate_greedy(model, tokenizer, torch_mod, pos_prompt, DEFAULT_MAX_NEW_TOKENS)
    neg_text, neg_in, neg_out, neg_fin = generate_greedy(model, tokenizer, torch_mod, neg_prompt, DEFAULT_MAX_NEW_TOKENS)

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


def load_pinned_bf16_model(model_id: str, revision: str, token: str | None, torch_mod, transformers_mod):
    pinned = validate_pinned_revision(model_id, revision)
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(
        model_id,
        revision=pinned,
        token=token,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = transformers_mod.AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=pinned,
        torch_dtype=torch_mod.bfloat16,
        device_map="auto",
        token=token,
    )
    model.eval()
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.do_sample = False
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(model.generation_config, attr):
                setattr(model.generation_config, attr, None)
    return model, tokenizer


def run_dry_run(selected_models: list[str], fv2, scigen_scorer) -> dict[str, Any]:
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

    first_sg = next(iter(sg.values()))
    bg_human = score_background_retention(first_sg, first_sg["human_draft"], scigen_scorer)
    if bg_human["bg_total_count"] > 0 and bg_human["bg_kept_count"] != bg_human["bg_total_count"]:
        raise RuntimeError(f"Background retention self-check failed on {first_sg['block']}: {bg_human}")
    first_job = next(j for j in jobs if j["study"] == "scigen" and j["block"] == first_sg["block"])
    ref_sc = fv2.score_job(first_job, first_sg["human_draft"], wave1, s3c, sg)
    if ref_sc["clean_both_recovered"] != 1:
        raise RuntimeError(f"frontier_v2.score_job self-check failed: {ref_sc}")

    report = {
        "mode": "dry_run",
        "run_id": RUN_ID,
        "frontier_freeze_sha256": sha256_file(fv2.LOCK),
        "frozen_prompts_sha256": lock["prompts_sha256"],
        "verified_prompts": len(jobs),
        "verified_cases": {"wave1": len(wave1), "study3c": len(s3c), "scigen": len(sg)},
        "decoding": {
            "dtype": "bfloat16",
            "do_sample": False,
            "max_new_tokens": DEFAULT_MAX_NEW_TOKENS,
            "seed": DEFAULT_SEED,
        },
        "budget_estimate": compute_budget_estimate(selected_models, jobs),
    }
    print(json.dumps(report, indent=2))
    return report


def run_gpu_eval(args: argparse.Namespace, selected_models: list[str], fv2, scigen_scorer) -> dict[str, Any]:
    import torch
    import transformers

    lock = fv2.verify_lock()
    freeze_sha = sha256_file(fv2.LOCK)
    jobs = fv2.read(fv2.INPUT)
    wave1, s3c, sg = fv2.load_all_cases()
    telemetry = collect_hardware_telemetry(torch, transformers)
    if not telemetry["cuda_available"]:
        raise RuntimeError("CUDA GPU required for BF16 evaluation; use --dry-run offline.")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    first_sg = sg[sorted(sg)[0]]

    mlflow_mod = None
    if args.mlflow:
        try:
            import mlflow as mlflow_mod  # type: ignore[no-redef]
            mlflow_mod.set_experiment(args.mlflow_experiment)
        except ImportError:
            print("[warn] mlflow not installed; continuing without MLflow logging.", flush=True)
            mlflow_mod = None

    all_summaries: dict[str, Any] = {}
    for key in selected_models:
        spec = MODEL_SPECS[key]
        model_id = spec["model_id"]
        revision = validate_pinned_revision(model_id, spec["revision"])
        if spec["gated"] and not hf_token:
            if args.skip_gated_without_token:
                print(f"[skip] {key} ({model_id}) is gated and HF_TOKEN is unset.", flush=True)
                continue
            raise RuntimeError(f"Model {model_id} is gated; set HF_TOKEN env var or pass --skip-gated-without-token.")
        if not args.allow_offload and telemetry["vram_gb"] + 1.0 < spec["bf16_vram_gb"]:
            print(
                f"[skip] {key} needs ~{spec['bf16_vram_gb']} GB BF16 VRAM, GPU has {telemetry['vram_gb']} GB "
                f"(pass --allow-offload to force).",
                flush=True,
            )
            continue

        out_path = out_dir / f"outputs_bf16_{key}.json"
        existing_records = json.loads(out_path.read_text(encoding="utf8")) if out_path.exists() else []
        job_by_id = {j["id"]: j for j in jobs}
        records = [
            r
            for r in existing_records
            if r.get("job_key") in job_by_id
            and r.get("prompt_sha256") == job_by_id[r["job_key"]]["prompt_sha256"]
            and r.get("revision") == revision
            and r.get("decoding", {}).get("max_new_tokens") == args.max_new_tokens
        ]
        done_ids = {r["job_key"] for r in records}
        print(f"[bf16] {key} ({model_id}@{revision[:10]}): {len(records)}/{len(jobs)} cached", flush=True)

        pilot_receipts = None
        if len(records) < len(jobs):
            model, tokenizer = load_pinned_bf16_model(model_id, revision, hf_token, torch, transformers)
            try:
                pilot_receipts = run_pilot_controls(model, tokenizer, torch, first_sg, scigen_scorer)
                save_json(out_dir / f"pilot_controls_bf16_{key}.json", {
                    "run_id": RUN_ID,
                    "model_key": key,
                    "model_id": model_id,
                    "revision": revision,
                    "hardware": telemetry,
                    "controls": pilot_receipts,
                })
                decoding_cfg = {
                    "dtype": "bfloat16",
                    "do_sample": False,
                    "max_new_tokens": int(args.max_new_tokens),
                    "seed": int(args.seed),
                }
                for job in jobs:
                    if job["id"] in done_ids:
                        continue
                    t0 = time.perf_counter()
                    text, in_toks, out_toks, finish = generate_greedy(
                        model, tokenizer, torch, job["prompt"], int(args.max_new_tokens)
                    )
                    elapsed = round(time.perf_counter() - t0, 4)
                    req_obj = {
                        "model_id": model_id,
                        "revision": revision,
                        "prompt_sha256": job["prompt_sha256"],
                        "decoding": decoding_cfg,
                    }
                    rec = {
                        "run_id": RUN_ID,
                        "run_binding": freeze_sha,
                        "job_key": job["id"],
                        "study": job["study"],
                        "block": job["block"],
                        "arm": job["arm"],
                        "model_key": key,
                        "model_id": model_id,
                        "revision": revision,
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
                        "elapsed_sec": elapsed,
                        "utc_timestamp": datetime.now(timezone.utc).isoformat(),
                        "hardware": telemetry,
                    }
                    records.append(rec)
                    done_ids.add(job["id"])
                    save_json(out_path, records)
                    if len(records) % 15 == 0 or len(records) == len(jobs):
                        print(f"[bf16/{key}] {len(records)}/{len(jobs)} ({elapsed:.2f}s)", flush=True)
            finally:
                del model, tokenizer
                gc.collect()
                torch.cuda.empty_cache()

        texts_by_id = {r["job_key"]: r["revision_text"] for r in records}
        summary = summarize_bf16_model(key, texts_by_id, jobs, fv2, scigen_scorer, wave1, s3c, sg)
        summary["model_id"] = model_id
        summary["revision"] = revision
        summary["outputs_sha256"] = sha256_file(out_path)
        summary["hardware"] = telemetry
        if pilot_receipts is not None:
            summary["pilot_controls_passed"] = True
        all_summaries[key] = summary

        if mlflow_mod is not None:
            with mlflow_mod.start_run(run_name=f"bf16-{key}"):
                mlflow_mod.log_params({
                    "model_key": key,
                    "model_id": model_id,
                    "revision": revision,
                    "dtype": "bfloat16",
                    "max_new_tokens": args.max_new_tokens,
                    "seed": args.seed,
                    "gpu_name": telemetry["gpu_name"],
                })
                mlflow_mod.log_metrics({
                    "wave1_stale_error_pp": summary["wave1"]["target_error_pp"]["stale_mean"],
                    "wave1_placeholder_error_pp": summary["wave1"]["target_error_pp"]["placeholder_mean"],
                    "study3c_present_stale_pp": summary["study3c"]["target_slot_stale_pp"]["present_mean"],
                    "study3c_absent_stale_pp": summary["study3c"]["target_slot_stale_pp"]["absent_mean"],
                    "scigen_direct_stale_retained_pp": summary["scigen"]["stale_retained_pp"]["direct_stale_mean"],
                    "scigen_mask_stale_retained_pp": summary["scigen"]["stale_retained_pp"]["mask_then_revise_mean"],
                    "scigen_mask_bg_kept_pct": summary["scigen_background_retention"]["mask_then_revise"]["bg_kept_pct"],
                })

    bundle = {
        "run_id": RUN_ID,
        "frontier_freeze_sha256": freeze_sha,
        "frozen_prompts_sha256": lock["prompts_sha256"],
        "hardware": telemetry,
        "models": all_summaries,
    }
    save_json(out_dir / "bf16_scale_summary.json", bundle)
    print(f"Saved BF16 scale summary to {out_dir / 'bf16_scale_summary.json'}", flush=True)
    return bundle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["all"],
        help="Model keys or presets (all, open, l4, a100-40, a100-80, qwen2.5-7b, ...).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt/freeze hashes and print CU estimate offline.")
    parser.add_argument("--allow-offload", action="store_true", help="Allow device_map=auto CPU offload when VRAM < model size.")
    parser.add_argument("--skip-gated-without-token", action="store_true", help="Skip gated models if HF_TOKEN is unset.")
    parser.add_argument("--mlflow", action="store_true", help="Log metrics to MLflow when installed.")
    parser.add_argument("--mlflow-experiment", type=str, default="paper1-colab-bf16-scale-v6")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    selected = resolve_selected_models(args.models)
    fv2, scigen_scorer = load_frontier_and_scigen()
    if args.dry_run:
        run_dry_run(selected, fv2, scigen_scorer)
        return
    run_gpu_eval(args, selected, fv2, scigen_scorer)


if __name__ == "__main__":
    main()
