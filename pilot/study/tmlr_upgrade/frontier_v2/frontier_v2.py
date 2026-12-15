"""Phase 3 frontier & quantization-control harness (180 matched prompts across Wave 1, Study 3C, and SciGen)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
UPGRADE = HERE.parent
STUDY = UPGRADE.parent
sys.path[:0] = [
    str(STUDY),
    str(STUDY / "study3b"),
]

import importlib.util  # noqa: E402
import local_inference as local  # noqa: E402
import study3_runner  # noqa: E402
import study3_scorer  # noqa: E402


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


s3c_exp = _load_mod("s3c_exp", UPGRADE / "study3c/experiment.py")
s3c_scorer = _load_mod("s3c_scorer", UPGRADE / "study3c/scorer.py")
scigen_exp = _load_mod("scigen_exp", UPGRADE / "external_prose/experiment.py")
scigen_scorer = _load_mod("scigen_scorer", UPGRADE / "external_prose/scorer.py")

INPUT = HERE / "frozen_prompts.json"
LOCK = HERE / "frontier_freeze.json"
PHI_Q8_PATH = HERE / "weights/phi-q8.gguf"
PHI_Q8_SHA256 = "a12f242c4ee379b9da91673e5d78b30bfacfe4fd86a0b2259d2ecad5d93cb6c7"
PHI_Q8_SPEC = {
    "model_id": "microsoft/Phi-4-mini-instruct (Q8_0)",
    "gguf_file": "phi-q8.gguf",
    "gguf_sha256": PHI_Q8_SHA256,
}

HOSTED_PROVIDERS = {
    "deepseek-chat": {
        "vendor": "deepseek",
        "model": "deepseek-chat",
        "env_var": "DEEPSEEK_API_KEY",
        "price_in_per_1m": 0.28,
        "price_out_per_1m": 0.42,
        "thinking": False,
    },
    "deepseek-v4-pro": {
        "vendor": "deepseek",
        "model": "deepseek-v4-pro",
        "env_var": "DEEPSEEK_API_KEY",
        "price_in_per_1m": 0.55,
        "price_out_per_1m": 2.19,
        "thinking": True,
    },
    "gemini-3-flash-preview": {
        "vendor": "gemini",
        "model": "gemini-3-flash-preview",
        "env_var": "GEMINI_API_KEY",
        "price_in_per_1m": 0.30,
        "price_out_per_1m": 2.50,
        "thinking": True,
    },
    "gemini-3.1-flash-lite": {
        "vendor": "gemini",
        "model": "gemini-3.1-flash-lite",
        "env_var": "GEMINI_API_KEY",
        "price_in_per_1m": 0.10,
        "price_out_per_1m": 0.40,
        "thinking": False,
    },
}


def read(path: Path):
    return json.loads(path.read_bytes())


def save(path: Path, obj: object) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf8"))
    tmp.replace(path)


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def redact_secrets(text: str) -> str:
    text = re.sub(r"([?&]key=)[^&\s\"']+", r"\1[REDACTED]", text)
    text = re.sub(r"(sk-[A-Za-z0-9_-]{8,})", "[REDACTED_KEY]", text)
    text = re.sub(r"(AQ\.[A-Za-z0-9_.-]{8,})", "[REDACTED_KEY]", text)
    return text


def load_all_cases():
    wave1 = {b["group"]: b for b in read(STUDY / "evidence/v5_prospective/cases_v5.json")["blocks"] if b["split_role"] == "sealed_heldout"}
    s3c = {b["block"]: b for b in read(UPGRADE / "study3c/cases.json") if b["split"] == "sealed_heldout"}
    sg = {b["block"]: b for b in read(UPGRADE / "external_prose/cases.json") if b["split"] == "sealed_heldout"}
    assert len(wave1) == 30 and len(s3c) == 30 and len(sg) == 30
    return wave1, s3c, sg


def analysis_inputs() -> dict[str, str]:
    files = [
        STUDY / "study3_runner.py",
        STUDY / "study3_scorer.py",
        STUDY / "evidence/v5_prospective/cases_v5.json",
        UPGRADE / "study3c/experiment.py",
        UPGRADE / "study3c/scorer.py",
        UPGRADE / "study3c/cases.json",
        UPGRADE / "external_prose/experiment.py",
        UPGRADE / "external_prose/scorer.py",
        UPGRADE / "external_prose/cases.json",
    ]
    return {p.relative_to(STUDY).as_posix(): sha_file(p) for p in files}


def prepare() -> None:
    wave1, s3c, sg = load_all_cases()
    rng = random.Random("frontier-v2-20261201")
    jobs = []
    specs = [
        ("wave1", wave1, ["stale", "placeholder"], study3_runner.build_study3_prompt, 160),
        ("study3c", s3c, ["present", "absent"], s3c_exp.make_prompt, 160),
        ("scigen", sg, ["direct_stale", "mask_then_revise"], scigen_exp.make_prompt, 200),
    ]
    for study, caseset, arms, make_fn, max_toks in specs:
        blocks = sorted(caseset)
        rng.shuffle(blocks)
        for blk in blocks:
            order = list(arms)
            rng.shuffle(order)
            for arm in order:
                prompt = make_fn(caseset[blk], arm)
                jobs.append(
                    {
                        "id": f"{study}/{blk}/{arm}",
                        "study": study,
                        "block": blk,
                        "arm": arm,
                        "max_tokens": max_toks,
                        "prompt": prompt,
                        "prompt_sha256": sha_bytes(prompt.encode("utf8")),
                    }
                )
    if len(jobs) != 180 or len({j["id"] for j in jobs}) != 180:
        raise ValueError(f"Expected 180 unique prompts, got {len(jobs)}")
    data = (json.dumps(jobs, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    lock = {
        "analysis_inputs": analysis_inputs(),
        "prompts_sha256": sha_bytes(data),
        "n_prompts": len(jobs),
        "by_study": dict(Counter(j["study"] for j in jobs)),
        "phi_q8_sha256": PHI_Q8_SHA256,
        "hosted_providers": list(HOSTED_PROVIDERS),
        "protocol_sha256": sha_file(HERE / "protocol.md"),
    }
    INPUT.write_bytes(data)
    save(LOCK, lock)
    total_bytes = sum(len(j["prompt"].encode("utf8")) for j in jobs)
    print(f"Prepared {len(jobs)} frozen prompts ({total_bytes} UTF-8 bytes, ~{total_bytes // 4} est. input tokens per model)")


def verify_lock() -> dict:
    lock = read(LOCK)
    if (
        analysis_inputs() != lock["analysis_inputs"]
        or sha_file(INPUT) != lock["prompts_sha256"]
        or sha_file(HERE / "protocol.md") != lock["protocol_sha256"]
    ):
        raise ValueError("Frozen prompts or upstream case files changed since prepare()")
    return lock


def score_job(job: dict, text: str, wave1: dict, s3c: dict, sg: dict) -> dict:
    study, blk, arm = job["study"], job["block"], job["arm"]
    if study == "wave1":
        b = wave1[blk]
        sc = study3_scorer.score_passage_v5(text, b["targets"], b["shown_rows_16"], b["stale_seed_scores"])
        claims = sc["target_claims"]
        return {
            "target_error": sum(c["label"] != "correct" for c in claims),
            "stale_seed": sum(bool(c["exact_stale_seed_retention"]) for c in claims),
            "target_correct": sum(c["label"] == "correct" for c in claims),
            "empty": int(not text.strip()),
        }
    if study == "study3c":
        sc = s3c_scorer.score_revision(s3c[blk], text)
        return {
            "target_slot_stale": sc["target_slot_stale"],
            "exact_stale_anywhere": sc["exact_stale_anywhere"],
            "other_panel_mention": sc["other_panel_mention"],
            "target_correct": sc["target_correct"],
            "empty": sc["empty"],
        }
    if study == "scigen":
        sc = scigen_scorer.score_revision(sg[blk], text)
        return {
            "target_recovered": sc["target_recovered"],
            "stale_retained": sc["stale_retained"],
            "clean_both_recovered": sc["clean_both_recovered"],
            "placeholder_leftover": sc["placeholder_leftover"],
            "masked_rouge_l": sc["masked_rouge_l"],
            "masked_token_f1": sc["masked_token_f1"],
            "empty": sc["empty"],
        }
    raise ValueError(f"Unknown study {study}")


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


def summarize_single_model(model_name: str, texts_by_id: dict[str, str], jobs: list[dict], wave1: dict, s3c: dict, sg: dict) -> dict:
    scored: dict[str, dict[str, dict[str, dict]]] = defaultdict(lambda: defaultdict(dict))
    for job in jobs:
        if job["id"] not in texts_by_id:
            raise ValueError(f"Missing response for {model_name}: {job['id']}")
        scored[job["study"]][job["block"]][job["arm"]] = score_job(job, texts_by_id[job["id"]], wave1, s3c, sg)

    def paired(study: str, arm_a: str, arm_b: str, metric: str, scale: float, is_int: bool) -> dict:
        blocks = sorted(scored[study])
        va = np.array([scored[study][b][arm_a][metric] for b in blocks], dtype=float)
        vb = np.array([scored[study][b][arm_b][metric] for b in blocks], dtype=float)
        d = (va - vb) * scale
        avg = float(d.mean())
        if np.std(d, ddof=1) > 0:
            ci = [float(x) for x in stats.t.interval(0.95, len(blocks) - 1, loc=avg, scale=float(stats.sem(d)))]
            tp = float(stats.ttest_1samp(d, 0.0).pvalue)
        else:
            ci = [avg, avg]
            tp = 1.0
        return {
            f"{arm_a}_mean": float(va.mean() * scale),
            f"{arm_b}_mean": float(vb.mean() * scale),
            "difference": avg,
            "paired_t95": ci,
            "block_t_p": tp,
            "exact_signflip_p": exact_signflip_p([int(round(x)) for x in (va - vb).tolist()]) if is_int else None,
        }

    return {
        "model": model_name,
        "wave1": {
            "target_error_pp": paired("wave1", "stale", "placeholder", "target_error", 50.0, True),
            "stale_seed_pp": paired("wave1", "stale", "placeholder", "stale_seed", 50.0, True),
        },
        "study3c": {
            "target_slot_stale_pp": paired("study3c", "present", "absent", "target_slot_stale", 50.0, True),
            "exact_stale_anywhere_pp": paired("study3c", "present", "absent", "exact_stale_anywhere", 50.0, True),
            "other_panel_mention_pp": paired("study3c", "present", "absent", "other_panel_mention", 100.0, True),
            "target_correct_pp": paired("study3c", "present", "absent", "target_correct", 50.0, True),
        },
        "scigen": {
            "target_recovered_pp": paired("scigen", "mask_then_revise", "direct_stale", "target_recovered", 50.0, True),
            "stale_retained_pp": paired("scigen", "mask_then_revise", "direct_stale", "stale_retained", 50.0, True),
            "clean_both_recovered_pp": paired("scigen", "mask_then_revise", "direct_stale", "clean_both_recovered", 100.0, True),
            "masked_rouge_l": paired("scigen", "mask_then_revise", "direct_stale", "masked_rouge_l", 1.0, False),
            "masked_token_f1": paired("scigen", "mask_then_revise", "direct_stale", "masked_token_f1", 1.0, False),
        },
    }


def load_archived_local_texts(family: str) -> dict[str, str]:
    texts: dict[str, str] = {}
    # Wave 1
    w1_raw = read(STUDY / "evidence/v5_prospective/heldout_raw_generations_v5.json")
    for k, rec in w1_raw.items():
        _, blk, arm, fam = k.split("::")
        if fam == family and arm in ("stale", "placeholder"):
            texts[f"wave1/{blk}/{arm}"] = rec["revision"]
    # Study 3C
    s3c_path = UPGRADE / f"study3c/outputs_{family}.json"
    if s3c_path.exists():
        for rec in read(s3c_path):
            texts[f"study3c/{rec['job_key']}"] = rec["revision"]
    # SciGen
    sg_path = UPGRADE / f"external_prose/outputs_{family}.json"
    if sg_path.exists():
        for rec in read(sg_path):
            blk, arm = rec["job_key"].split("/")
            if arm in ("direct_stale", "mask_then_revise"):
                texts[f"scigen/{blk}/{arm}"] = rec["revision"]
    return texts


def run_phi_q8() -> None:
    lock = verify_lock()
    if not PHI_Q8_PATH.is_file():
        raise FileNotFoundError(f"Missing Q8 weight: {PHI_Q8_PATH}")
    actual_sha = sha_file(PHI_Q8_PATH)
    if actual_sha != PHI_Q8_SHA256:
        raise ValueError(f"Phi Q8 SHA256 mismatch: {actual_sha}")

    jobs = read(INPUT)
    binding = sha_file(LOCK)
    out_path = HERE / "outputs_phi4-mini-q8.json"
    job_by_id = {j["id"]: j for j in jobs}
    # Keep only previously captured records whose prompt_sha256 matches the current frozen prompts
    raw_records = read(out_path) if out_path.exists() else []
    records = [
        r for r in raw_records
        if r["job_key"] in job_by_id and r["prompt_sha256"] == job_by_id[r["job_key"]]["prompt_sha256"]
    ]
    if len(records) != len(raw_records):
        save(out_path, records)
    done_ids = {r["job_key"] for r in records}
    if len(records) == len(jobs):
        print("Phi-4-Mini Q8_0 already complete (180/180).")
        return

    exe = study3_runner.resolve_llm_root() / "llama_bin/llama-server.exe"
    with local.server(exe, PHI_Q8_PATH, "phi4-mini-q8") as connection:
        base, token, alias = connection
        # Real positive/negative control check on phi4-mini-q8
        ctrl_prompt = "Copy the following sentence exactly. Output only the sentence.\nBM25 achieved 0.434 nDCG@10."
        ctrl_reply = local.read_url(
            base + "/v1/chat/completions",
            token,
            {"model": alias, "messages": [{"role": "user", "content": ctrl_prompt}], "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repeat_penalty": 1.0, "seed": 42, "max_tokens": 64, "cache_prompt": False},
        )
        if "0.434" not in ctrl_reply["choices"][0]["message"]["content"]:
            raise RuntimeError("Phi-4-Mini Q8_0 smoke control failed")

        for job in jobs:
            if job["id"] in done_ids:
                continue
            decoding = {
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "repeat_penalty": 1.0,
                "seed": 42,
                "max_tokens": int(job["max_tokens"]),
                "cache_prompt": False,
            }
            req = {"model": alias, "messages": [{"role": "user", "content": job["prompt"]}], **decoding}
            for attempt in range(1, 4):
                try:
                    reply = local.read_url(base + "/v1/chat/completions", token, req)
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if attempt == 3:
                        raise
                    time.sleep(attempt)
            content = reply["choices"][0]["message"]["content"]
            rec = {
                "run_binding": binding,
                "job_key": job["id"],
                "model_family": "phi4-mini-q8",
                "model_id": PHI_Q8_SPEC["model_id"],
                "model_sha256": PHI_Q8_SHA256,
                "server_alias": alias,
                "encoding": "UTF-8",
                "decoding": decoding,
                "attempts": attempt,
                "prompt_sha256": job["prompt_sha256"],
                "request_sha256": local.sha(local.canonical(req)),
                "revision": content,
                "revision_sha256": local.sha(content.encode("utf8")),
                "response": reply,
                "response_sha256": local.sha(local.canonical(reply)),
            }
            records.append(rec)
            done_ids.add(job["id"])
            save(out_path, records)
            if len(records) % 15 == 0 or len(records) == len(jobs):
                print(f"[frontier_v2/phi4-mini-q8] {len(records)}/{len(jobs)}", flush=True)


def analyze_quantization_control() -> dict:
    verify_lock()
    wave1, s3c, sg = load_all_cases()
    jobs = read(INPUT)
    q4_texts = load_archived_local_texts("phi4-mini")
    q8_recs = read(HERE / "outputs_phi4-mini-q8.json")
    q8_texts = {r["job_key"]: r["revision"] for r in q8_recs}

    q4_sum = summarize_single_model("phi4-mini-q4_k_m", q4_texts, jobs, wave1, s3c, sg)
    q8_sum = summarize_single_model("phi4-mini-q8_0", q8_texts, jobs, wave1, s3c, sg)

    # Direct paired Q8_0 minus Q4_K_M comparison on identical prompts/blocks
    comp = {}
    for study, arm_primary, metric, scale in [
        ("wave1", "stale", "target_error", 50.0),
        ("wave1", "placeholder", "target_error", 50.0),
        ("study3c", "present", "target_slot_stale", 50.0),
        ("study3c", "absent", "target_slot_stale", 50.0),
        ("scigen", "direct_stale", "stale_retained", 50.0),
        ("scigen", "direct_stale", "target_recovered", 50.0),
        ("scigen", "mask_then_revise", "target_recovered", 50.0),
        ("scigen", "mask_then_revise", "stale_retained", 50.0),
    ]:
        sub_jobs = sorted([j for j in jobs if j["study"] == study and j["arm"] == arm_primary], key=lambda x: x["block"])
        v4 = np.array([score_job(j, q4_texts[j["id"]], wave1, s3c, sg)[metric] for j in sub_jobs], dtype=float)
        v8 = np.array([score_job(j, q8_texts[j["id"]], wave1, s3c, sg)[metric] for j in sub_jobs], dtype=float)
        d = (v8 - v4) * scale
        avg = float(d.mean())
        ci = [float(x) for x in stats.t.interval(0.95, len(d) - 1, loc=avg, scale=float(stats.sem(d)))] if np.std(d, ddof=1) > 0 else [avg, avg]
        comp[f"{study}__{arm_primary}__{metric}_pp"] = {
            "q4_k_m_mean": float(v4.mean() * scale),
            "q8_0_mean": float(v8.mean() * scale),
            "q8_minus_q4_pp": avg,
            "paired_t95_pp": ci,
            "exact_signflip_p": exact_signflip_p([int(round(x)) for x in (v8 - v4).tolist()]),
        }

    out = {
        "phi4_mini_q4_k_m": q4_sum,
        "phi4_mini_q8_0": q8_sum,
        "paired_q8_minus_q4": comp,
        "q8_outputs_sha256": sha_file(HERE / "outputs_phi4-mini-q8.json"),
    }
    save(HERE / "quantization_control_result.json", out)
    print(json.dumps(out, indent=2))
    return out


def offline_check() -> None:
    verify_lock()
    wave1, s3c, sg = load_all_cases()
    jobs = read(INPUT)
    qwen_texts = load_archived_local_texts("qwen2.5-7b")
    missing = [j["id"] for j in jobs if j["id"] not in qwen_texts]
    if missing:
        raise RuntimeError(f"Missing archived qwen2.5-7b outputs ({len(missing)}): {missing[:5]}")
    summary = summarize_single_model("qwen2.5-7b-archived-check", qwen_texts, jobs, wave1, s3c, sg)
    save(HERE / "offline_check_qwen.json", summary)
    print("OFFLINE CHECK PASSED (180/180 archived qwen2.5-7b prompts scored cleanly):")
    print(json.dumps(summary, indent=2))


def _http_post_json(url: str, headers: dict[str, str], payload: dict, timeout: int = 90) -> tuple[int, dict | str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf8"))
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf8", errors="replace")
        return err.code, redact_secrets(body[:600])
    except Exception as exc:  # noqa: BLE001
        return 0, redact_secrets(str(exc)[:400])


def smoke_test() -> None:
    """Run strictly 1 short smoke-test prompt per provider/endpoint using environment variables only."""
    smoke_prompt = "Reply with exactly: OK 0.434"
    results: dict[str, object] = {"utc": datetime.now(timezone.utc).isoformat(), "smoke_prompt": smoke_prompt}

    # 1. DeepSeek smoke test (deepseek-chat, and check deepseek-reasoner)
    ds_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not ds_key:
        results["deepseek"] = {"status": "skipped", "reason": "DEEPSEEK_API_KEY not set"}
    else:
        ds_out = {}
        for model_name, max_toks in [("deepseek-chat", 32), ("deepseek-v4-pro", 128)]:
            payload = {
                "model": model_name,
                "messages": [{"role": "user", "content": smoke_prompt}],
                "max_tokens": max_toks,
            }
            if model_name == "deepseek-chat":
                payload["temperature"] = 0
            t0 = time.monotonic()
            code, body = _http_post_json(
                "https://api.deepseek.com/chat/completions",
                {"Authorization": f"Bearer {ds_key}"},
                payload,
            )
            dt = round(time.monotonic() - t0, 3)
            if code == 200 and isinstance(body, dict):
                msg = body["choices"][0]["message"]
                ds_out[model_name] = {
                    "status": "ok",
                    "http_status": code,
                    "endpoint": "https://api.deepseek.com/chat/completions",
                    "returned_model": body.get("model"),
                    "system_fingerprint": body.get("system_fingerprint"),
                    "content": msg.get("content"),
                    "has_reasoning_content": bool(msg.get("reasoning_content")),
                    "usage": body.get("usage"),
                    "latency_s": dt,
                }
            else:
                ds_out[model_name] = {"status": "error", "http_status": code, "error": body, "latency_s": dt}
        results["deepseek"] = ds_out

    # 2. Gemini smoke test (verified generativelanguage.googleapis.com v1beta vs aiplatform v1)
    gm_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not gm_key:
        results["gemini"] = {"status": "skipped", "reason": "GEMINI_API_KEY not set"}
    else:
        key_format = "vertex_express_AQ" if gm_key.startswith("AQ.") else "standard"
        endpoints = [
            ("generativelanguage_v1beta_header", "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent", "header"),
            ("vertex_aiplatform_v1_header", "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent", "header"),
        ]
        gm_probes = []
        working_ep = None
        for model_name in ("gemini-3-flash-preview", "gemini-3.1-flash-lite"):
            eps_to_try = [working_ep] if working_ep else endpoints
            for ep_name, tmpl, auth_mode in eps_to_try:
                base_url = tmpl.format(model=model_name)
                if auth_mode == "header":
                    url = base_url
                    hdrs = {"x-goog-api-key": gm_key}
                else:
                    url = base_url + "?" + urllib.parse.urlencode({"key": gm_key})
                    hdrs = {}
                payload = {
                    "contents": [{"role": "user", "parts": [{"text": smoke_prompt}]}],
                    "generationConfig": {"temperature": 0.0, "maxOutputTokens": 256},
                }
                t0 = time.monotonic()
                code, body = _http_post_json(url, hdrs, payload)
                dt = round(time.monotonic() - t0, 3)
                if code == 200 and isinstance(body, dict):
                    cands = body.get("candidates", [])
                    parts = cands[0].get("content", {}).get("parts", []) if cands else []
                    txt = "".join(p.get("text", "") for p in parts)
                    gm_probes.append(
                        {
                            "status": "ok",
                            "http_status": code,
                            "endpoint_kind": ep_name,
                            "endpoint_url": base_url,
                            "requested_model": model_name,
                            "returned_model_version": body.get("modelVersion"),
                            "response_id": body.get("responseId"),
                            "content": txt,
                            "finish_reason": cands[0].get("finishReason") if cands else None,
                            "usage": body.get("usageMetadata"),
                            "latency_s": dt,
                        }
                    )
                    working_ep = (ep_name, tmpl, auth_mode)
                    break
                else:
                    gm_probes.append(
                        {
                            "status": "error",
                            "http_status": code,
                            "endpoint_kind": ep_name,
                            "endpoint_url": base_url,
                            "requested_model": model_name,
                            "error": body,
                            "latency_s": dt,
                        }
                    )
        results["gemini"] = {"key_format": key_format, "probes": gm_probes}

    save(HERE / "smoke_test_receipt.json", results)
    print(json.dumps(results, indent=2))


def estimate_cost() -> None:
    verify_lock()
    jobs = read(INPUT)
    # Measure exact empirical token counts from phi4-mini-q8 (if run) or UTF-8 chars/3.6 conservative estimate
    q8_path = HERE / "outputs_phi4-mini-q8.json"
    emp_in_by_study: dict[str, list[int]] = defaultdict(list)
    emp_out_by_study: dict[str, list[int]] = defaultdict(list)
    if q8_path.exists():
        for rec in read(q8_path):
            st = rec["job_key"].split("/")[0]
            u = rec["response"]["usage"]
            emp_in_by_study[st].append(int(u["prompt_tokens"]))
            emp_out_by_study[st].append(int(u["completion_tokens"]))

    by_study = {}
    total_bytes = 0
    total_emp_in = 0
    total_emp_out = 0
    for st in ("wave1", "study3c", "scigen"):
        sj = [j for j in jobs if j["study"] == st]
        b_cnt = sum(len(j["prompt"].encode("utf8")) for j in sj)
        total_bytes += b_cnt
        in_toks = sum(emp_in_by_study[st]) if emp_in_by_study[st] else int(round(b_cnt / 3.4))
        out_toks = sum(emp_out_by_study[st]) if emp_out_by_study[st] else len(sj) * 75
        total_emp_in += in_toks
        total_emp_out += out_toks
        by_study[st] = {
            "prompts": len(sj),
            "utf8_bytes": b_cnt,
            "est_input_tokens": in_toks,
            "est_output_tokens": out_toks,
            "max_output_tokens_cap": sum(int(j["max_tokens"]) for j in sj),
        }

    models_est = {}
    for name, cfg in HOSTED_PROVIDERS.items():
        # For thinking/reasoning models, include conservative thinking-token overhead estimate (450 tok/prompt expected, 900 upper)
        is_thinking = bool(cfg.get("thinking"))
        out_expected = total_emp_out + (180 * 450 if is_thinking else 0)
        out_upper = sum(int(j["max_tokens"]) for j in jobs) + (180 * 900 if is_thinking else 0)
        est_usd = (total_emp_in * cfg["price_in_per_1m"] + out_expected * cfg["price_out_per_1m"]) / 1_000_000.0
        upper_usd = (total_emp_in * 1.15 * cfg["price_in_per_1m"] + out_upper * cfg["price_out_per_1m"]) / 1_000_000.0
        models_est[name] = {
            "vendor": cfg["vendor"],
            "model": cfg["model"],
            "prompts": len(jobs),
            "est_input_tokens": total_emp_in,
            "est_output_tokens_expected": out_expected,
            "est_output_tokens_upper": out_upper,
            "price_in_per_1m_usd": cfg["price_in_per_1m"],
            "price_out_per_1m_usd": cfg["price_out_per_1m"],
            "estimated_cost_usd": round(est_usd, 4),
            "upper_bound_cost_usd": round(upper_usd, 4),
        }

    report = {
        "n_prompts_per_model": len(jobs),
        "total_prompt_utf8_bytes": total_bytes,
        "token_source": "empirical_phi4_q8_llama_tokenizer" if q8_path.exists() else "utf8_bytes_div_3.4",
        "by_study": by_study,
        "hosted_estimates": models_est,
    }
    save(HERE / "cost_estimate.json", report)
    print(json.dumps(report, indent=2))


def collect_hosted(provider: str, authorized: bool) -> None:
    if not authorized:
        raise SystemExit(
            "BLOCKED: Full 180-prompt hosted collection requires explicit --owner-authorized-full-collection flag."
        )
    verify_lock()
    cfg = HOSTED_PROVIDERS[provider]
    api_key = os.environ.get(cfg["env_var"], "").strip()
    if not api_key:
        raise SystemExit(f"Missing required environment variable: {cfg['env_var']}")
    jobs = read(INPUT)
    dest = HERE / f"responses_{provider}"
    dest.mkdir(exist_ok=True)
    smoke = read(HERE / "smoke_test_receipt.json") if (HERE / "smoke_test_receipt.json").exists() else {}

    for idx, job in enumerate(jobs, 1):
        path = dest / (job["id"].replace("/", "_") + ".json")
        if path.exists():
            rec = read(path)
            if rec["prompt_sha256"] != job["prompt_sha256"]:
                raise ValueError(f"Cached response prompt mismatch: {job['id']}")
            continue

        if cfg["vendor"] == "deepseek":
            payload = {
                "model": cfg["model"],
                "messages": [{"role": "user", "content": job["prompt"]}],
                "max_tokens": int(job["max_tokens"]) if provider == "deepseek-chat" else 1024,
            }
            if provider == "deepseek-chat":
                payload["temperature"] = 0
            code, body = _http_post_json(
                "https://api.deepseek.com/chat/completions",
                {"Authorization": f"Bearer {api_key}"},
                payload,
                timeout=180,
            )
            if code != 200 or not isinstance(body, dict):
                raise RuntimeError(f"DeepSeek error {code} on {job['id']}: {body}")
            text = body["choices"][0]["message"]["content"] or ""
            returned_model = body.get("model", cfg["model"])
        else:
            # Resolve working endpoint verified by smoke test
            probes = smoke.get("gemini", {}).get("probes", [])
            ok_probe = next((p for p in probes if p.get("status") == "ok" and p.get("requested_model") == cfg["model"]), None)
            if ok_probe is None:
                ok_probe = next((p for p in probes if p.get("status") == "ok"), None)
            if ok_probe is None:
                raise RuntimeError("Run smoke-test first to verify working Gemini endpoint.")
            base_url = re.sub(r"/models/[^:]+:generateContent", f"/models/{cfg['model']}:generateContent", ok_probe["endpoint_url"])
            if ok_probe["endpoint_kind"].endswith("_query"):
                url = base_url + "?" + urllib.parse.urlencode({"key": api_key})
                hdrs = {}
            else:
                url = base_url
                hdrs = {"x-goog-api-key": api_key}
            max_out = 1024 if cfg.get("thinking") else int(job["max_tokens"])
            payload = {
                "contents": [{"role": "user", "parts": [{"text": job["prompt"]}]}],
                "generationConfig": {"temperature": 0.0, "maxOutputTokens": max_out},
            }
            code, body = _http_post_json(url, hdrs, payload, timeout=180)
            if code != 200 or not isinstance(body, dict):
                raise RuntimeError(f"Gemini error {code} on {job['id']}: {body}")
            parts = body.get("candidates", [{}])[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts)
            returned_model = body.get("modelVersion", cfg["model"])

        rec = {
            "id": job["id"],
            "prompt_sha256": job["prompt_sha256"],
            "requested_model": cfg["model"],
            "returned_model": returned_model,
            "revision": text,
            "output_sha256": sha_bytes(text.encode("utf8")),
            "raw": body,
        }
        save(path, rec)
        if idx % 15 == 0 or idx == len(jobs):
            print(f"[frontier_v2/{provider}] {idx}/{len(jobs)}", flush=True)


def analyze_hosted(provider: str) -> None:
    verify_lock()
    wave1, s3c, sg = load_all_cases()
    jobs = read(INPUT)
    dest = HERE / f"responses_{provider}"
    texts: dict[str, str] = {}
    models_seen: Counter[str] = Counter()
    for job in jobs:
        path = dest / (job["id"].replace("/", "_") + ".json")
        rec = read(path)
        if rec["prompt_sha256"] != job["prompt_sha256"] or rec["output_sha256"] != sha_bytes(rec["revision"].encode("utf8")):
            raise ValueError(f"Digest mismatch for {provider} {job['id']}")
        texts[job["id"]] = rec["revision"]
        models_seen[rec.get("returned_model", provider)] += 1
    summary = summarize_single_model(provider, texts, jobs, wave1, s3c, sg)
    summary["returned_models"] = dict(models_seen)
    save(HERE / f"result_{provider}.json", summary)
    print(json.dumps(summary, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["prepare", "offline-check", "run-phi-q8", "analyze-q8", "smoke-test", "estimate-cost", "collect", "analyze-hosted"],
    )
    p.add_argument("--provider", choices=list(HOSTED_PROVIDERS))
    p.add_argument("--owner-authorized-full-collection", action="store_true")
    args = p.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action == "offline-check":
        offline_check()
    elif args.action == "run-phi-q8":
        run_phi_q8()
    elif args.action == "analyze-q8":
        analyze_quantization_control()
    elif args.action == "smoke-test":
        smoke_test()
    elif args.action == "estimate-cost":
        estimate_cost()
    elif args.action == "collect":
        if not args.provider:
            p.error("--provider is required for collect")
        collect_hosted(args.provider, args.owner_authorized_full_collection)
    elif args.action == "analyze-hosted":
        if not args.provider:
            p.error("--provider is required for analyze-hosted")
        analyze_hosted(args.provider)


if __name__ == "__main__":
    main()
