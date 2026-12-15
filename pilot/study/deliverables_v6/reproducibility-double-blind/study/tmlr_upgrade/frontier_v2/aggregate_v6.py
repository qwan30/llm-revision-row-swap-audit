"""Replay matched Wave 1, Study 3C and SciGen contrasts from frozen response text."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np

import frontier_v2 as f


LOCAL = {"qwen2.5-7b": "Qwen", "llama3.1-8b": "Llama", "mistral-7b": "Mistral",
         "phi4-mini": "Phi", "phi4-mini-q8": "Phi"}
ENDPOINTS = {"wave1": ("target_error", "stale", "placeholder"),
             "study3c": ("target_slot_stale", "present", "absent"),
             "scigen": ("stale_retained", "mask_then_revise", "direct_stale")}
EARLIER_Q8_BINDING = "ab7a44072ead969b284df292a209b9df233e28f2ffb60a7659de367881d1627b"
BOOTSTRAP_SEED = 20261202
DRAWS = 20000


def require_complete(rows, expected):
    indexed = dict(rows)
    if len(rows) != len(indexed) or set(indexed) != set(expected):
        raise ValueError("Response IDs are duplicated, missing, or outside the frozen prompt set")
    return indexed


def local_response(config, job, rec, spec):
    text = rec["revision"]
    if (rec["model_family"] != config or rec["model_sha256"] != spec["gguf_sha256"]
            or rec["model_id"] != spec["model_id"] or rec["prompt_sha256"] != job["prompt_sha256"]
            or rec["revision_sha256"] != f.sha_bytes(text.encode("utf8"))):
        raise ValueError(f"Local model, prompt or text mismatch for {config} {job['id']}")
    finish = None
    if config == "phi4-mini-q8" or job["study"] != "wave1":
        alias, raw = rec["server_alias"], rec["response"]
        request = {"model": alias, "messages": [{"role": "user", "content": job["prompt"]}], **rec["decoding"]}
        expected_decoding = {**f.local.SETTINGS, "max_tokens": job["max_tokens"]}
        if (rec["request_sha256"] != f.local.sha(f.local.canonical(request))
                or rec["response_sha256"] != f.local.sha(f.local.canonical(raw))
                or rec["decoding"] != expected_decoding or raw["model"] != alias or len(raw["choices"]) != 1
                or raw["choices"][0]["message"]["content"] != text):
            raise ValueError(f"Local raw response disagrees with revision or frozen request for {job['id']}")
        finish = raw["choices"][0]["finish_reason"]
        if finish not in {"stop", "length"}:
            raise ValueError(f"Unknown local finish reason for {job['id']}")
    return {"text": text, "finish": finish, "binding": rec.get("run_binding")}


def hosted_files(dest: Path, expected):
    paths = sorted(dest.glob("*.json"))
    if not paths:
        return {}
    jobs_by_name = {key.replace("/", "_") + ".json": key for key in expected}
    if {p.name for p in paths} != set(jobs_by_name):
        raise ValueError(f"Incomplete or unexpected response files for {dest.name}")
    return {jobs_by_name[p.name]: p for p in paths}


def hosted_response(provider, job, rec):
    raw, text = rec["raw"], rec["revision"]
    if (rec["id"] != job["id"] or rec["requested_model"] != provider
            or rec["prompt_sha256"] != job["prompt_sha256"]
            or rec["output_sha256"] != f.sha_bytes(text.encode("utf8"))):
        raise ValueError(f"Hosted response identity or digest mismatch for {provider} {job['id']}")
    if f.HOSTED_PROVIDERS[provider]["vendor"] == "deepseek":
        choice, usage = raw["choices"][0], raw["usage"]
        content = choice["message"]["content"] or ""
        model, finish = raw["model"], choice["finish_reason"]
        tokens = [usage["prompt_tokens"], usage["completion_tokens"], usage["total_tokens"]]
    else:
        choice, usage = raw["candidates"][0], raw["usageMetadata"]
        parts = choice.get("content", {}).get("parts", [])
        if any(p.get("thought") for p in parts):
            raise ValueError(f"Visible reasoning needs separate scoring for {provider} {job['id']}")
        content = "".join(p.get("text", "") for p in parts)
        model, finish = raw["modelVersion"], choice["finishReason"]
        total, prompt = usage["totalTokenCount"], usage["promptTokenCount"]
        tokens = [prompt, total - prompt, total]
    if (not model or rec["returned_model"] != model or content != text or not finish
            or any(type(v) is not int or v < 0 for v in tokens) or tokens[2] != sum(tokens[:2])):
        raise ValueError(f"Hosted usage, text or returned model mismatch for {provider} {job['id']}")
    return {"text": text, "finish": finish, "model": model, "tokens": tokens}


def summarize_pairs(study, a, b):
    metric, arm_a, arm_b = ENDPOINTS[study]
    if len(a) != 30 or len(b) != 30 or any(v not in (0, 1, 2) for v in [*a, *b]):
        raise ValueError(f"Expected two target counts in each of 30 complete pairs for {study}")
    differences = np.array(a) - np.array(b)
    delta_pp = differences * 50.0
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boots = rng.choice(delta_pp, size=(DRAWS, len(delta_pp)), replace=True).mean(axis=1)
    return {"endpoint": metric, "arm_a": arm_a, "arm_b": arm_b, "n_blocks": len(a),
            "arm_a_pct": float(np.mean(a) * 50), "arm_b_pct": float(np.mean(b) * 50),
            "difference_pp": float(np.mean(delta_pp)),
            "paired_bootstrap_95_pp": np.quantile(boots, [0.025, 0.975]).tolist(),
            "exact_signflip_p": f.exact_signflip_p(differences.tolist())}


def holm(values):
    adjusted = [0.0] * len(values)
    previous = 0.0
    for rank, idx in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        previous = max(previous, min(1.0, values[idx] * (len(values) - rank)))
        adjusted[idx] = previous
    return adjusted


def summarize(responses, jobs, cases):
    quality = {"finish_reasons": {}, "nonstandard_finish_ids": [], "empty_revision_ids": [],
               "missing_finish_by_study": {}, "freeze_binding_by_study": {}}
    contrasts = {}
    for study, (metric, arm_a, arm_b) in ENDPOINTS.items():
        arm_counts = {arm_a: {}, arm_b: {}}
        binds = Counter()
        for key, job in jobs.items():
            if job["study"] != study:
                continue
            obs = responses[key]
            count = f.score_job(job, obs["text"], *cases)[metric]
            arm_counts[job["arm"]][job["block"]] = count
            reason = obs["finish"] or "unrecorded"
            quality["finish_reasons"][reason] = quality["finish_reasons"].get(reason, 0) + 1
            if reason == "unrecorded":
                quality["missing_finish_by_study"][study] = quality["missing_finish_by_study"].get(study, 0) + 1
            elif reason.lower() != "stop":
                quality["nonstandard_finish_ids"].append(key)
            if not obs["text"].strip():
                quality["empty_revision_ids"].append(key)
            if obs.get("binding"):
                binds[obs["binding"]] += 1
        quality["freeze_binding_by_study"][study] = dict(binds)
        a, b = arm_counts[arm_a], arm_counts[arm_b]
        if a.keys() != b.keys():
            raise ValueError(f"Unpaired blocks in {study}")
        blocks = sorted(a)
        contrasts[study] = summarize_pairs(study, [a[k] for k in blocks], [b[k] for k in blocks])
    return {"n_responses": len(responses), "quality": quality, "contrasts": contrasts}


def build():
    lock = f.verify_lock()
    paths = {f.INPUT, f.LOCK, f.HERE / "protocol.md", f.HERE / "frontier_v2.py", Path(__file__),
             *(f.STUDY / p for p in lock["analysis_inputs"])}
    rows = f.read(f.INPUT)
    jobs = require_complete([(j["id"], j) for j in rows], {j["id"] for j in rows})
    if (len(jobs) != 180 or any(f.sha_bytes(j["prompt"].encode("utf8")) != j["prompt_sha256"]
            or j["id"] != "/".join((j["study"], j["block"], j["arm"])) for j in rows)):
        raise ValueError("Frozen prompt text or IDs differ from the matched 180-prompt design")
    cases, configs, hosted = f.load_all_cases(), {}, {}
    wave_path = f.STUDY / "evidence/v5_prospective/heldout_raw_generations_v5.json"
    paths.add(wave_path)
    wave = f.read(wave_path)
    for name, family in LOCAL.items():
        records = []
        if name == "phi4-mini-q8":
            spec = f.PHI_Q8_SPEC
            path = f.HERE / "outputs_phi4-mini-q8.json"
            paths.add(path)
            records = [(r["job_key"], r) for r in f.read(path)]
        else:
            spec = f.study3_runner.MODEL_SPECS[name]
            for key, rec in wave.items():
                prefix, block, arm, source_model = key.split("::")
                if prefix != "S3" or key != rec["job_key"] or source_model != rec["model_family"]:
                    raise ValueError(f"Unexpected archived Wave 1 response identity {key}")
                if source_model == name:
                    records.append((f"wave1/{block}/{arm}", rec))
            for study, folder in [("study3c", "study3c"), ("scigen", "external_prose")]:
                path = f.UPGRADE / folder / f"outputs_{name}.json"
                manifest = path.parent / "freeze.json"
                paths.update([path, manifest])
                binding = f.sha_file(manifest)
                for rec in f.read(path):
                    if study == "scigen" and rec["job_key"].endswith("/regenerate_from_table"):
                        continue
                    if rec["run_binding"] != binding:
                        raise ValueError(f"Source freeze mismatch for {name} {rec['job_key']}")
                    records.append((study + "/" + rec["job_key"], rec))
        indexed = require_complete(records, jobs)
        responses = {key: local_response(name, jobs[key], rec, spec) for key, rec in indexed.items()}
        if name == "phi4-mini-q8":
            current = f.sha_file(f.LOCK)
            for key, obs in responses.items():
                expected = current if jobs[key]["study"] == "study3c" else EARLIER_Q8_BINDING
                if obs["binding"] != expected:
                    raise ValueError(f"Unexpected archived Q8 run binding for {key}")
        configs[name] = {"family": family, "quantization": "Q8_0" if name.endswith("-q8") else "Q4_K_M",
                         **summarize(responses, jobs, cases)}
    for provider, settings in f.HOSTED_PROVIDERS.items():
        files = hosted_files(f.HERE / f"responses_{provider}", jobs)
        hosted[provider] = {"status": "complete" if files else "absent", "n_responses": len(files),
                            "actual_cost_usd": None}
        if not files:
            continue
        paths.update(files.values())
        responses = {k: hosted_response(provider, jobs[k], f.read(p)) for k, p in files.items()}
        hosted[provider].update(
            returned_models=dict(Counter(o["model"] for o in responses.values())),
            token_usage=dict(zip(["input", "non_input", "total"],
                                 map(sum, zip(*(v["tokens"] for v in responses.values()))))),
            cost_note="Provider token usage is recorded. No billing ledger is bound.")
        configs[provider] = {"family": settings["vendor"], "quantization": None, **summarize(responses, jobs, cases)}
    for names, family_size in [(list(LOCAL), len(LOCAL)), ([p for p in hosted if p in configs], len(hosted))]:
        family = [v for k in names for v in configs[k]["contrasts"].values()]
        p_values = [v["exact_signflip_p"] for v in family]
        adjusted = holm(p_values + [1.0] * (family_size * len(ENDPOINTS) - len(family)))
        for contrast, value in zip(family, adjusted):
            contrast["holm_p"] = value
    return {
        "study": "Matched numeric endpoints by model and quantization",
        "analysis_status": "exploratory_post_hoc",
        "inference": {"paired_unit": "block within study; 30 per contrast; two targets per arm",
                      "bootstrap": "percentile 95% of mean paired risk difference in percentage points",
                      "seed": BOOTSTRAP_SEED, "draws": DRAWS,
                      "holm": "Local family of 15 tests and separate hosted family of 12. Unobserved hosted tests take p=1 for adjustment only."},
        "q8_provenance": "Wave 1 and SciGen carry an earlier run binding (120 responses). Historical manifest bytes were unavailable. Study 3C carries the available manifest (60 responses). Prompt and revision hashes match all 180.",
        "configurations": configs, "hosted": hosted,
        "input_sha256": {p.relative_to(f.STUDY).as_posix(): f.sha_file(p) for p in sorted(paths)},
    }


if __name__ == "__main__":
    report = build()
    target = f.HERE / "frontier_aggregate_v6.json"
    f.save(target, report)
    print(f"{len(report['configurations'])} complete configurations; wrote {target.name}")
