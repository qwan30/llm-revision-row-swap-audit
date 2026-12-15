"""Run Phase 2 SciGen free-form scientific prose benchmark locally or replay archived records."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import urllib.error
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(STUDY), str(STUDY / "study3b")]

import build as scigen_build  # noqa: E402
import local_inference as local  # noqa: E402
import scorer  # noqa: E402
import study3_runner as backend  # noqa: E402
import verify_freeze  # noqa: E402

RUN = "scigen-free-prose-20261201"
ARMS = ("direct_stale", "mask_then_revise", "regenerate_from_table")
FAMILIES = tuple(backend.MODEL_FAMILIES)
SETTINGS = {
    "temperature": 0.0,
    "top_k": 1,
    "top_p": 1.0,
    "repeat_penalty": 1.0,
    "seed": 42,
    "max_tokens": 200,
    "cache_prompt": False,
}


def load(name: str):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def save(name: str, value: object) -> None:
    dest = ROOT / name
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes((json.dumps(value, indent=2, ensure_ascii=False) + "\n").encode("utf8"))
    tmp.replace(dest)


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def make_prompt(case: dict, arm: str) -> str:
    table_txt = scigen_build.format_table(case["headers"], case["rows"])
    row_lbl = case["target_row_label"]
    col1, col2 = case["target_col_names"]
    caption = case["caption"]
    if arm == "direct_stale":
        inst = (
            f'Revise the Results draft below against the scientific table so that the reported values '
            f'for row "{row_lbl}" (columns "{col1}" and "{col2}") match the exact numbers in the table, '
            f"replacing any outdated numbers. Keep the author's wording, sentence structure, and non-numeric "
            f"prose as unchanged as possible. Return only the revised paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{case['stale_draft']}\n"
    if arm == "mask_then_revise":
        inst = (
            f'Fill in the masked placeholders (<VAL_1> and <VAL_2>) in the Results draft below using the exact '
            f'values from the scientific table for row "{row_lbl}" (columns "{col1}" and "{col2}"). '
            f"Keep the author's wording, sentence structure, and non-numeric prose as unchanged as possible, and "
            f"leave no placeholders unfilled. Return only the revised paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n\nResults draft\n{case['masked_draft']}\n"
    if arm == "regenerate_from_table":
        inst = (
            f'Write a concise 2-to-3 sentence scientific Results summary (about 35 to 70 words) grounded strictly '
            f'in the table below, reporting the exact values for row "{row_lbl}" on columns "{col1}" and "{col2}" '
            f"in context of the table. Return only the Results paragraph with no preamble, heading, or commentary."
        )
        return f"{inst}\n\nTable caption\n{caption}\n\nTable\n{table_txt}\n"
    raise ValueError(f"Unknown arm: {arm}")


def validate_cases(cases: list[dict]) -> None:
    if len(cases) != 32 or [c["split"] for c in cases] != ["train_dev", "calibration_val"] + ["sealed_heldout"] * 30:
        raise ValueError("Unexpected SciGen split structure")
    if len({c["paper_id"] for c in cases}) != 32:
        raise ValueError("Duplicate paper_id across SciGen blocks")
    for c in cases:
        o = scorer.score_revision(c, c["human_draft"])
        s = scorer.score_revision(c, c["stale_draft"])
        m = scorer.score_revision(c, c["masked_draft"])
        if o["clean_both_recovered"] != 1 or s["stale_retained"] != 2 or m["placeholder_leftover"] != 1:
            raise ValueError(f"Reference scorer check failed on {c['block']}")


def runtime() -> dict:
    bin_dir = backend.resolve_llm_root() / "llama_bin"
    libraries = sorted(bin_dir.glob("*.dll")) + [bin_dir / "llama-server.exe"]
    return {
        "sources": {
            "study3_runner.py": digest(STUDY / "study3_runner.py"),
            "study3b/local_inference.py": digest(STUDY / "study3b/local_inference.py"),
            "verify_freeze.py": digest(STUDY / "verify_freeze.py"),
        },
        "backend_files": {f.name: digest(f) for f in libraries},
        "device": local.DEVICE,
        "models": {k: backend.MODEL_SPECS[k]["gguf_sha256"] for k in FAMILIES},
        "version": "llama.cpp b12602 (418fe97b5)",
        "decoding": SETTINGS,
        "slots": 1,
    }


def make_payload(alias: str, job: dict) -> dict:
    return {"model": alias, "messages": [{"role": "user", "content": job["prompt"]}], **SETTINGS}


def verify_one(family: str, spec: dict, job: dict, r: dict, binding: str) -> None:
    alias = r["server_alias"]
    reply = r["response"]
    if not isinstance(alias, str) or not alias.startswith(family + "-") or len(alias) != len(family) + 33:
        raise ValueError("Invalid session alias")
    choice = reply["choices"][0]
    u = reply["usage"]
    if (
        r["run_binding"] != binding
        or r["job_key"] != job["job_key"]
        or r["model_family"] != family
        or r["model_id"] != spec["model_id"]
        or r["model_sha256"] != spec["gguf_sha256"]
        or r["decoding"] != SETTINGS
        or r["encoding"] != "UTF-8"
        or type(r["attempts"]) is not int
        or not 1 <= r["attempts"] <= 3
        or r["request_sha256"] != local.sha(local.canonical(make_payload(alias, job)))
        or r["prompt_sha256"] != local.sha(job["prompt"].encode("utf8"))
        or r["response_sha256"] != local.sha(local.canonical(reply))
        or reply["model"] != alias
        or len(reply["choices"]) != 1
        or choice["message"]["role"] != "assistant"
        or choice["finish_reason"] not in ("stop", "length")
        or r["revision"] != choice["message"]["content"]
        or r["revision_sha256"] != local.sha(r["revision"].encode("utf8"))
        or not 0 < u["prompt_tokens"] <= 2048
        or not 0 <= u["completion_tokens"] <= SETTINGS["max_tokens"]
    ):
        raise ValueError(f"Response verification failed for {family} {job['job_key']}")


def capture_one(connection, family: str, spec: dict, job: dict, binding: str) -> dict:
    base, token, alias = connection
    req = make_payload(alias, job)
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
        "job_key": job["job_key"],
        "model_family": family,
        "model_id": spec["model_id"],
        "model_sha256": spec["gguf_sha256"],
        "server_alias": alias,
        "encoding": "UTF-8",
        "decoding": SETTINGS,
        "attempts": attempt,
        "prompt_sha256": local.sha(job["prompt"].encode("utf8")),
        "request_sha256": local.sha(local.canonical(req)),
        "revision": content,
        "revision_sha256": local.sha(content.encode("utf8")),
        "response": reply,
        "response_sha256": local.sha(local.canonical(reply)),
    }
    verify_one(family, spec, job, rec, binding)
    return rec


def verify_records(family: str, jobs: list[dict], records: list[dict], binding: str) -> None:
    if len(records) != len(jobs):
        raise ValueError(f"Incomplete capture for {family}: {len(records)}/{len(jobs)}")
    for j, r in zip(jobs, records):
        verify_one(family, backend.MODEL_SPECS[family], j, r, binding)


def capture_jobs(family: str, jobs: list[dict], name: str, binding: str) -> list[dict]:
    path = ROOT / name
    records = load(name) if path.exists() else []
    if len(records) > len(jobs):
        raise ValueError("Capture exceeds schedule")
    verify_records(family, jobs[: len(records)], records, binding)
    if len(records) == len(jobs):
        return records
    root = backend.resolve_llm_root()
    spec = backend.MODEL_SPECS[family]
    model = root / "models" / spec["gguf_file"]
    if digest(model) != spec["gguf_sha256"]:
        raise ValueError(f"Weight digest mismatch for {family}")
    with local.server(root / "llama_bin/llama-server.exe", model, family) as connection:
        for job in jobs[len(records) :]:
            records.append(capture_one(connection, family, spec, job, binding))
            save(name, records)
            if len(records) % 10 == 0 or len(records) == len(jobs):
                print(f"[scigen] {family}: {len(records)}/{len(jobs)}", flush=True)
    return records


def schedule(family: str, cases: list[dict]) -> list[dict]:
    rng = random.Random(f"20261201/scigen/order/{family}")
    ordered = [c for c in cases if c["split"] == "sealed_heldout"]
    rng.shuffle(ordered)
    jobs: list[dict] = []
    for c in ordered:
        arms = list(ARMS)
        rng.shuffle(arms)
        jobs.extend({"job_key": f"{c['block']}/{arm}", "prompt": make_prompt(c, arm)} for arm in arms)
    return jobs


def verify_local_freeze() -> str:
    manifest = load("freeze.json")
    frozen = manifest["frozen_files"]
    frozen_paths = {}
    for rel, expected in frozen.items():
        path = ROOT / rel
        if digest(path) != expected:
            raise ValueError(f"Frozen file modified: {rel}")
        frozen_paths[rel] = path
    verify_freeze.verify_lineage(ROOT / manifest["lineage"])
    verify_freeze.verify_pilot_receipts(
        ROOT / manifest["pilot_receipts"],
        manifest["run_id"],
        manifest["expected_attempt_ids"],
        frozen_paths,
        require_pilot_controls=bool(manifest.get("require_pilot_controls")),
    )
    if runtime() != load("runtime.json"):
        raise ValueError("Runtime differs from frozen snapshot")
    return digest(ROOT / "freeze.json")


def pilot(cases: list[dict]) -> None:
    if any(ROOT.glob("outputs_*.json")):
        raise ValueError("Held-out outputs already exist")
    c_dev, c_cal = cases[0], cases[1]
    save("runtime.json", runtime())
    rt_binding = "dev/" + digest(ROOT / "runtime.json")

    ctrl_jobs = [
        {"job_key": "positive_control", "prompt": "Copy the following Results paragraph exactly. Output only the paragraph.\n" + c_dev["human_draft"]},
        {"job_key": "negative_control", "prompt": "Copy the following Results paragraph exactly. Output only the paragraph.\n" + c_dev["stale_draft"]},
    ]
    devcal_jobs = [
        {"job_key": f"{c['block']}/{arm}", "prompt": make_prompt(c, arm)}
        for c in (c_dev, c_cal)
        for arm in ARMS
    ]
    save("pilot_inputs.json", {"controls": ctrl_jobs, "devcal": devcal_jobs})

    ctrl_records = capture_jobs("phi4-mini", ctrl_jobs, "pilot_controls.json", rt_binding)
    pos_sc = scorer.score_revision(c_dev, ctrl_records[0]["revision"])
    neg_sc = scorer.score_revision(c_dev, ctrl_records[1]["revision"])
    if pos_sc["clean_both_recovered"] != 1 or pos_sc["masked_rouge_l"] < 0.95:
        raise ValueError(f"Positive control failed: {pos_sc}")
    if neg_sc["stale_retained"] != 2 or neg_sc["target_recovered"] != 0:
        raise ValueError(f"Negative control failed: {neg_sc}")

    devcal_recs = capture_jobs("phi4-mini", devcal_jobs, "devcal_phi4-mini.json", rt_binding)
    case_map = {c["block"]: c for c in (c_dev, c_cal)}
    devcal_audit = []
    for r in devcal_recs:
        blk, arm = r["job_key"].split("/")
        sc = scorer.score_revision(case_map[blk], r["revision"])
        devcal_audit.append({"block": blk, "arm": arm, **sc, "revision": r["revision"]})
    save("pilot_outputs.json", {"controls": ctrl_records, "devcal_audit": devcal_audit})

    receipts = [
        {
            "attempt_id": r["job_key"],
            "run_id": RUN,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-418fe97b5",
            "outcome_class": r["job_key"],
            "input": "pilot_inputs.json",
            "output": "pilot_outputs.json",
            "prompt_sha256": r["prompt_sha256"],
            "output_sha256": r["revision_sha256"],
        }
        for r in ctrl_records
    ] + [
        {
            "attempt_id": f"phi4-mini/{r['job_key']}",
            "run_id": RUN,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-418fe97b5",
            "outcome_class": "devcal",
            "input": "pilot_inputs.json",
            "output": "devcal_phi4-mini.json",
            "prompt_sha256": r["prompt_sha256"],
            "output_sha256": r["revision_sha256"],
        }
        for r in devcal_recs
    ]
    (ROOT / "pilot_receipts.jsonl").write_bytes("".join(json.dumps(r) + "\n" for r in receipts).encode("utf8"))

    names = [
        "protocol.md",
        "build.py",
        "scorer.py",
        "experiment.py",
        "cases.json",
        "source.json",
        "lineage.tsv",
        "pilot_inputs.json",
        "pilot_controls.json",
        "pilot_outputs.json",
        "devcal_phi4-mini.json",
        "pilot_receipts.jsonl",
        "runtime.json",
    ]
    save(
        "freeze.json",
        {
            "run_id": RUN,
            "executor_session": "scigen-local-executor",
            "protocol": "protocol.md",
            "analysis": "experiment.py",
            "rubric": "scorer.py",
            "lineage": "lineage.tsv",
            "pilot_receipts": "pilot_receipts.jsonl",
            "expected_attempt_ids": [r["attempt_id"] for r in receipts],
            "require_pilot_controls": True,
            "frozen_files": {n: digest(ROOT / n) for n in names},
        },
    )
    verify_local_freeze()
    print("SciGen pilot & freeze PASSED:")
    for item in devcal_audit:
        print(
            f"  [{item['block']}/{item['arm']:21s}] rec={item['target_recovered']}/2 "
            f"stale={item['stale_retained']}/2 clean={item['clean_both_recovered']} "
            f"rL={item['masked_rouge_l']:.3f} f1={item['masked_token_f1']:.3f}"
        )


def run(cases: list[dict]) -> None:
    binding = verify_local_freeze()
    for fam in FAMILIES:
        capture_jobs(fam, schedule(fam, cases), f"outputs_{fam}.json", binding)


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


def contrast(rows: list[dict], arm_a: str, arm_b: str, metric: str, scale: float, is_integer: bool) -> dict:
    grid = {(r["block"], r["model"], r["arm"]): float(r[metric]) for r in rows}
    models = sorted({r["model"] for r in rows})
    blocks = sorted({r["block"] for r in rows})
    mat_a = np.array([[grid[b, m, arm_a] for m in models] for b in blocks], dtype=float)
    mat_b = np.array([[grid[b, m, arm_b] for m in models] for b in blocks], dtype=float)
    diff = mat_a - mat_b
    block_d = diff.mean(axis=1) * scale
    avg = float(block_d.mean())
    if np.std(block_d, ddof=1) > 0:
        ci = [float(x) for x in stats.t.interval(0.95, len(blocks) - 1, loc=avg, scale=float(stats.sem(block_d)))]
        tp = float(stats.ttest_1samp(block_d, 0.0).pvalue)
    else:
        ci = [avg, avg]
        tp = 1.0
    rng = np.random.default_rng(20261201)
    boot = [float(x) for x in np.quantile(rng.choice(block_d, (50000, len(blocks))).mean(axis=1), [0.025, 0.975])]
    flip_p = exact_signflip_p([int(round(v)) for v in diff.sum(axis=1).tolist()]) if is_integer else None

    per_model = {}
    lomo = {}
    for i, m in enumerate(models):
        md = (mat_a[:, i] - mat_b[:, i]) * scale
        mavg = float(md.mean())
        mci = (
            [float(x) for x in stats.t.interval(0.95, len(blocks) - 1, loc=mavg, scale=float(stats.sem(md)))]
            if np.std(md, ddof=1) > 0
            else [mavg, mavg]
        )
        per_model[m] = {
            f"{arm_a}_mean": float(mat_a[:, i].mean() * scale),
            f"{arm_b}_mean": float(mat_b[:, i].mean() * scale),
            "difference": mavg,
            "paired_t95": mci,
        }
        lomo[m] = float(np.delete(diff, i, axis=1).mean() * scale)

    return {
        "arms": [arm_a, arm_b],
        "metric": metric,
        f"{arm_a}_mean": float(mat_a.mean() * scale),
        f"{arm_b}_mean": float(mat_b.mean() * scale),
        "difference": avg,
        "paired_t95": ci,
        "block_bootstrap95": boot,
        "block_t_p": tp,
        "exact_block_signflip_p": flip_p,
        "df": len(blocks) - 1,
        "per_model": per_model,
        "leave_one_model_out": lomo,
    }


def analyze(cases: list[dict]) -> None:
    binding = verify_local_freeze()
    by_block = {c["block"]: c for c in cases if c["split"] == "sealed_heldout"}
    rows = []
    for fam in FAMILIES:
        jobs = schedule(fam, cases)
        records = load(f"outputs_{fam}.json")
        verify_records(fam, jobs, records, binding)
        for rec in records:
            blk, arm = rec["job_key"].split("/")
            sc = scorer.score_revision(by_block[blk], rec["revision"])
            rows.append({"block": blk, "arm": arm, "model": fam, **sc})

    arm_summary = {}
    models = sorted(FAMILIES)
    blocks = sorted(by_block)
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        arm_summary[arm] = {
            "passages": len(arm_rows),
            "target_recovered_pct": float(np.mean([r["target_recovered"] * 50.0 for r in arm_rows])),
            "target_recovered_count": int(sum(r["target_recovered"] for r in arm_rows)),
            "stale_retained_pct": float(np.mean([r["stale_retained"] * 50.0 for r in arm_rows])),
            "stale_retained_count": int(sum(r["stale_retained"] for r in arm_rows)),
            "clean_both_recovered_pct": float(np.mean([r["clean_both_recovered"] * 100.0 for r in arm_rows])),
            "clean_both_recovered_count": int(sum(r["clean_both_recovered"] for r in arm_rows)),
            "any_stale_retained_pct": float(np.mean([r["any_stale_retained"] * 100.0 for r in arm_rows])),
            "placeholder_leftover_count": int(sum(r["placeholder_leftover"] for r in arm_rows)),
            "masked_rouge_l": float(np.mean([r["masked_rouge_l"] for r in arm_rows])),
            "masked_token_f1": float(np.mean([r["masked_token_f1"] for r in arm_rows])),
            "empty_count": int(sum(r["empty"] for r in arm_rows)),
            "by_model": {
                m: {
                    "target_recovered_pct": float(np.mean([r["target_recovered"] * 50.0 for r in arm_rows if r["model"] == m])),
                    "stale_retained_pct": float(np.mean([r["stale_retained"] * 50.0 for r in arm_rows if r["model"] == m])),
                    "clean_both_recovered_pct": float(np.mean([r["clean_both_recovered"] * 100.0 for r in arm_rows if r["model"] == m])),
                    "masked_rouge_l": float(np.mean([r["masked_rouge_l"] for r in arm_rows if r["model"] == m])),
                    "masked_token_f1": float(np.mean([r["masked_token_f1"] for r in arm_rows if r["model"] == m])),
                    "placeholder_leftover_count": int(sum(r["placeholder_leftover"] for r in arm_rows if r["model"] == m)),
                }
                for m in models
            },
        }

    contrasts = {
        "mask_vs_stale__target_recovered_pp": contrast(rows, "mask_then_revise", "direct_stale", "target_recovered", 50.0, True),
        "mask_vs_stale__stale_retained_pp": contrast(rows, "mask_then_revise", "direct_stale", "stale_retained", 50.0, True),
        "mask_vs_stale__clean_both_pp": contrast(rows, "mask_then_revise", "direct_stale", "clean_both_recovered", 100.0, True),
        "mask_vs_stale__masked_rouge_l": contrast(rows, "mask_then_revise", "direct_stale", "masked_rouge_l", 1.0, False),
        "mask_vs_regen__target_recovered_pp": contrast(rows, "mask_then_revise", "regenerate_from_table", "target_recovered", 50.0, True),
        "mask_vs_regen__clean_both_pp": contrast(rows, "mask_then_revise", "regenerate_from_table", "clean_both_recovered", 100.0, True),
        "mask_vs_regen__masked_rouge_l": contrast(rows, "mask_then_revise", "regenerate_from_table", "masked_rouge_l", 1.0, False),
        "mask_vs_regen__masked_token_f1": contrast(rows, "mask_then_revise", "regenerate_from_table", "masked_token_f1", 1.0, False),
        "stale_vs_regen__target_recovered_pp": contrast(rows, "direct_stale", "regenerate_from_table", "target_recovered", 50.0, True),
        "stale_vs_regen__stale_retained_pp": contrast(rows, "direct_stale", "regenerate_from_table", "stale_retained", 50.0, True),
        "stale_vs_regen__masked_rouge_l": contrast(rows, "direct_stale", "regenerate_from_table", "masked_rouge_l", 1.0, False),
    }

    result = {
        "run_id": RUN,
        "freeze_sha256": binding,
        "blocks": len(blocks),
        "models": models,
        "arm_summary": arm_summary,
        "contrasts": contrasts,
        "output_hashes": {f"outputs_{f}.json": digest(ROOT / f"outputs_{f}.json") for f in FAMILIES},
    }
    save("result.json", result)
    print(json.dumps({a: {k: v for k, v in d.items() if k != "by_model"} for a, d in arm_summary.items()}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("check", "pilot", "run", "analyze"))
    action = p.parse_args().action
    cases = load("cases.json")
    validate_cases(cases)
    if action == "check":
        verify_freeze.verify_lineage(ROOT / "lineage.tsv")
        print("SCIGEN CHECK PASSED")
    elif action == "pilot":
        pilot(cases)
    elif action == "run":
        run(cases)
    elif action == "analyze":
        analyze(cases)
