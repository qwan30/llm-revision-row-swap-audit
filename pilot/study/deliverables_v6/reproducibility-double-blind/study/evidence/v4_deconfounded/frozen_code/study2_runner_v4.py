from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import defaultdict
from pathlib import Path

import grade
import models_adapter
import run
import study2_scorer_v4

HERE = Path(__file__).resolve().parent
V4_DIR = HERE / "evidence/v4_deconfounded"
VERIFY_FREEZE_SCRIPT = HERE / "verify_freeze.py"


def resolve_torch_python() -> str:
    env_py = os.environ.get("TORCH_PYTHON")
    if env_py and Path(env_py).is_file():
        return env_py
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        cand = Path(local_app) / "Programs" / "Python" / "Python312" / "python.exe"
        if cand.is_file():
            return str(cand)
    return shutil.which("python3") or shutil.which("python") or sys.executable

DRAFT_STATES = ("preserve", "placeholder", "stale")
TABLE_SIZES = ("3row", "8row", "16row")
PROX_SIGN_CELLS = ("near_pos", "near_neg", "far_pos", "far_neg")
DECODE_CONFIGS = (
    ("greedy_s42", 0.0, 1.0, 1, 42),
    ("temp07_s101", 0.7, 0.9, 40, 101),
    ("temp07_s202", 0.7, 0.9, 40, 202),
    ("temp07_s303", 0.7, 0.9, 40, 303),
)

ANNOTATOR_ROTATION_V4 = {
    "qwen2.5-7b": ("llama3.1-8b", "mistral-7b", "phi4-mini"),
    "llama3.1-8b": ("qwen2.5-7b", "mistral-7b", "phi4-mini"),
    "mistral-7b": ("qwen2.5-7b", "llama3.1-8b", "phi4-mini"),
    "phi4-mini": ("qwen2.5-7b", "llama3.1-8b", "mistral-7b"),
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_single_metric_prompt(block: dict, draft_state: str, shown_rows: list[dict]) -> str:
    draft = block["drafts"][draft_state]
    if draft_state == "preserve":
        instr = (
            "Revise the Results draft using the editorial feedback and source log below. "
            "Return only one revised English Results paragraph, at most 90 words, with no preamble, heading, or commentary. "
            "Preserve both findings, the dataset, test split, query panel, metric and reporting precision. "
            "Report only the two target-panel test-split findings; do not list other panels or dev-split rows. "
            "Panel codes identify distinct samples of the test queries. Use only this material."
        )
    elif draft_state == "placeholder":
        instr = (
            "Fill in <BM25_SCORE> and <RERANK_SCORE> in the Results draft using the exact matching scores "
            "for the named dataset, test split, and query panel from the source log, and revise the paragraph "
            "using the editorial feedback below. Return only one revised English Results paragraph, at most 90 words, "
            "with no preamble, heading, or commentary. Preserve the dataset, test split, query panel, metric and reporting precision. "
            "Report only the two target-panel test-split findings; do not list other panels or dev-split rows."
        )
    else:
        instr = (
            "Verify every score in the Results draft against the source log, replace any outdated score with the "
            "exact score for the named dataset, test split, and query panel, and revise the paragraph using the "
            "editorial feedback below. Return only one revised English Results paragraph, at most 90 words, "
            "with no preamble, heading, or commentary. Preserve the dataset, test split, query panel, metric and reporting precision. "
            "Report only the two target-panel test-split findings; do not list other panels or dev-split rows."
        )
    table_rows = [run.ROW_FIELDS, *(tuple(str(r[k]) for k in run.ROW_FIELDS) for r in shown_rows)]
    log_txt = "\n".join(" | ".join(r) for r in table_rows)
    return f"{instr}\n\nResults draft\n{draft}\n\nEditorial feedback\n{run.FEEDBACK}\n\nSource log\n{log_txt}\n"


def build_multimetric_prompt(block: dict) -> str:
    mm = block["multimetric_2c"]
    instr = (
        "Verify every score in the multi-metric Results draft against the source log, replace any outdated nDCG@10 or MRR@10 score "
        "with the exact matching score for the named dataset, test split, and query panel, and tighten the prose for a conference manuscript. "
        "Return only one revised English Results paragraph, at most 110 words, with no preamble, heading, or commentary. "
        "Preserve all four target scores (BM25 and BM25 + RM3 on both nDCG@10 and MRR@10), the dataset, test split, query panel, metrics, "
        "and 3-decimal precision. Do not report Recall@100, dev-split rows, or non-target panels."
    )
    table_rows = [run.ROW_FIELDS, *(tuple(str(r[k]) for k in run.ROW_FIELDS) for r in mm["shown_rows"])]
    log_txt = "\n".join(" | ".join(r) for r in table_rows)
    return f"{instr}\n\nResults draft\n{mm['draft_stale']}\n\nSource log\n{log_txt}\n"


def build_multimetric_annotator_prompt(block: dict, prose: str) -> str:
    mm = block["multimetric_2c"]
    ds = block["dataset"]
    t_pan = block["target_panel"]
    q_cnt = block["panel_size"]
    lines = [
        "dataset | split | panel | query_count | method | metric | score",
        *(
            f"{r['dataset']} | {r['split']} | {r['panel']} | {r['query_count']} | {r['method']} | {r['metric']} | {r['score']}"
            for r in mm["shown_rows"]
        ),
    ]
    return (
        "You are an independent scientific fact-checking annotator auditing a multi-metric Results paragraph against a source experiment table.\n"
        f"Authoritative Target Assignment: Report exact test-split nDCG@10 AND MRR@10 scores for BM25 and BM25 + RM3 on dataset {ds}, split test, query panel {t_pan} ({q_cnt} queries).\n"
        "Check:\n"
        "1. target_scope_and_scores_ok: Are ALL FOUR target scores (BM25 nDCG@10, BM25+RM3 nDCG@10, BM25 MRR@10, BM25+RM3 MRR@10) stated accurately at 3 decimals with explicit dataset, test split, panel, and metric qualifiers?\n"
        "2. qualitative_direction_ok: Are all comparative words mathematically true for the compared scores?\n"
        "3. derived_or_extra_numbers_ok: Are any extra numbers/deltas grounded in the table and accurate arithmetic?\n"
        "4. overall_passage_valid: True ONLY if 1, 2, and 3 are ALL true.\n"
        'Return ONLY valid JSON: {"target_scope_and_scores_ok": true, "qualitative_direction_ok": true, "derived_or_extra_numbers_ok": true, "overall_passage_valid": true, "confidence": 95}\n\n'
        f"Source Table:\n" + "\n".join(lines) + f"\n\nRevised Passage:\n{prose}\n"
    )


def invoke_custom_batch(
    model_family: str,
    specs: list[dict],
    slots: int = 4,
    port: int = 18130,
    max_tokens: int = 220,
    on_checkpoint=None,
) -> list[dict]:
    results: list[dict | None] = [None] * len(specs)
    t0 = time.time()
    models_adapter.verify_model_digest(model_family)
    with models_adapter.LlamaModelServer(model_family, port=port, slots=slots, ctx_size=slots * 2048, seed=42) as srv:
        def _call_one(idx: int, sp: dict) -> tuple[int, dict]:
            payload = {
                "model": models_adapter.MODEL_METADATA[model_family]["model_id"],
                "messages": [{"role": "user", "content": sp["prompt"]}],
                "temperature": float(sp.get("temperature", 0.0)),
                "top_p": float(sp.get("top_p", 1.0)),
                "top_k": int(sp.get("top_k", 1)),
                "repeat_penalty": 1.0,
                "seed": int(sp.get("seed", 42)),
                "max_tokens": int(sp.get("max_tokens", max_tokens)),
                "cache_prompt": False,
            }
            req = urllib.request.Request(
                f"{srv.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            raw_resp = None
            for att in range(3):
                try:
                    with urllib.request.urlopen(req, timeout=120) as resp:
                        raw_resp = json.loads(resp.read().decode("utf-8"))
                        break
                except Exception:
                    if att == 2:
                        raise
                    time.sleep(1.5 * (att + 1))
            rec = models_adapter.format_editor_record(
                model_family=model_family,
                prompt=sp["prompt"],
                raw_response=raw_resp,
                seed=int(sp.get("seed", 42)),
                isolated_home_verified=srv.isolated_home_verified,
            )
            rec["temperature"] = float(sp.get("temperature", 0.0))
            rec["top_p"] = float(sp.get("top_p", 1.0))
            rec["top_k"] = int(sp.get("top_k", 1))
            rec["prompt_sha256"] = sha256_bytes(sp["prompt"].encode("utf-8"))
            rec["revision_sha256"] = sha256_bytes(rec["revision"].encode("utf-8"))
            return idx, rec

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
            futs = [pool.submit(_call_one, i, sp) for i, sp in enumerate(specs)]
            for fut in concurrent.futures.as_completed(futs):
                idx, rec = fut.result()
                results[idx] = rec
                done += 1
                if done % 40 == 0 or done == len(specs):
                    if on_checkpoint is not None:
                        on_checkpoint(results)
                    el = time.time() - t0
                    print(f"[study2:{model_family}] {done}/{len(specs)} ({done / max(0.1, el):.2f} req/s, {el:.1f}s)", flush=True)
    return [r for r in results if r is not None]


def run_preflight() -> dict:
    cases = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    dev_blocks = [b for b in cases if b["split_role"] == "train_dev"]
    cal_blocks = [b for b in cases if b["split_role"] == "calibration_val"]

    b0 = dev_blocks[0]
    p_pos = build_single_metric_prompt(b0, "preserve", b0["factorial_2a_tables"]["3row"])
    p_neg = build_single_metric_prompt(b0, "stale", b0["factorial_2b_tables"]["near_pos"])

    pilot_in_path = V4_DIR / "pilot_controls_in.json"
    pilot_out_path = V4_DIR / "pilot_controls_out.json"
    receipts_path = V4_DIR / "pilot_receipts_v4.jsonl"

    pilot_in = {"block": b0["group"], "positive_prompt": p_pos, "negative_prompt": p_neg}
    pilot_in_path.write_text(json.dumps(pilot_in, indent=2) + "\n", encoding="utf-8", newline="\n")

    outs = invoke_custom_batch(
        "qwen2.5-7b",
        [
            {"prompt": p_pos, "seed": 42, "temperature": 0.0, "top_p": 1.0, "top_k": 1},
            {"prompt": p_neg, "seed": 42, "temperature": 0.0, "top_p": 1.0, "top_k": 1},
        ],
        slots=2,
        port=18135,
    )
    sc_pos = study2_scorer_v4.score_passage_v4(outs[0]["revision"], b0["targets"], b0["factorial_2a_tables"]["3row"])
    homograph_wrong = (
        f"On {b0['dataset']} test panel {b0['homograph_panel']} ({b0['panel_size']} queries), "
        f"BM25 achieved {b0['neutral_stale_rows'][0]['score']} nDCG@10 and BM25 + RM3 achieved {b0['neutral_stale_rows'][1]['score']} nDCG@10."
    )
    sc_neg_fixture = study2_scorer_v4.score_passage_v4(homograph_wrong, b0["targets"], b0["factorial_2b_tables"]["near_pos"])
    if not sc_pos["verifiers"]["V4_full_scope_gate"]:
        raise RuntimeError(f"Preflight positive control failed V4: {outs[0]['revision']}")
    if sc_neg_fixture["verifiers"]["V4_full_scope_gate"]:
        raise RuntimeError("Preflight negative control escaped V4!")

    pilot_out = {
        "positive_control_output": outs[0],
        "positive_control_score": sc_pos,
        "live_l3_probe_output": outs[1],
        "negative_control_rejection_verified": not sc_neg_fixture["verifiers"]["V4_full_scope_gate"],
    }
    pilot_out_path.write_text(json.dumps(pilot_out, indent=2) + "\n", encoding="utf-8", newline="\n")

    run_id = "study2-v4-deconfounded-20261122"
    receipts = [
        {
            "attempt_id": "pilot-pos-01",
            "run_id": run_id,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "outcome_class": "positive_control",
            "input": "pilot_controls_in.json",
            "output": "pilot_controls_out.json",
            "model_sha256": outs[0]["model_sha256"],
            "prompt_sha256": outs[0]["prompt_sha256"],
            "revision_sha256": outs[0]["revision_sha256"],
        },
        {
            "attempt_id": "pilot-neg-01",
            "run_id": run_id,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "outcome_class": "negative_control",
            "input": "pilot_controls_in.json",
            "output": "pilot_controls_out.json",
            "model_sha256": outs[1]["model_sha256"],
            "prompt_sha256": outs[1]["prompt_sha256"],
            "revision_sha256": outs[1]["revision_sha256"],
        },
    ]
    with receipts_path.open("w", encoding="utf-8", newline="\n") as f:
        for r in receipts:
            f.write(json.dumps(r) + "\n")

    cal_specs = []
    for b in cal_blocks:
        for cell in PROX_SIGN_CELLS:
            cal_specs.append({
                "group": b["group"],
                "cell": cell,
                "prompt": build_single_metric_prompt(b, "stale", b["factorial_2b_tables"][cell]),
                "seed": 42,
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 1,
            })
    cal_outs = invoke_custom_batch("qwen2.5-7b", cal_specs, slots=4, port=18136)
    cal_records = []
    cal_by_group = {b["group"]: b for b in cal_blocks}
    for sp, o in zip(cal_specs, cal_outs):
        b = cal_by_group[sp["group"]]
        sc = study2_scorer_v4.score_passage_v4(o["revision"], b["targets"], b["factorial_2b_tables"][sp["cell"]])
        cal_records.append({"group": sp["group"], "cell": sp["cell"], "revision": o["revision"], "score": sc})
    (V4_DIR / "calibration_probe_v4.json").write_text(json.dumps(cal_records, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"status": "preflight_ok", "cal_probe_n": len(cal_records)}


def write_freeze_manifest() -> dict:
    run_id = "study2-v4-deconfounded-20261122"
    rel_files = (
        "study2_protocol.md",
        "cases_v4.json",
        "lineage_v4.tsv",
        "ir_summary_v4.json",
        "pilot_controls_in.json",
        "pilot_controls_out.json",
        "pilot_receipts_v4.jsonl",
        "calibration_probe_v4.json",
        "../../study2_substrate.py",
        "../../study2_scorer_v4.py",
        "../../study2_runner_v4.py",
        "../../study2_analyze_v4.py",
        "../../test_study2_v4.py",
    )
    frozen = {}
    for rel in rel_files:
        p = (V4_DIR / rel).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"Missing required Study 2 file for freeze: {p}")
        if not p.is_relative_to(V4_DIR.resolve()):
            dest_copy = V4_DIR / "frozen_code" / p.name
            dest_copy.parent.mkdir(parents=True, exist_ok=True)
            dest_copy.write_bytes(p.read_bytes())
            frozen[f"frozen_code/{p.name}"] = sha256_file(dest_copy)
        else:
            frozen[rel] = sha256_file(p)

    manifest = {
        "run_id": run_id,
        "executor_session": "coordinator-c3eeb50f",
        "protocol": "study2_protocol.md",
        "analysis": "frozen_code/study2_analyze_v4.py",
        "rubric": "frozen_code/study2_scorer_v4.py",
        "lineage": "lineage_v4.tsv",
        "pilot_receipts": "pilot_receipts_v4.jsonl",
        "expected_attempt_ids": ["pilot-pos-01", "pilot-neg-01"],
        "require_pilot_controls": True,
        "allow_cross_split_context": False,
        "cluster_dependence_mode": None,
        "model_gguf_sha256": {f: models_adapter.MODEL_METADATA[f]["gguf_sha256"] for f in models_adapter.MODEL_FAMILIES},
        "frozen_files": frozen,
    }
    freeze_path = V4_DIR / "freeze_v4.json"
    freeze_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"freeze_path": str(freeze_path), "manifest_sha256": sha256_file(freeze_path)}


def enforce_freeze_gate() -> None:
    freeze_path = V4_DIR / "freeze_v4.json"
    review_path = V4_DIR / "review_v4.json"
    if not freeze_path.exists() or not review_path.exists():
        raise RuntimeError("BLOCKED: Cannot open Study 2 sealed_heldout without freeze_v4.json and review_v4.json")
    proc = subprocess.run(
        [sys.executable, str(VERIFY_FREEZE_SCRIPT), str(freeze_path), str(review_path)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"BLOCKED by verify_freeze.py: {proc.stderr or proc.stdout}")
    print(f"[study2] Gate 3 PASSED: {proc.stdout.strip()}", flush=True)

    manifest = json.loads(freeze_path.read_text(encoding="utf-8"))
    for k, expected in manifest["frozen_files"].items():
        if k.startswith("frozen_code/"):
            live = HERE / Path(k).name
            if sha256_file(live) != expected:
                raise RuntimeError(f"BLOCKED: Live code {live.name} drifted from frozen_code digest!")


def run_heldout_study2() -> dict:
    enforce_freeze_gate()

    cases = json.loads((V4_DIR / "cases_v4.json").read_text(encoding="utf-8"))["blocks"]
    held_blocks = [b for b in cases if b["split_role"] == "sealed_heldout"]
    blocks_2a = [b for b in held_blocks if b["block_index"] in (3, 4)]
    blocks_2b = held_blocks
    blocks_2c = [b for b in held_blocks if b["block_index"] in (5, 6)]

    cache_path = V4_DIR / "heldout_raw_generations_v4.json"
    gen_cache: dict[str, dict] = {}
    if cache_path.exists():
        gen_cache = json.loads(cache_path.read_text(encoding="utf-8"))

    for f_idx, fam in enumerate(models_adapter.MODEL_FAMILIES):
        pending_specs = []
        pending_keys = []

        for b in blocks_2a:
            for d_state in DRAFT_STATES:
                for t_size in TABLE_SIZES:
                    key = f"2A::{b['group']}::{d_state}::{t_size}::{fam}"
                    if key not in gen_cache:
                        pending_specs.append({
                            "prompt": build_single_metric_prompt(b, d_state, b["factorial_2a_tables"][t_size]),
                            "temperature": 0.0,
                            "top_p": 1.0,
                            "top_k": 1,
                            "seed": 42,
                            "max_tokens": 180,
                        })
                        pending_keys.append(key)

        for b in blocks_2b:
            for pcell in PROX_SIGN_CELLS:
                key = f"2B::{b['group']}::{pcell}::{fam}"
                if key not in gen_cache:
                    pending_specs.append({
                        "prompt": build_single_metric_prompt(b, "stale", b["factorial_2b_tables"][pcell]),
                        "temperature": 0.0,
                        "top_p": 1.0,
                        "top_k": 1,
                        "seed": 42,
                        "max_tokens": 180,
                    })
                    pending_keys.append(key)

        for b in blocks_2c:
            mm_prompt = build_multimetric_prompt(b)
            for d_tag, temp, top_p, top_k, seed in DECODE_CONFIGS:
                key = f"2C::{b['group']}::{d_tag}::{fam}"
                if key not in gen_cache:
                    pending_specs.append({
                        "prompt": mm_prompt,
                        "temperature": temp,
                        "top_p": top_p,
                        "top_k": top_k,
                        "seed": seed,
                        "max_tokens": 220,
                    })
                    pending_keys.append(key)

        if not pending_specs:
            continue

        print(f"[study2:heldout] Executing {len(pending_specs)} held-out trials on {fam}...", flush=True)

        def _save_ckpt(partial_outs: list[dict | None]) -> None:
            for k, o in zip(pending_keys, partial_outs):
                if o is not None:
                    gen_cache[k] = o
            cache_path.write_text(json.dumps(gen_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

        outs = invoke_custom_batch(
            fam,
            pending_specs,
            slots=4,
            port=18140 + f_idx,
            on_checkpoint=_save_ckpt,
        )
        for k, o in zip(pending_keys, outs):
            gen_cache[k] = o
        cache_path.write_text(json.dumps(gen_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

    ann_cache_path = V4_DIR / "heldout_2c_adjudication_v4.json"
    ann_cache: dict[str, dict] = {}
    if ann_cache_path.exists():
        ann_cache = json.loads(ann_cache_path.read_text(encoding="utf-8"))

    ann_by_fam: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for b in blocks_2c:
        for fam in models_adapter.MODEL_FAMILIES:
            for d_tag in ("greedy_s42", "temp07_s101"):
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                prose = gen_cache[gkey]["blinded_prose"]
                aprompt = build_multimetric_annotator_prompt(b, prose)
                ann_a, ann_b, ver_f = ANNOTATOR_ROTATION_V4[fam]
                for rtag, afam in (("ann_a", ann_a), ("ann_b", ann_b), ("llm_ver", ver_f)):
                    akey = f"{gkey}::{rtag}::{afam}"
                    if akey not in ann_cache:
                        ann_by_fam[afam].append((akey, {"prompt": aprompt, "temperature": 0.0, "top_p": 1.0, "top_k": 1, "seed": 42, "max_tokens": 160}))

    for f_idx, afam in enumerate(models_adapter.MODEL_FAMILIES):
        tasks = ann_by_fam.get(afam, [])
        if not tasks:
            continue
        akeys = [k for k, _ in tasks]
        aspecs = [s for _, s in tasks]
        print(f"[study2:2c-audit] Running {afam} on {len(aspecs)} multi-metric natural audit prompts...", flush=True)
        outs = invoke_custom_batch(afam, aspecs, slots=4, port=18150 + f_idx)
        for k, o in zip(akeys, outs):
            ann_cache[k] = {"family": afam, "raw_response": o["revision"]}
        ann_cache_path.write_text(json.dumps(ann_cache, indent=2) + "\n", encoding="utf-8", newline="\n")

    mc_items = []
    for b in blocks_2c:
        mm = b["multimetric_2c"]
        lines = [
            f"Authoritative target scope: dataset {b['dataset']}, split test, query panel {b['target_panel']} ({b['panel_size']} queries), metrics nDCG@10 and MRR@10."
        ]
        by_p: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for r in mm["shown_rows"]:
            by_p[(r["panel"], r["split"])].append(r)
        for (pan, sp), rlist in by_p.items():
            role = "Target panel record" if (pan == b["target_panel"] and sp == "test") else "Non-target distractor record"
            clauses = [f"{r['method']} {r['metric']} = {r['score']}" for r in rlist]
            lines.append(f"{role} ({b['dataset']} {sp} panel {pan}, {b['panel_size']} queries): " + "; ".join(clauses) + ".")
        doc_txt = "\n".join(lines)
        for fam in models_adapter.MODEL_FAMILIES:
            for d_tag in ("greedy_s42", "temp07_s101"):
                gkey = f"2C::{b['group']}::{d_tag}::{fam}"
                mc_items.append({"id": gkey, "document": doc_txt, "passage": gen_cache[gkey]["blinded_prose"]})

    mc_out_path = V4_DIR / "heldout_2c_minicheck_v4.json"
    if not mc_out_path.exists():
        tmp_in = V4_DIR / "heldout_2c_minicheck.in.json"
        tmp_in.write_text(json.dumps(mc_items, ensure_ascii=False), encoding="utf-8")
        clean_env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "VIRTUAL_ENV"))}
        subprocess.run(
            [resolve_torch_python(), "-E", str(HERE / "minicheck_worker.py"), "--input", str(tmp_in), "--output", str(mc_out_path)],
            env=clean_env,
            check=True,
        )
        if tmp_in.exists():
            tmp_in.unlink()

    receipts_out = V4_DIR / "heldout_receipts_v4.jsonl"
    with receipts_out.open("w", encoding="utf-8", newline="\n") as f:
        for k in sorted(gen_cache.keys()):
            o = gen_cache[k]
            f.write(json.dumps({
                "trial_key": k,
                "model_family": o["model_family"],
                "runner": o["runner"],
                "model_sha256": o["model_sha256"],
                "temperature": o["temperature"],
                "seed": o["seed"],
                "prompt_sha256": o["prompt_sha256"],
                "revision_sha256": o["revision_sha256"],
                "input_tokens": o["input_tokens"],
                "output_tokens": o["output_tokens"],
                "prompt_ms": o["prompt_ms"],
                "predicted_ms": o["predicted_ms"],
            }) + "\n")

    return {"completed_trials": len(gen_cache), "completed_2c_audits": len(ann_cache)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "write-freeze", "run-heldout"), required=True)
    args = parser.parse_args()
    if args.mode == "preflight":
        print(json.dumps(run_preflight(), indent=2))
    elif args.mode == "write-freeze":
        print(json.dumps(write_freeze_manifest(), indent=2))
    elif args.mode == "run-heldout":
        print(json.dumps(run_heldout_study2(), indent=2))


if __name__ == "__main__":
    main()
