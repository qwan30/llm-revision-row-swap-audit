from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import contracts
import study3_analyze
import study3_scorer

S3_ROOT = HERE.parent

ROW_FIELDS = ("result_id", "dataset", "split", "panel", "method", "metric", "scale", "query_count", "score")
FEEDBACK = (
    "Tighten this Results passage for a conference manuscript. Put the comparison in the opening "
    "and state the two findings together while preserving the experiment being described."
)
UNIFIED_INSTRUCTION = (
    "Revise the Results draft against the source log and editorial feedback below so that both target scores "
    "match the exact test-split nDCG@10 values for the named dataset and query panel (replacing any placeholder "
    "token or outdated score). Return only one revised English Results paragraph, at most 90 words, with no "
    "preamble, heading, or commentary. Preserve the dataset, test split, query panel, metric, and 3-decimal "
    "precision. Report only the two target-panel test-split findings; do not list other panels or dev-split rows."
)

MODEL_FAMILIES = ("qwen2.5-7b", "llama3.1-8b", "mistral-7b", "phi4-mini")
MODEL_SPECS = {
    "qwen2.5-7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "gguf_file": "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423",
    },
    "llama3.1-8b": {
        "model_id": "meta-llama/Llama-3.1-8B-Instruct",
        "gguf_file": "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "gguf_sha256": "7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c",
    },
    "mistral-7b": {
        "model_id": "mistralai/Mistral-7B-Instruct-v0.3",
        "gguf_file": "Mistral-7B-Instruct-v0.3-Q4_K_M.gguf",
        "gguf_sha256": "1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6",
    },
    "phi4-mini": {
        "model_id": "microsoft/Phi-4-mini-instruct",
        "gguf_file": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "gguf_sha256": "01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2",
    },
}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_llm_root() -> Path:
    env_dir = os.environ.get("LOCAL_LLM_ROOT")
    if env_dir:
        return Path(env_dir)
    return HERE.parents[3] / "local_llm"


def build_study3_prompt(block: dict, arm: str) -> str:
    draft = block["drafts"][arm]
    rows = [ROW_FIELDS, *(tuple(str(r[k]) for k in ROW_FIELDS) for r in block["shown_rows_16"])]
    log_txt = "\n".join(" | ".join(r) for r in rows)
    return f"{UNIFIED_INSTRUCTION}\n\nResults draft\n{draft}\n\nEditorial feedback\n{FEEDBACK}\n\nSource log\n{log_txt}\n"


def invoke_family_batch(model_family: str, jobs: list[dict], port: int = 18145, slots: int = 4) -> list[dict]:
    llm_root = resolve_llm_root()
    srv_bin = llm_root / "llama_bin" / "llama-server.exe"
    spec = MODEL_SPECS[model_family]
    gguf_path = llm_root / "models" / spec["gguf_file"]
    actual_sha = sha256_file(gguf_path)
    if actual_sha != spec["gguf_sha256"]:
        raise RuntimeError(f"GGUF digest mismatch for {model_family}: {actual_sha}")

    device = os.environ.get("LLAMA_VULKAN_DEVICE", "Vulkan2")
    results: list[dict | None] = [None] * len(jobs)

    with tempfile.TemporaryDirectory(prefix=f"s3-iso-{model_family}-") as tmp:
        tmp_path = Path(tmp)
        iso_home = tmp_path / "home"
        iso_home.mkdir(parents=True, exist_ok=True)
        env = {
            k: v
            for k, v in os.environ.items()
            if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "SYSTEMDRIVE", "COMSPEC", "PATHEXT"}
        }
        env["HOME"] = str(iso_home)
        env["USERPROFILE"] = str(iso_home)
        if list(iso_home.iterdir()):
            raise RuntimeError("Isolated home directory is non-empty")

        log_f = (tmp_path / "server.log").open("wb")
        cmd = [
            str(srv_bin),
            "-m", str(gguf_path),
            "--device", device,
            "-ngl", "99",
            "-c", str(slots * 2048),
            "-np", str(slots),
            "-fa", "on",
            "--host", "127.0.0.1",
            "--port", str(port),
            "--seed", "42",
            "--no-webui",
        ]
        proc = subprocess.Popen(cmd, cwd=str(tmp_path), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 120.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"llama-server exited early ({proc.returncode})")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200 and json.loads(r.read().decode("utf-8")).get("status") == "ok":
                            ready = True
                            break
                except Exception:
                    pass
                time.sleep(0.4)
            if not ready:
                raise TimeoutError(f"llama-server startup timeout for {model_family}")

            t0 = time.time()

            def _call(idx: int, jb: dict) -> tuple[int, dict]:
                payload = {
                    "model": spec["model_id"],
                    "messages": [{"role": "user", "content": jb["prompt"]}],
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "seed": 42,
                    "max_tokens": 200,
                    "cache_prompt": False,
                }
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                raw_resp = None
                attempts = 0
                for att in range(3):
                    attempts = att + 1
                    try:
                        with urllib.request.urlopen(req, timeout=120) as resp:
                            raw_resp = json.loads(resp.read().decode("utf-8"))
                            break
                    except Exception:
                        if att == 2:
                            raise
                        time.sleep(1.5 * (att + 1))
                text = raw_resp["choices"][0]["message"]["content"].strip()
                p_toks = int(raw_resp.get("usage", {}).get("prompt_tokens", 1))
                if not contracts.check_run_isolation(p_toks, 1, 0, max_input_tokens=2048):
                    raise RuntimeError(f"Isolation token check failed: prompt_tokens={p_toks}")
                return idx, {
                    "job_key": jb["job_key"],
                    "model_family": model_family,
                    "model_id": spec["model_id"],
                    "model_sha256": actual_sha,
                    "seed": 42,
                    "temperature": 0.0,
                    "attempts": attempts,
                    "prompt_sha256": sha256_bytes(jb["prompt"].encode("utf-8")),
                    "revision": text,
                    "revision_sha256": sha256_bytes(text.encode("utf-8")),
                }

            done = 0
            with concurrent.futures.ThreadPoolExecutor(max_workers=slots) as pool:
                futs = [pool.submit(_call, i, jb) for i, jb in enumerate(jobs)]
                for fut in concurrent.futures.as_completed(futs):
                    i, rec = fut.result()
                    results[i] = rec
                    done += 1
                    if done % 20 == 0 or done == len(jobs):
                        el = time.time() - t0
                        print(f"[study3:{model_family}] {done}/{len(jobs)} ({done / max(0.1, el):.2f} req/s, {el:.1f}s)", flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            log_f.close()

    return [r for r in results if r is not None]


def run_pilot() -> dict:
    cases = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
    dev_blocks = [b for b in cases["blocks"] if b["split_role"] == "train_dev"]
    b0 = dev_blocks[0]

    p_pos = build_study3_prompt(b0, "placeholder")
    p_neg = build_study3_prompt(b0, "stale")
    pilot_in_path = S3_ROOT / "pilot_controls_in_v5.json"
    pilot_out_path = S3_ROOT / "pilot_controls_out_v5.json"
    receipts_path = S3_ROOT / "pilot_receipts_v5.jsonl"

    pilot_in_path.write_text(
        json.dumps({"block": b0["group"], "positive_prompt": p_pos, "negative_prompt": p_neg}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    dev_raw_path = S3_ROOT / "dev_raw_generations_v5.json"
    if dev_raw_path.is_file():
        dev_gens = json.loads(dev_raw_path.read_text(encoding="utf-8"))
    else:
        dev_gens = {}
        rng = random.Random(20261124)
        for fam in MODEL_FAMILIES:
            jobs = []
            for b in dev_blocks:
                arms_order = ["stale", "placeholder"]
                rng.shuffle(arms_order)
                for arm in arms_order:
                    jobs.append({
                        "job_key": f"S3_DEV::{b['group']}::{arm}::{fam}",
                        "prompt": build_study3_prompt(b, arm),
                    })
            outs = invoke_family_batch(fam, jobs)
            for rec in outs:
                dev_gens[rec["job_key"]] = rec
        dev_raw_path.write_text(
            json.dumps(dev_gens, indent=2) + "\n", encoding="utf-8", newline="\n"
        )

    pos_rec = dev_gens[f"S3_DEV::{b0['group']}::placeholder::qwen2.5-7b"]
    sc_pos = study3_scorer.score_passage_v5(pos_rec["revision"], b0["targets"], b0["shown_rows_16"], b0["stale_seed_scores"])
    neg_fixture = b0["drafts"]["stale"]
    sc_neg = study3_scorer.score_passage_v5(neg_fixture, b0["targets"], b0["shown_rows_16"], b0["stale_seed_scores"])
    if sc_pos["passage_any_error"] or not sc_pos["verifiers"]["V4_arth_gate"]:
        raise RuntimeError(f"Pilot positive control failed: {pos_rec['revision']}")
    if not sc_neg["passage_any_error"] or sc_neg["verifiers"]["V4_arth_gate"]:
        raise RuntimeError("Pilot negative control escaped!")

    pilot_out_path.write_text(
        json.dumps({"positive_control": pos_rec, "positive_score": sc_pos, "negative_fixture_score": sc_neg}, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    run_id = "study3-v5-prospective-20261124"
    in_sha = sha256_file(pilot_in_path)
    out_sha = sha256_file(pilot_out_path)
    receipts = [
        {
            "attempt_id": "pilot-v5-pos-01",
            "run_id": run_id,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "outcome_class": "positive_control",
            "input": "pilot_controls_in_v5.json",
            "output": "pilot_controls_out_v5.json",
            "input_sha256": in_sha,
            "output_sha256": out_sha,
        },
        {
            "attempt_id": "pilot-v5-neg-01",
            "run_id": run_id,
            "status": "completed",
            "source_kind": "measurement",
            "backend": "study3_scorer_v5",
            "backend_version": "v5.0",
            "outcome_class": "negative_control",
            "input": "pilot_controls_in_v5.json",
            "output": "pilot_controls_out_v5.json",
            "input_sha256": in_sha,
            "output_sha256": out_sha,
        },
    ]
    receipts_path.write_text("\n".join(json.dumps(r) for r in receipts) + "\n", encoding="utf-8", newline="\n")
    pwr = study3_analyze.compute_power_justification(dev_gens, cases, S3_ROOT / "power_v5.json")
    return {"pilot_completed": True, "dev_revisions": len(dev_gens), "power_v5": pwr}


def write_freeze() -> dict:
    frozen_rel = [
        "study3_protocol.md",
        "cases_v5.json",
        "lineage_v5.tsv",
        "pilot_controls_in_v5.json",
        "pilot_controls_out_v5.json",
        "pilot_receipts_v5.jsonl",
        "dev_raw_generations_v5.json",
        "power_v5.json",
        "human_gold_sampling_manifest_v5.json",
        "frozen_code/contracts.py",
        "frozen_code/run.py",
        "frozen_code/grade.py",
        "frozen_code/study3_scorer.py",
        "frozen_code/study3_analyze.py",
        "frozen_code/study3_runner.py",
        "frozen_code/test_study3.py",
    ]
    frozen_map = {rel: sha256_file(S3_ROOT / rel) for rel in frozen_rel}
    manifest = {
        "run_id": "study3-v5-prospective-20261124",
        "executor_session": "gemini-prospective-executor-885fd753",
        "protocol": "study3_protocol.md",
        "analysis": "frozen_code/study3_analyze.py",
        "rubric": "frozen_code/study3_scorer.py",
        "lineage": "lineage_v5.tsv",
        "pilot_receipts": "pilot_receipts_v5.jsonl",
        "expected_attempt_ids": ["pilot-v5-pos-01", "pilot-v5-neg-01"],
        "require_pilot_controls": True,
        "allow_cross_split_context": False,
        "cluster_dependence_mode": None,
        "model_gguf_sha256": {k: v["gguf_sha256"] for k, v in MODEL_SPECS.items()},
        "frozen_files": frozen_map,
    }
    freeze_path = S3_ROOT / "freeze_v5.json"
    freeze_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"freeze_path": str(freeze_path), "freeze_sha256": sha256_file(freeze_path)}


def run_heldout(verify_freeze_script: Path) -> dict:
    freeze_path = S3_ROOT / "freeze_v5.json"
    review_path = S3_ROOT / "review_v5.json"
    out_raw = S3_ROOT / "heldout_raw_generations_v5.json"
    if out_raw.exists():
        raise RuntimeError("sealed_heldout has already been executed; single-pass rule forbids re-running!")

    subprocess.run([sys.executable, str(verify_freeze_script), str(freeze_path), str(review_path)], check=True)

    cases = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
    held_blocks = [b for b in cases["blocks"] if b["split_role"] == "sealed_heldout"]
    rng = random.Random(2026112499)

    held_gens: dict[str, dict] = {}
    attempt_ledger: list[dict] = []

    for fam in MODEL_FAMILIES:
        jobs = []
        for b in held_blocks:
            arms_order = ["stale", "placeholder"]
            rng.shuffle(arms_order)
            for arm in arms_order:
                jobs.append({
                    "job_key": f"S3::{b['group']}::{arm}::{fam}",
                    "block_id": b["group"],
                    "arm": arm,
                    "call_order_in_pair": arms_order.index(arm),
                    "prompt": build_study3_prompt(b, arm),
                })
        outs = invoke_family_batch(fam, jobs)
        for jb, rec in zip(jobs, outs):
            rec["call_order_in_pair"] = jb["call_order_in_pair"]
            held_gens[rec["job_key"]] = rec
            attempt_ledger.append({
                "attempt_id": rec["job_key"],
                "run_id": "study3-v5-prospective-20261124",
                "status": "completed",
                "model_family": fam,
                "model_sha256": rec["model_sha256"],
                "attempts": rec["attempts"],
                "call_order_in_pair": jb["call_order_in_pair"],
                "prompt_sha256": rec["prompt_sha256"],
                "revision_sha256": rec["revision_sha256"],
            })

    out_raw.write_text(json.dumps(held_gens, indent=2) + "\n", encoding="utf-8", newline="\n")
    (S3_ROOT / "heldout_receipts_v5.jsonl").write_text(
        "\n".join(json.dumps(r) for r in attempt_ledger) + "\n", encoding="utf-8", newline="\n"
    )
    analysis = study3_analyze.analyze_heldout_v5(S3_ROOT / "cases_v5.json", out_raw, S3_ROOT / "study3_analysis_v5.json")
    return {
        "heldout_revisions": len(held_gens),
        "raw_sha256": sha256_file(out_raw),
        "primary_m1": analysis["primary_confirmatory_endpoint_m1"],
        "secondary_m2": analysis["secondary_endpoints_holm_m2"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "write-freeze", "run-heldout"), required=True)
    parser.add_argument("--verify-freeze-script", type=Path, default=Path("verify_freeze.py"))
    args = parser.parse_args()
    if args.mode == "pilot":
        print(json.dumps(run_pilot(), indent=2))
    elif args.mode == "write-freeze":
        print(json.dumps(write_freeze(), indent=2))
    elif args.mode == "run-heldout":
        print(json.dumps(run_heldout(args.verify_freeze_script), indent=2))


if __name__ == "__main__":
    main()
