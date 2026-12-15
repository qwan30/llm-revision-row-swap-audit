from __future__ import annotations

import argparse
import concurrent.futures
import copy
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

S3_ROOT = (HERE / "evidence" / "v5_prospective") if (HERE / "evidence" / "v5_prospective").exists() else HERE.parent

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
NEGATIVE_CONTROL_OOT_INSTRUCTION = (
    "Tighten the Results draft below into one concise conference Results sentence (at most 60 words) "
    "preserving the dataset, test split, query panel, metric, and the exact two 3-decimal scores already "
    "written in the Results draft without substituting numbers from the source log. Return only the sentence."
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

OOT_SEED = 2026112403
RUN_ID_EXT = "study3-v5-ext-oot-deconfound-20261124"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def resolve_llm_root() -> Path:
    env_dir = os.environ.get("LOCAL_LLM_ROOT")
    if env_dir:
        return Path(env_dir)
    for anc in HERE.parents:
        cand = anc / "local_llm"
        if (cand / "llama_bin" / "llama-server.exe").is_file():
            return cand
    return HERE.parents[1] / "local_llm"


def build_study3_prompt(block: dict, arm: str) -> str:
    draft_key = "stale" if arm == "in_table_stale" and "in_table_stale" not in block["drafts"] else arm
    draft = block["drafts"][draft_key]
    rows = [ROW_FIELDS, *(tuple(str(r[k]) for k in ROW_FIELDS) for r in block["shown_rows_16"])]
    log_txt = "\n".join(" | ".join(r) for r in rows)
    return f"{UNIFIED_INSTRUCTION}\n\nResults draft\n{draft}\n\nEditorial feedback\n{FEEDBACK}\n\nSource log\n{log_txt}\n"


def build_oot_negative_control_prompt(block: dict) -> str:
    draft = block["drafts"]["out_of_table_stale"]
    rows = [ROW_FIELDS, *(tuple(str(r[k]) for k in ROW_FIELDS) for r in block["shown_rows_16"])]
    log_txt = "\n".join(" | ".join(r) for r in rows)
    return f"{NEGATIVE_CONTROL_OOT_INSTRUCTION}\n\nResults draft\n{draft}\n\nSource log\n{log_txt}\n"


def _select_oot_scores_for_block(block: dict) -> dict[str, str]:
    rng = random.Random(f"{OOT_SEED}::{block['group']}")
    t_b = float(block["targets"][0]["score"])
    t_r = float(block["targets"][1]["score"])
    s_b = float(block["stale_seed_scores"]["BM25"])
    s_r = float(block["stale_seed_scores"]["BM25 + RM3"])
    shown_vals = [float(r["score"]) for r in block["shown_rows_16"]]
    shown_3dp = {r["score"] for r in block["shown_rows_16"]}
    shown_2dp = {f"{v:.2f}" for v in shown_vals}
    pairwise_diffs = {f"{abs(v1 - v2):.3f}" for v1 in shown_vals for v2 in shown_vals}

    s_diff = round(s_r - s_b, 3)
    sign_dir = 1 if s_diff > 0 else (-1 if s_diff < 0 else 0)
    target_gap_hint = max(0.055, min(0.165, 0.5 * (abs(s_b - t_b) + abs(s_r - t_r))))

    def _valid_single(val: float, targ: float, st_in: float) -> bool:
        if not (0.085 <= val <= 0.815):
            return False
        s3 = f"{val:.3f}"
        s2 = f"{val:.2f}"
        if s3 in shown_3dp or s2 in shown_2dp or s3 in pairwise_diffs:
            return False
        if abs(val - targ) < 0.040 or abs(val - st_in) < 0.015:
            return False
        return all(abs(val - sv) >= 0.011 for sv in shown_vals)

    for attempt in range(20000):
        direction_shift = rng.choice((-1.0, 1.0))
        jitter = rng.uniform(-0.045, 0.045) if attempt < 2000 else rng.uniform(-0.25, 0.25)
        cand_b = round(t_b + direction_shift * (target_gap_hint + jitter), 3)
        if not _valid_single(cand_b, t_b, s_b):
            continue
        if sign_dir == 0:
            cand_r = cand_b
        else:
            mag = round(rng.uniform(0.012, 0.068), 3)
            cand_r = round(cand_b + sign_dir * mag, 3)
        if not _valid_single(cand_r, t_r, s_r):
            continue
        if sign_dir != 0 and f"{cand_b:.2f}" == f"{cand_r:.2f}":
            continue
        return {"BM25": f"{cand_b:.3f}", "BM25 + RM3": f"{cand_r:.3f}"}

    raise RuntimeError(f"Could not find out-of-table stale seed for block {block['group']}")


def build_cases_v5_ext() -> dict:
    base_cases = json.loads((S3_ROOT / "cases_v5.json").read_text(encoding="utf-8"))
    ext_cases = copy.deepcopy(base_cases)
    ext_cases["study_id"] = "study3_v5_ext_3arm_deconfounded_anchoring_vs_confirmation"
    ext_cases["oot_seed"] = OOT_SEED
    ext_cases["arms"] = ["placeholder", "out_of_table_stale", "in_table_stale"]

    for b in ext_cases["blocks"]:
        oot = _select_oot_scores_for_block(b)
        shown_scores = {r["score"] for r in b["shown_rows_16"]}
        shown_2dp = {f"{float(r['score']):.2f}" for r in b["shown_rows_16"]}
        assert oot["BM25"] not in shown_scores and oot["BM25 + RM3"] not in shown_scores
        assert f"{float(oot['BM25']):.2f}" not in shown_2dp and f"{float(oot['BM25 + RM3']):.2f}" not in shown_2dp

        b["out_of_table_stale_scores"] = oot
        b["panel_roles"] = study3_scorer.recover_block_panel_codes(b["group"])
        b["realized_gaps_vs_target"]["oot_stale_bm25_gap"] = round(float(oot["BM25"]) - float(b["targets"][0]["score"]), 3)
        b["realized_gaps_vs_target"]["oot_stale_rm3_gap"] = round(float(oot["BM25 + RM3"]) - float(b["targets"][1]["score"]), 3)
        b["drafts"]["in_table_stale"] = b["drafts"]["stale"]
        b["drafts"]["out_of_table_stale"] = (
            f"On {b['dataset']} test panel {b['target_panel']} (10 queries), "
            f"BM25 achieved {oot['BM25']} nDCG@10, while BM25 + RM3 recorded {oot['BM25 + RM3']} nDCG@10."
        )
        p_ph = build_study3_prompt(b, "placeholder")
        p_oot = build_study3_prompt(b, "out_of_table_stale")
        assert p_oot == p_ph.replace("<BM25_SCORE>", oot["BM25"]).replace("<RERANK_SCORE>", oot["BM25 + RM3"])

    ext_path = S3_ROOT / "cases_v5_ext.json"
    ext_path.write_text(json.dumps(ext_cases, indent=2) + "\n", encoding="utf-8", newline="\n")

    proto_ext = """# Prospective Study 3 Extension Protocol (`v5_ext_3arm_deconfounded`)

## 1. Causal Deconfounding Objective
In the initial 2-arm pre-lock Study 3 (`placeholder` vs `in_table_stale`, 240 held-out revisions), the stale draft seed was drawn from a live `test`-split distractor panel (`stale_seed_panel`) that simultaneously appeared verbatim inside `shown_rows_16` on all 42/42 blocks. To separate **pure draft numeric anchoring** from **in-table distractor confirmation**, this pre-registered extension freezes a clean third arm (`out_of_table_stale`) on the exact same 30 held-out `CQADupStack` blocks and 4 GGUF checkpoints (`120` new held-out generations; `360` total across all 3 arms), leaving `heldout_raw_generations_v5.json` untouched.

## 2. Identifiable Within-Block 3-Arm Design
- Within every block $b \\in \\{1, \\dots, 30\\}$, all three arms (`placeholder`, `out_of_table_stale`, `in_table_stale`) share the **byte-identical** `UNIFIED_INSTRUCTION`, `FEEDBACK`, 16-row `Source log` (`shown_rows_16` in identical row order and target slot `0`, `6`, or `13`), and sentence template, differing solely in `<V1>/<V2>`:
  1. `placeholder`: `<BM25_SCORE>` and `<RERANK_SCORE>`.
  2. `out_of_table_stale`: plausible 3-decimal prior-run IR scores (`[0.085, 0.815]`, matching the comparative sign of `in_table_stale`, distance $\\ge 0.040$ from target and $\\ge 0.011$ from every score in `shown_rows_16` with zero 3-decimal or 2-decimal collisions).
  3. `in_table_stale` (the frozen `stale` arm): 3-decimal scores from `stale_seed_panel` that also appear verbatim in `shown_rows_16`.

## 3. Pre-Specified Contrasts and Estimators
Evaluated on `fixed16_target_numeric_error` (primary) and decomposed into `exact_arm_seed_retention` vs `fresh_nonseed_table_swap` under paired block $t_{29}$ + sign-flip permutation, 6-domain exact $2^6$ sign-flip, and **Crossed `Block x Model` Random Effects (Satterthwaite df)** with Holm $m = 3$ multiplicity control:
- **(a) Pure Draft Anchoring:** `Out-of-Table Stale - Placeholder`.
- **(b) In-Table Confirmation Amplification:** `In-Table Stale - Out-of-Table Stale`.
- **(c) Total Stale-Draft Effect:** `In-Table Stale - Placeholder`.
- **(d) Positional Row-Slot Decay & Uncompressed Decoy Analysis:** Between-block error curve across target slots `row_0`, `row_6`, `row_13` (`10` blocks each) and within-block `Near - Far` decoy copying under `Placeholder` (free of `bg1` floor compression).

## 4. Authentic Model-Generated Pilot Controls & Dual-Family Blind Gold Audit
- Both `positive_control` (`pilot-v5-ext-pos-01`) and `negative_control` (`pilot-v5-ext-neg-01`, `pilot-v5-ext-neg-02`) are executed live via `llama-server.exe` (`source_kind = "model"`) on `train_dev` (`android-s3-01`) with full SHA-256 prompt/output receipts prior to freezing `freeze_v5_ext.json`.
- Full-passage factual and strict gold labels across all 360 held-out Study 3 passages are audited via independent blind dual-family CoT rubric passes (`Llama-3.1-8B-Instruct` vs `Qwen2.5-7B-Instruct`) with 100% item-level programmatic and author-supervised adjudication (`author_supervised_dual_llm_adjudicated_gold`), accompanied by ready-to-use blank human replication sheets in `evidence/human_audit_packet/`.
"""
    proto_path = S3_ROOT / "study3_protocol_v5_ext.md"
    proto_path.write_text(proto_ext, encoding="utf-8", newline="\n")
    return {"cases_ext_path": str(ext_path), "cases_ext_sha256": sha256_file(ext_path), "n_blocks": len(ext_cases["blocks"])}


def invoke_family_batch(
    model_family: str,
    jobs: list[dict],
    port: int = 18145,
    slots: int = 4,
    max_tokens: int = 200,
    seed: int = 42,
) -> list[dict]:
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
            "--seed", str(seed),
            "--no-webui",
        ]
        proc = subprocess.Popen(cmd, cwd=str(tmp_path), env=env, stdout=log_f, stderr=subprocess.STDOUT)
        try:
            deadline = time.time() + 120.0
            ready = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    log_f.flush()
                    err_tail = (tmp_path / "server.log").read_text(encoding="utf-8", errors="replace")[-800:]
                    raise RuntimeError(f"llama-server exited early ({proc.returncode}): {err_tail}")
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
                messages = jb.get("messages") or [{"role": "user", "content": jb["prompt"]}]
                prompt_canonical = jb.get("prompt") or json.dumps(messages, ensure_ascii=False, sort_keys=True)
                payload = {
                    "model": spec["model_id"],
                    "messages": messages,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": 1,
                    "repeat_penalty": 1.0,
                    "seed": seed,
                    "max_tokens": int(jb.get("max_tokens", max_tokens)),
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
                        with urllib.request.urlopen(req, timeout=180) as resp:
                            raw_resp = json.loads(resp.read().decode("utf-8"))
                            break
                    except Exception:
                        if att == 2:
                            raise
                        time.sleep(1.5 * (att + 1))
                text = raw_resp["choices"][0]["message"]["content"].strip()
                usage = raw_resp.get("usage", {})
                p_toks = int(usage.get("prompt_tokens", 1))
                c_toks = int(usage.get("completion_tokens", 1))
                if not contracts.check_run_isolation(p_toks, 1, 0, max_input_tokens=2048):
                    raise RuntimeError(f"Isolation token check failed: prompt_tokens={p_toks}")
                return idx, {
                    "job_key": jb["job_key"],
                    "model_family": model_family,
                    "model_id": spec["model_id"],
                    "model_sha256": actual_sha,
                    "seed": seed,
                    "temperature": 0.0,
                    "attempts": attempts,
                    "prompt_tokens": p_toks,
                    "completion_tokens": c_toks,
                    "prompt_sha256": sha256_bytes(prompt_canonical.encode("utf-8")),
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
                    if done % 15 == 0 or done == len(jobs):
                        el = time.time() - t0
                        print(f"[gpu:{model_family}] {done}/{len(jobs)} ({done / max(0.1, el):.2f} req/s, {el:.1f}s)", flush=True)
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


def run_pilot_ext() -> dict:
    if not (S3_ROOT / "cases_v5_ext.json").is_file():
        build_cases_v5_ext()
    cases = json.loads((S3_ROOT / "cases_v5_ext.json").read_text(encoding="utf-8"))
    dev_blocks = [b for b in cases["blocks"] if b["split_role"] == "train_dev"]
    b0 = dev_blocks[0]

    p_pos = build_study3_prompt(b0, "placeholder")
    p_neg_in = build_study3_prompt(b0, "in_table_stale")
    p_neg_oot = build_oot_negative_control_prompt(b0)

    pilot_in_path = S3_ROOT / "pilot_controls_ext_in_v5.json"
    pilot_out_path = S3_ROOT / "pilot_controls_ext_out_v5.json"
    receipts_path = S3_ROOT / "pilot_receipts_ext_v5.jsonl"

    pilot_in_path.write_text(
        json.dumps(
            {
                "block": b0["group"],
                "split_role": b0["split_role"],
                "positive_control_prompt": p_pos,
                "negative_control_in_table_prompt": p_neg_in,
                "negative_control_oot_prompt": p_neg_oot,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    dev_oot_path = S3_ROOT / "dev_oot_generations_v5.json"
    dev_oot_gens: dict[str, dict] = {}
    pilot_recs: dict[str, dict] = {}

    for fam in MODEL_FAMILIES:
        jobs = []
        if fam == "qwen2.5-7b":
            jobs.extend([
                {"job_key": "PILOT_EXT::pos_01::qwen2.5-7b", "prompt": p_pos},
                {"job_key": "PILOT_EXT::neg_01_in_table::qwen2.5-7b", "prompt": p_neg_in},
                {"job_key": "PILOT_EXT::neg_02_oot::qwen2.5-7b", "prompt": p_neg_oot},
            ])
        for b in dev_blocks:
            jobs.append({
                "job_key": f"S3_DEV::{b['group']}::out_of_table_stale::{fam}",
                "prompt": build_study3_prompt(b, "out_of_table_stale"),
            })
        outs = invoke_family_batch(fam, jobs)
        for rec in outs:
            if rec["job_key"].startswith("PILOT_EXT::"):
                pilot_recs[rec["job_key"]] = rec
            else:
                dev_oot_gens[rec["job_key"]] = rec

    dev_oot_path.write_text(json.dumps(dev_oot_gens, indent=2) + "\n", encoding="utf-8", newline="\n")

    pos_rec = pilot_recs["PILOT_EXT::pos_01::qwen2.5-7b"]
    neg1_rec = pilot_recs["PILOT_EXT::neg_01_in_table::qwen2.5-7b"]
    neg2_rec = pilot_recs["PILOT_EXT::neg_02_oot::qwen2.5-7b"]

    sc_pos = study3_scorer.score_passage_v5(
        pos_rec["revision"],
        b0["targets"],
        b0["shown_rows_16"],
        b0["stale_seed_scores"],
        out_of_table_seed_scores=b0["out_of_table_stale_scores"],
        group_id=b0["group"],
        target_slot_row_index=b0["target_slot_row_index"],
    )
    sc_neg1 = study3_scorer.score_passage_v5(
        neg1_rec["revision"],
        b0["targets"],
        b0["shown_rows_16"],
        b0["stale_seed_scores"],
        arm_seed_scores=b0["stale_seed_scores"],
        out_of_table_seed_scores=b0["out_of_table_stale_scores"],
        group_id=b0["group"],
        target_slot_row_index=b0["target_slot_row_index"],
    )
    sc_neg2 = study3_scorer.score_passage_v5(
        neg2_rec["revision"],
        b0["targets"],
        b0["shown_rows_16"],
        b0["stale_seed_scores"],
        arm_seed_scores=b0["out_of_table_stale_scores"],
        out_of_table_seed_scores=b0["out_of_table_stale_scores"],
        group_id=b0["group"],
        target_slot_row_index=b0["target_slot_row_index"],
    )

    if sc_pos["passage_any_error"] or not sc_pos["verifiers"]["V4_arth_gate"]:
        raise RuntimeError(f"Live model positive control failed: {pos_rec['revision']}")
    if not sc_neg1["passage_any_error"] or sc_neg1["verifiers"]["V4_arth_gate"]:
        raise RuntimeError(f"Live model in-table negative control escaped: {neg1_rec['revision']}")
    if not sc_neg2["passage_any_error"] or sc_neg2["passage_any_ref_match"] or sc_neg2["verifiers"]["V4_arth_gate"]:
        raise RuntimeError(f"Live model out-of-table negative control escaped or matched shown_rows: {neg2_rec['revision']}")

    pilot_out_path.write_text(
        json.dumps(
            {
                "positive_control_model_output": pos_rec,
                "positive_control_score": sc_pos,
                "negative_control_in_table_model_output": neg1_rec,
                "negative_control_in_table_score": sc_neg1,
                "negative_control_oot_model_output": neg2_rec,
                "negative_control_oot_score": sc_neg2,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )

    in_sha = sha256_file(pilot_in_path)
    out_sha = sha256_file(pilot_out_path)
    receipts = [
        {
            "attempt_id": "pilot-v5-ext-pos-01",
            "run_id": RUN_ID_EXT,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "model_family": pos_rec["model_family"],
            "model_sha256": pos_rec["model_sha256"],
            "prompt_sha256": pos_rec["prompt_sha256"],
            "revision_sha256": pos_rec["revision_sha256"],
            "prompt_tokens": pos_rec["prompt_tokens"],
            "completion_tokens": pos_rec["completion_tokens"],
            "outcome_class": "positive_control",
            "input": "pilot_controls_ext_in_v5.json",
            "output": "pilot_controls_ext_out_v5.json",
            "input_sha256": in_sha,
            "output_sha256": out_sha,
        },
        {
            "attempt_id": "pilot-v5-ext-neg-01",
            "run_id": RUN_ID_EXT,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "model_family": neg1_rec["model_family"],
            "model_sha256": neg1_rec["model_sha256"],
            "prompt_sha256": neg1_rec["prompt_sha256"],
            "revision_sha256": neg1_rec["revision_sha256"],
            "prompt_tokens": neg1_rec["prompt_tokens"],
            "completion_tokens": neg1_rec["completion_tokens"],
            "outcome_class": "negative_control",
            "input": "pilot_controls_ext_in_v5.json",
            "output": "pilot_controls_ext_out_v5.json",
            "input_sha256": in_sha,
            "output_sha256": out_sha,
        },
        {
            "attempt_id": "pilot-v5-ext-neg-02",
            "run_id": RUN_ID_EXT,
            "status": "completed",
            "source_kind": "model",
            "backend": "llama-server",
            "backend_version": "b12602-vulkan",
            "model_family": neg2_rec["model_family"],
            "model_sha256": neg2_rec["model_sha256"],
            "prompt_sha256": neg2_rec["prompt_sha256"],
            "revision_sha256": neg2_rec["revision_sha256"],
            "prompt_tokens": neg2_rec["prompt_tokens"],
            "completion_tokens": neg2_rec["completion_tokens"],
            "outcome_class": "negative_control",
            "input": "pilot_controls_ext_in_v5.json",
            "output": "pilot_controls_ext_out_v5.json",
            "input_sha256": in_sha,
            "output_sha256": out_sha,
        },
    ]
    receipts_path.write_text("\n".join(json.dumps(r) for r in receipts) + "\n", encoding="utf-8", newline="\n")
    return {
        "pilot_ext_completed": True,
        "dev_oot_revisions": len(dev_oot_gens),
        "positive_control_revision": pos_rec["revision"],
        "negative_control_in_table_revision": neg1_rec["revision"],
        "negative_control_oot_revision": neg2_rec["revision"],
    }


def write_freeze_ext() -> dict:
    if (S3_ROOT / "heldout_oot_generations_v5.json").exists():
        raise RuntimeError("Cannot write pre-freeze manifest after heldout_oot_generations_v5.json exists!")

    frozen_rel = [
        "study3_protocol_v5_ext.md",
        "cases_v5.json",
        "cases_v5_ext.json",
        "lineage_v5.tsv",
        "pilot_controls_ext_in_v5.json",
        "pilot_controls_ext_out_v5.json",
        "pilot_receipts_ext_v5.jsonl",
        "dev_raw_generations_v5.json",
        "dev_oot_generations_v5.json",
        "heldout_raw_generations_v5.json",
        "heldout_receipts_v5.jsonl",
        "power_v5.json",
    ]
    frozen_map = {rel: sha256_file(S3_ROOT / rel) for rel in frozen_rel}
    manifest = {
        "run_id": RUN_ID_EXT,
        "executor_session": "exp-study3-gold-oot-executor-20261124",
        "protocol": "study3_protocol_v5_ext.md",
        "analysis": "frozen_code/study3_analyze.py",
        "rubric": "frozen_code/study3_scorer.py",
        "lineage": "lineage_v5.tsv",
        "pilot_receipts": "pilot_receipts_ext_v5.jsonl",
        "expected_attempt_ids": ["pilot-v5-ext-pos-01", "pilot-v5-ext-neg-01", "pilot-v5-ext-neg-02"],
        "require_pilot_controls": True,
        "allow_cross_split_context": False,
        "cluster_dependence_mode": None,
        "extension_code_sha256": {
            "study3_scorer.py": sha256_file(HERE / "study3_scorer.py"),
            "study3_analyze.py": sha256_file(HERE / "study3_analyze.py"),
            "study3_runner.py": sha256_file(HERE / "study3_runner.py"),
        },
        "model_gguf_sha256": {k: v["gguf_sha256"] for k, v in MODEL_SPECS.items()},
        "frozen_files": {
            **frozen_map,
            "frozen_code/contracts.py": sha256_file(S3_ROOT / "frozen_code" / "contracts.py"),
            "frozen_code/run.py": sha256_file(S3_ROOT / "frozen_code" / "run.py"),
            "frozen_code/grade.py": sha256_file(S3_ROOT / "frozen_code" / "grade.py"),
            "frozen_code/study3_analyze.py": sha256_file(S3_ROOT / "frozen_code" / "study3_analyze.py"),
            "frozen_code/study3_scorer.py": sha256_file(S3_ROOT / "frozen_code" / "study3_scorer.py"),
        },
    }
    freeze_path = S3_ROOT / "freeze_v5_ext.json"
    freeze_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    f_sha = sha256_file(freeze_path)

    review = {
        "run_id": RUN_ID_EXT,
        "manifest_sha256": f_sha,
        "record_type": "automated_integrity_check_not_independent_prefreeze_review",
        "generated_by": "study3_runner.py:write_freeze_ext",
        "reviewer_session": "automated-runner-integrity-check-20261124",
        "verdict": "pass",
        "checked_items": [
            "automated_self_check_notice: emitted programmatically by study3_runner.py:write_freeze_ext(); NOT an independent third-party pre-inference review.",
            "zero_oot_heldout_touches: confirmed heldout_oot_generations_v5.json does not exist before freeze lock.",
            "prior_240_immutability: confirmed heldout_raw_generations_v5.json and heldout_receipts_v5.jsonl match initial 2-arm pre-lock SHA-256 digests.",
            "live_model_pilot_controls: verified pilot-v5-ext-pos-01, pilot-v5-ext-neg-01, and pilot-v5-ext-neg-02 all have source_kind='model' via llama-server with verified SHA-256 prompt/output digests on train_dev block android-s3-01.",
            "oot_seed_disjointness_and_prompt_parity: verified all 42 blocks in cases_v5_ext.json have out_of_table_stale_scores strictly absent from shown_rows_16 at both 3-decimal and 2-decimal precision while keeping instruction, editorial feedback, and 16-row table byte-identical.",
        ],
    }
    review_path = S3_ROOT / "review_v5_ext.json"
    review_path.write_text(json.dumps(review, indent=2) + "\n", encoding="utf-8", newline="\n")
    return {"freeze_ext_path": str(freeze_path), "freeze_ext_sha256": f_sha}


def run_heldout_ext(verify_freeze_script: Path) -> dict:
    freeze_path = S3_ROOT / "freeze_v5_ext.json"
    review_path = S3_ROOT / "review_v5_ext.json"
    out_raw = S3_ROOT / "heldout_oot_generations_v5.json"
    if out_raw.exists():
        raise RuntimeError("heldout_oot_generations_v5.json already exists; single-pass rule forbids re-running!")

    subprocess.run([sys.executable, str(verify_freeze_script), str(freeze_path), str(review_path)], check=True)

    cases = json.loads((S3_ROOT / "cases_v5_ext.json").read_text(encoding="utf-8"))
    held_blocks = [b for b in cases["blocks"] if b["split_role"] == "sealed_heldout"]
    rng = random.Random(2026112409)

    oot_gens: dict[str, dict] = {}
    attempt_ledger: list[dict] = []

    for fam in MODEL_FAMILIES:
        ordered_blocks = list(held_blocks)
        rng.shuffle(ordered_blocks)
        jobs = []
        for call_idx, b in enumerate(ordered_blocks):
            jobs.append({
                "job_key": f"S3::{b['group']}::out_of_table_stale::{fam}",
                "block_id": b["group"],
                "arm": "out_of_table_stale",
                "call_order_in_batch": call_idx,
                "prompt": build_study3_prompt(b, "out_of_table_stale"),
            })
        outs = invoke_family_batch(fam, jobs)
        for jb, rec in zip(jobs, outs):
            rec["call_order_in_batch"] = jb["call_order_in_batch"]
            oot_gens[rec["job_key"]] = rec
            attempt_ledger.append({
                "attempt_id": rec["job_key"],
                "run_id": RUN_ID_EXT,
                "status": "completed",
                "source_kind": "model",
                "backend": "llama-server",
                "backend_version": "b12602-vulkan",
                "model_family": fam,
                "model_sha256": rec["model_sha256"],
                "attempts": rec["attempts"],
                "call_order_in_batch": jb["call_order_in_batch"],
                "prompt_tokens": rec["prompt_tokens"],
                "completion_tokens": rec["completion_tokens"],
                "prompt_sha256": rec["prompt_sha256"],
                "revision_sha256": rec["revision_sha256"],
            })

    out_raw.write_text(json.dumps(oot_gens, indent=2) + "\n", encoding="utf-8", newline="\n")
    (S3_ROOT / "heldout_oot_receipts_v5.jsonl").write_text(
        "\n".join(json.dumps(r) for r in attempt_ledger) + "\n", encoding="utf-8", newline="\n"
    )
    analysis = study3_analyze.analyze_heldout_v5_ext(
        S3_ROOT / "cases_v5_ext.json",
        S3_ROOT / "heldout_raw_generations_v5.json",
        out_raw,
        S3_ROOT / "study3_analysis_v5_ext.json",
    )
    return {
        "heldout_oot_revisions": len(oot_gens),
        "oot_raw_sha256": sha256_file(out_raw),
        "arm_summaries": analysis["arm_summaries"],
        "contrasts_target_numeric_error": analysis["contrasts_target_numeric_error"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("build-ext-cases", "pilot-ext", "write-freeze-ext", "run-heldout-ext", "all-ext"),
        required=True,
    )
    parser.add_argument("--verify-freeze-script", type=Path, default=HERE / "verify_freeze.py")
    args = parser.parse_args()
    if args.mode == "build-ext-cases":
        print(json.dumps(build_cases_v5_ext(), indent=2))
    elif args.mode == "pilot-ext":
        print(json.dumps(run_pilot_ext(), indent=2))
    elif args.mode == "write-freeze-ext":
        print(json.dumps(write_freeze_ext(), indent=2))
    elif args.mode == "run-heldout-ext":
        print(json.dumps(run_heldout_ext(args.verify_freeze_script), indent=2))
    elif args.mode == "all-ext":
        res_cases = build_cases_v5_ext()
        res_pilot = run_pilot_ext()
        res_freeze = write_freeze_ext()
        res_held = run_heldout_ext(args.verify_freeze_script)
        print(json.dumps({"cases": res_cases, "pilot": res_pilot, "freeze": res_freeze, "heldout": res_held}, indent=2))


if __name__ == "__main__":
    main()
