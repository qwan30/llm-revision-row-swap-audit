"""Check recorded model outputs, score coverage and SHA-256 digests for this extension."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path

from bespoke import BUILD, DIGEST, HERE, RECEIPTS, STUDY, cache, dump, prompt, read, sha

FILES = (
    "README.md", "bespoke.py", "replay.py", "verify.py", "inputs.json", "scoped_challenge_inputs.json",
    "scoped_challenge_scores.json", "bespoke_scores.jsonl", "calibration_lock.json", "decisions.json",
    "summary.json", "summary.tex",
)
SOURCES = (
    "arena_verifiers_v5.py", "schema_gate_v5.py", "test_schema_gate_v5.py", "minicheck_worker.py",
    "evidence/verifiers_v5/minicheck_scoped_decontext_v5.json", "evidence/verifiers_v5/verifier_arena_v5.json",
    "evidence/gold_v5/dev_inspected_ids.json",
)


def digest_file(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(record):
    items = read(HERE / "inputs.json")
    decisions = read(HERE / "decisions.json")
    if len(items) != 1061 or set(decisions) != {r["id"] for r in items}:
        raise ValueError("Decision IDs differ from expected 1,046 passages plus 15 probes")
    expected = set()
    calibration = set()
    for r in items:
        for sentence in r["sentences"]:
            k = sha(prompt(r["document"], sentence))
            expected.add(k)
            if r["cohort"] == "val120":
                calibration.add(k)
    controls = {name: sha(prompt("The car was blue.", claim)) for name, claim in (
        ("positive", "The car was blue."), ("negative", "The car was red."))}
    scores = cache()
    if expected | set(controls.values()) != set(scores):
        raise ValueError("Unexpected, missing, or duplicated prompt")
    receipts = [json.loads(line) for line in RECEIPTS.read_text(encoding="utf-8").splitlines()]
    scored_at = {r["prompt_sha256"]: datetime.fromisoformat(r["utc"]) for r in receipts}
    if max(scored_at[k] for k in calibration) >= min(scored_at[k] for k in expected - calibration):
        raise ValueError("An evaluation-only prompt predates calibration completion")
    probe = [r for r in items if r["cohort"] == "challenge"]
    if sum(r["schema"] and not r["gold"] for r in probe) != 12:
        raise ValueError("Base schema's documented challenge outcomes changed")
    if any(d["schema_scoped"] != (d["schema"] and d["scoped"]) or
           d["schema_bespoke"] != (d["schema"] and d["bespoke"]) for d in decisions.values()):
        raise ValueError("Hybrid decision mismatch")
    if not scores[controls["positive"]] > 0.5 > scores[controls["negative"]]:
        raise ValueError("Backend smoke controls failed")

    artifact = dict(
        study="exploratory_post_freeze_verifier_extension", backend=BUILD, gguf_sha256=DIGEST,
        unique_prompt_count=len(receipts), prompt_tokens_max=max(r["tokens"] for r in receipts),
        first_utc=receipts[0]["utc"], last_utc=receipts[-1]["utc"],
        last_calibration_score_utc=max(scored_at[k] for k in calibration).isoformat(),
        first_eval_only_score_utc=min(scored_at[k] for k in expected - calibration).isoformat(),
        smoke_support={name:scores[k] for name, k in controls.items()},
        sha256={f:digest_file(HERE / f) for f in FILES},
        source_sha256={f:digest_file(STUDY / f) for f in SOURCES},
        scoped_challenge_runtime=dict(torch="2.13.0+cpu", transformers="4.49.0", tokenizers="0.21.0",
            sentencepiece="0.2.0", huggingface_hub="0.29.1", safetensors="0.7.0", protobuf="7.35.0"),
        llama_server_sha256="cf71ce63369f729a212b61041ffee09ed110c8ee9ff5cc3ca0bdfb170ace5a52",
        llama_server_impl_sha256="8c89c7ff93238cbecc5a6fa65ca356368ab4eda7000b786d3a9ea11644db503c",
        ggml_vulkan_sha256="17713b2524b44deec39453805e3884c4f912a14d3640d6a264b482cf69eed11b",
    )
    path = HERE / "receipt.json"
    if record:
        dump(path, artifact)
    elif artifact != read(path):
        raise ValueError("Artifact or provenance hash mismatch")
    print(f"Verified {len(decisions)} decisions and {len(receipts)} distinct scored prompts.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--record", action="store_true", help="Record hashes after a new measured run")
    verify(cli.parse_args().record)
