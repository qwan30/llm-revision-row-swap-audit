"""Rebuild inputs, run the post-freeze verifier, and replay recorded inferences."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))

DIGEST = "78b0a71988a541f68f360986abbc7e8213e734b85f3553225993e0391a56dbef"
BUILD = "b12602-418fe97b5"
SYSTEM = ('Determine whether the provided claim is consistent with the corresponding document. '
          'Consistency in this context implies that all information presented in the claim is '
          'substantiated by the document. If not, it should be considered inconsistent. Please '
          'assess the claim\'s consistency with the document by responding with either "Yes" or "No".')
SERVER = "http://127.0.0.1:18167"
RECEIPTS = HERE / "bespoke_scores.jsonl"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    content = json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(content, encoding="utf-8", newline="\n")
    tmp.replace(path)


def sha(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def prompt(document, sentence):
    return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n"
            f"Document: {document}\nClaim: {sentence}<|im_end|>\n<|im_start|>assistant\n")


def prepare():
    from arena_verifiers_v5 import _load_all_cohorts, build_scoped_decontextualized_nli_item
    from schema_gate_v5 import check_v5_schema_passage
    from test_schema_gate_v5 import _scifact_rows

    data = _load_all_cohorts()
    items = []
    for key in ("val120", "S1", "S2C", "S3"):
        for r in data[key]:
            cohort = key
            weight = 1.0
            if key == "val120":
                weight = r["ipw_weight"]
            if key == "S1":
                cohort = "S1-inspected" if r["is_inspected_80"] else "S1-unseen"
                weight = 1.0 if r["is_inspected_80"] else r["unseen_1648_weight"]
            nli = build_scoped_decontextualized_nli_item(r["id"], r["prose"], r["targets"], r["shown_rows"])
            items.append(dict(nli, cohort=cohort, gold=r["factual_gold"], weight=weight,
                              schema=check_v5_schema_passage(r["prose"], r["targets"], r["shown_rows"], pre_audit_locked=True)))

    base = ("On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, "
            "while BM25 + RM3 achieved 0.628 nDCG@10.")
    table = (STUDY / "paper/generated_v4/v5-minimal-pair-probes.tex").read_text(encoding="utf-8")
    suffixes = re.findall(r"^\+ \x60\x60(.+?)''", table, re.MULTILINE)
    if len(suffixes) != 14:
        raise ValueError("Expected 14 documented invalid mutations")
    targets, shown = _scifact_rows()
    for i, suffix in enumerate(["", *suffixes]):
        prose = (base + " " + suffix).strip()
        nli = build_scoped_decontextualized_nli_item(f"RQHU-{i:02}", prose, targets, shown)
        items.append(dict(nli, cohort="challenge", gold=(i == 0), weight=1.0,
                          schema=check_v5_schema_passage(prose, targets, shown, pre_audit_locked=True)))
    sizes = Counter(x["cohort"] for x in items)
    if sizes != {"val120":133, "S1-unseen":281, "S1-inspected":80, "S2C":192, "S3":360, "challenge":15}:
        raise ValueError(sizes)
    if len(items) != len({x["id"] for x in items}):
        raise ValueError("Duplicate arena IDs")
    dump(HERE / "inputs.json", items)
    dump(HERE / "scoped_challenge_inputs.json", [i for i in items if i["cohort"] == "challenge"])


def ask(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(SERVER + path, data=data, headers={"Content-Type": "application/json"})
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def cache():
    out = {}
    if RECEIPTS.exists():
        for line in RECEIPTS.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            key = r["prompt_sha256"]
            if (key in out or not (0 <= r["support"] <= 1) or r["backend"] != BUILD
                    or r["model_sha256"] != DIGEST or len(r["top5"]) != 5):
                raise ValueError(f"Invalid receipt for {key}")
            if not math.isclose(r["support"], math.fsum(math.exp(v["logprob"]) for v in r["top5"]
                                                       if v["token"].lower() == "yes"), abs_tol=1e-12):
                raise ValueError(f"Support does not match logits for {key}")
            out[key] = r["support"]
    return out


def infer(prompt_text, scores, sink):
    key = sha(prompt_text)
    if key in scores:
        return scores[key]
    payload = dict(prompt=prompt_text, n_predict=1, n_probs=5, seed=42, temperature=0,
                   cache_prompt=True, post_sampling_probs=False, stream=False)
    result = ask("/completion", payload)
    top5 = [{"id": x["id"], "token": x["token"], "logprob": x["logprob"]}
            for x in result["completion_probabilities"][0]["top_logprobs"]]
    if result["truncated"] or len(top5) != 5 or result["tokens_predicted"] != 1:
        raise ValueError("Invalid one-token completion")
    support = math.fsum(math.exp(x["logprob"]) for x in top5 if x["token"].lower() == "yes")
    receipt = dict(prompt_sha256=key, top5=top5, output=result["content"], support=support,
                   model_sha256=DIGEST, backend=BUILD, tokens=result["tokens_evaluated"],
                   utc=datetime.now(timezone.utc).isoformat())
    sink.write(json.dumps(receipt, ensure_ascii=False) + "\n")
    sink.flush()
    scores[key] = support
    return support


def prob(row, scores):
    return min(scores[sha(prompt(row["document"], s))] for s in row["sentences"])


def threshold(rows, values):
    clean = [r for r in rows if r["gold"]]
    flawed = [r for r in rows if not r["gold"]]
    ranked = []
    for k in range(10, 991):
        tau = k / 1000
        far = math.fsum(r["weight"] for r in flawed if values[r["id"]] >= tau) / math.fsum(r["weight"] for r in flawed)
        frr = math.fsum(r["weight"] for r in clean if values[r["id"]] < tau) / math.fsum(r["weight"] for r in clean)
        ranked.append((tau, 1 - far - frr))
    best = max(v for _, v in ranked)
    plateau = [t for t, v in ranked if abs(v - best) <= 1e-12]
    return plateau[len(plateau) // 2]


def run():
    props = ask("/props")
    if props["build_info"] != BUILD:
        raise ValueError("Different backend build")
    with Path(props["model_path"]).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Different GGUF model")
    items = read(HERE / "inputs.json")
    scores = cache()
    with RECEIPTS.open("a", encoding="utf-8", newline="\n") as sink:
        doc = "The car was blue."
        pos, neg = [infer(prompt(doc, text), scores, sink) for text in (doc, "The car was red.")]
        if not pos > 0.5 > neg:
            raise RuntimeError(f"Smoke controls failed: {pos}, {neg}")
        for key in ["val120", "challenge", "S1-unseen", "S2C", "S3", "S1-inspected"]:
            rows = [r for r in items if r["cohort"] == key]
            for r in sorted(rows, key=lambda x: (x["document"], x["id"])):
                for sentence in r["sentences"]:
                    infer(prompt(r["document"], sentence), scores, sink)
            if key == "val120":
                t = threshold(rows, {r["id"]: prob(r, scores) for r in rows})
                lock = dict(bespoke_threshold=t, calibration_n=len(rows),
                            calibration_ids_sha256=sha("\n".join(sorted(r["id"] for r in rows))),
                            gguf_sha256=DIGEST, backend=BUILD,
                            inputs_sha256=hashlib.sha256((HERE / "inputs.json").read_bytes()).hexdigest())
                lockfile = HERE / "calibration_lock.json"
                if lockfile.exists() and read(lockfile) != lock:
                    raise ValueError("Existing calibration lock differs")
                dump(lockfile, lock)
            print(key, len(rows), "complete", len(scores), "unique scored prompts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["prepare", "score"])
    args = parser.parse_args()
    (prepare if args.mode == "prepare" else run)()
