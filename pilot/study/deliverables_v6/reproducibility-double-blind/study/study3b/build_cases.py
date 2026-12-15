import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from statistics import mean

from pyarrow.parquet import read_table

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
sys.path.insert(0, str(STUDY))
from study2_substrate import StaticCorpusIndex, read_qrels, score_query_multimetric


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(name, obj):
    (ROOT / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8", newline="\n")


def construct(index, query_ids, scores):
    rng = random.Random(f"20261130-panels-{index}")
    for attempt in range(1, 1001):
        rng.shuffle(query_ids)
        panels = []
        for n in range(0, 60, 3):
            ids = sorted(query_ids[n:n+3])
            pair = [f"{mean(scores[q][m] for q in ids):.3f}" for m in ("BM25", "BM25 + RM3")]
            panels.append({"ids": ids, "scores": pair})
        for stale in panels:
            blocked = {f"{float(v):.2f}" for v in stale["scores"]}
            if len(blocked) != 2:
                continue
            candidates = [p for p in panels if all(f"{float(v):.2f}" not in blocked for v in p["scores"])]
            if len(candidates) < 16:
                continue
            target, replacement, *others = candidates[:16]
            if target["scores"][0] == target["scores"][1]:
                continue
            rows = [stale, *others]
            rng.shuffle(rows)
            slot = (0, 6, 13)[(index - 2) % 3]
            rows.insert(slot, target)
            return {"block": f"T{index:02d}", "attempt": attempt, "split": ["train_dev", "calibration_val"][index] if index < 2 else "sealed_heldout",
                    "target_slot": slot, "replacement_slot": rows.index(stale), "replacement": replacement, "rows": rows}
    raise ValueError(f"Failed to realize membership in block {index}")


def build():
    cache = Path.home() / ".cache/beir_cqadupstack/tex"
    prior = STUDY / "evidence/v4_deconfounded"
    meta = json.loads((prior / "ir_summary_v4.json").read_text())
    files = next(s["files"] for s in meta["subforums"] if s["subforum"] == "tex")
    for name, key in (("corpus.parquet","corpus_sha256"), ("queries.parquet","queries_sha256"), ("qrels_test.tsv","qrels_test_sha256")):
        if digest(cache / name) != files[key]:
            raise ValueError(f"Source digest mismatch for {name}")
    with (prior / "lineage_v4.tsv").open() as src:
        excluded = {r["source_group_id"].split(":")[1] for r in csv.DictReader(src, delimiter="\t") if r["source_group_id"].startswith("tex:")}
    qrels = read_qrels(cache / "qrels_test.tsv")
    available = sorted(set(qrels) - excluded)
    random.Random(20261130).shuffle(available)
    if len(available) < 32 * 60:
        raise ValueError("Insufficient unused queries")
    selected = available[:32*60]
    docs = read_table(cache / "corpus.parquet").to_pydict()
    queries = read_table(cache / "queries.parquet").to_pydict()
    index = StaticCorpusIndex(list(map(str, docs["_id"])), [str(t or "") for t in docs["title"]], [str(t or "") for t in docs["text"]])
    texts = {str(i): str(t or "") for i,t in zip(queries["_id"],queries["text"])}
    scores = {}
    for i,q in enumerate(selected):
        measured, _, _ = score_query_multimetric(index, q, texts[q], qrels[q])
        scores[q] = {m: measured[m]["nDCG@10"] for m in ("BM25", "BM25 + RM3")}
        if (i+1) % 300 == 0:
            print(f"Measured {i+1}/{len(selected)} queries", flush=True)
    save("query_scores.json", scores)
    cases = []
    with (ROOT / "lineage.tsv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out, delimiter="\t", lineterminator="\n")
        writer.writerow(["split","block_id","source_group_id","usage_role"])
        for n in range(32):
            ids = selected[n*60:(n+1)*60]
            case = construct(n, ids[:], scores)
            cases.append(case)
            writer.writerows((case["split"],case["block"],"tex:"+q,"unit") for q in ids)
    save("cases.json", cases)
    save("source.json", {"benchmark": meta["benchmark"], "license": meta["license"], "corpus_commit":meta["corpus_commit"],
        "qrels_commit":meta["qrels_commit"], "source_files":files, "n_prior_excluded":len(excluded),
        "n_available":len(available), "n_selected":len(selected), "prior_lineage_sha256":digest(prior / "lineage_v4.tsv")})


if __name__ == "__main__":
    build()
