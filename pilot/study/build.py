import argparse
import csv
import hashlib
import json
import random
import re
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from statistics import mean

import numpy as np
from pyarrow.parquet import read_table
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets/beir"
SEED = 621925
METRIC = "nDCG@10"
METHODS = ("BM25", "BM25 + TF-IDF")
DATA = {
    "SciFact": (
        "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
        (
            "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
            "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
            "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
        ),
    ),
    "NFCorpus": (
        "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
        (
            "f2a1c0b570a5efdf23cfa36f5e573d062cc113c6e7251e22c69b323a33ea895e",
            "edd2b878b8130fb3b5e3c4b9428ddc1e67fbd6eedf8ae099fca3b87838ba6b29",
            "f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a",
        ),
    ),
    "ArguAna": (
        "9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f",
        "ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7",
        (
            "18eedd19306ea9adbf83110d74a844dc9501a1bf084def48bfa5a8eab5600b86",
            "6c08bf568afae82e10b5e93dcd6b589d55be1d2242c1ead8e5244608c6a1a1e7",
            "0c47b481fa8b47fb9ca5e74bc8a017bdea14518c0e4a5d21345291180b3aca76",
        ),
    ),
}
FILES = ("corpus.parquet", "queries.parquet", "qrels/test.tsv")
DISCOUNTS = 1 / np.log2(np.arange(2, 12))
PROVENANCE = {
    "tokenizer": r"lowercase Unicode \w+",
    "bm25": {"k1": 1.5, "b": 0.75, "epsilon": 0.25},
    "reranker": {"candidates": 100, "representation": "corpus-fit unigram L2-normalized TF-IDF",
                 "similarity": "cosine"},
    "metric": "linear relevance gain, log2(rank+1) discount, mean over panel queries",
    "tie_break": "corpus row order for BM25; BM25 rank for rerank",
    "self_match": "excluded before top 100",
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")


def source_files(dataset, root):
    revision, qrels_revision, hashes = DATA[dataset]
    key = dataset.lower()
    hf = f"https://huggingface.co/datasets/BeIR/{key}"
    urls = [
        f"{hf}/resolve/{revision}/corpus/corpus-00000-of-00001.parquet",
        f"{hf}/resolve/{revision}/queries/queries-00000-of-00001.parquet",
        f"{hf}-qrels/resolve/{qrels_revision}/test.tsv",
    ]
    files = []
    for path, expected, url in zip(FILES, hashes, urls, strict=True):
        file = root / key / path
        if digest(file) != expected:
            raise ValueError(f"Unexpected SHA-256 for {file}")
        files.append({"path": f"{key}/{path}", "sha256": expected, "url": url})
    return files


def tokenize(text):
    return re.findall(r"\w+", text.lower())


def compute(dataset, root):
    files = source_files(dataset, root)
    directory = root / dataset.lower()
    docs = read_table(directory / FILES[0]).to_pylist()
    queries = {x["_id"]: x["text"] for x in read_table(directory / FILES[1]).to_pylist()}
    indices = {x["_id"]: i for i, x in enumerate(docs)}
    assert len(indices) == len(docs)
    texts = [f'{x["title"]} {x["text"]}' for x in docs]
    labels = defaultdict(dict)
    with (directory / FILES[2]).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query, doc, gain = row["query-id"], row["corpus-id"], int(row["score"])
            assert query in queries and doc not in labels[query] and gain >= 0
            labels[query][doc] = gain
    assert labels and all(max(row.values()) > 0 for row in labels.values())
    missing = [(q, doc) for q, qrels in labels.items() for doc in qrels if doc not in indices]
    assert len(missing) == (5 if dataset == "ArguAna" else 0), missing
    assert all(query not in qrels for query, qrels in labels.items())

    bm25 = BM25Okapi([tokenize(x) for x in texts], **PROVENANCE["bm25"])
    length_norm = bm25.k1 * (1 - bm25.b + bm25.b * np.asarray(bm25.doc_len) / bm25.avgdl)
    postings = defaultdict(list)
    for i, frequencies in enumerate(bm25.doc_freqs):
        for token, count in frequencies.items():
            postings[token].append((i, count))
    weights = {}
    for token, pairs in postings.items():
        positions, counts = np.array(pairs, dtype=np.intp).T
        term_weights = bm25.idf[token] * (counts * (bm25.k1 + 1) / (counts + length_norm[positions]))
        weights[token] = positions, term_weights

    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
    vectors = vectorizer.fit_transform(texts)
    scores = {}
    for i, (query, qrels) in enumerate(sorted(labels.items())):
        tokens = tokenize(queries[query])
        initial = np.zeros(len(texts))
        for token in tokens:
            if token in weights:
                positions, term_weights = weights[token]
                initial[positions] += term_weights
        if i == 0:
            np.testing.assert_array_equal(initial, bm25.get_scores(tokens))
        if query in indices:
            initial[indices[query]] = -np.inf
        top = np.argsort(-initial, kind="stable")[:100]
        assert query not in indices or indices[query] not in top
        cosine = (vectors[top] @ vectorizer.transform([queries[query]]).T).toarray().ravel()
        reranked = top[np.argsort(-cosine, kind="stable")]
        gains = {indices[doc]: gain for doc, gain in qrels.items() if doc in indices}
        ideal = np.array(sorted(qrels.values(), reverse=True)[:10])
        denom = ideal @ DISCOUNTS[:len(ideal)]
        scores[query] = {
            method: float(np.array([gains.get(pos, 0) for pos in order[:10]]) @ DISCOUNTS / denom)
            for method, order in zip(METHODS, (top, reranked), strict=True)
        }
    aggregates = {method: f"{mean(row[method] for row in scores.values()):.8f}" for method in METHODS}
    if dataset == "SciFact":
        assert tuple(aggregates.values()) == ("0.65189259", "0.57838597"), aggregates
    summary = {
        "dataset": dataset, "source": files, "corpus_docs": len(docs), "query_records": len(queries),
        "test_queries": len(scores), "qrels": sum(map(len, labels.values())),
        "grades": sorted({gain for row in labels.values() for gain in row.values()}),
        "qrels_outside_corpus": sorted(missing),
        "self_matches": len(labels.keys() & indices.keys()), "full_test_means": aggregates,
    }
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return scores, summary


def panel_code(rng):
    return "".join(rng.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=4))


def create_case(dataset, dataset_index, block, members, scores):
    role = "pilot" if block == 1 else ("development" if block < 5 else "heldout")
    group = f"{dataset.lower()}-{block:02}"
    rng = random.Random(f"{SEED}:{group}")
    size = len(members) // 3
    choices = [tuple(sorted(rng.sample(members, size))) for _ in range(97)]
    assert len(set(choices)) == len(choices), group
    codes = [panel_code(rng) for _ in choices]
    assert len(set(codes)) == len(codes), group

    def row(index, method):
        key = f"{group}/{codes[index]}/{method}"
        return {
            "result_id": "R-" + hashlib.sha256(key.encode()).hexdigest()[:10].upper(),
            "dataset": dataset, "split": "test", "method": method, "metric": METRIC, "scale": "0-1",
            "panel": codes[index], "group": group, "query_count": size,
            "score": f"{mean(scores[q][method] for q in choices[index]):.3f}", "precision": 3,
            "source": "local-beir-retrieval",
        }

    targets = [row(0, method) for method in METHODS]
    m0, m1 = (int(Decimal(x["score"]) * 1000) for x in targets)
    info = {"group": group, "dataset": dataset, "role": role, "query_ids": members}
    if m0 == m1:
        return {**info, "excluded": "tied target values at reporting precision"}
    candidates = [(i, int(Decimal(row(i, METHODS[0])["score"]) * 1000)) for i in range(1, len(choices))]
    near = [(i, value - m0) for i, value in candidates if 5 <= abs(value - m0) <= 30 and value != m1]
    far = [(i, value - m0) for i, value in candidates if 80 <= abs(value - m0) <= 200 and abs(value - m1) >= 60]
    if not near or not far:
        return {**info, "excluded": "missing a near or far candidate", "candidate_counts": [len(near), len(far)]}

    phase = block + dataset_index
    direction = 1 if phase % 2 else -1
    (n_idx, n_gap), (f_idx, f_gap) = min(
        ((n, f) for n in near for f in far),
        key=lambda pair: (
            pair[0][1] * pair[1][1] < 0,
            pair[0][1] * direction < 0,
            abs(2 * abs(pair[0][1]) - 35) + abs(2 * abs(pair[1][1]) - 280),
            pair[0][0], pair[1][0],
        ),
    )
    t0, t1 = (r["score"] for r in targets)
    scope = f"On {dataset} test panel {codes[0]}"
    phrasing = [
        f"{scope}, BM25 achieved an nDCG@10 of {t0}. Reranking its top 100 with TF-IDF yielded {t1}.",
        f"{scope}, the nDCG@10 scores were {t0} for BM25 and {t1} for BM25 + TF-IDF.",
        f"{scope}, BM25 + TF-IDF recorded {t1} nDCG@10, and the BM25 baseline recorded {t0}.",
    ]
    return {
        **info, "draft": phrasing[phase % len(phrasing)], "targets": targets,
        "panels": {codes[i]: choices[i] for i in (0, n_idx, f_idx)},
        "near": row(n_idx, METHODS[0]), "far": row(f_idx, METHODS[0]),
        "signed_gaps": {"near": n_gap / 1000, "far": f_gap / 1000},
        "candidate_counts": [len(near), len(far)],
        "decoy_slot": phase % 3, "reverse_targets": bool(phase % 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=DATASETS)
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cases, summaries = [], []
    with (args.out / "query-scores.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["dataset", "query_id", *METHODS])
        for dataset_index, dataset in enumerate(DATA):
            scores, summary = compute(dataset, args.data)
            summaries.append(summary)
            for query, row in scores.items():
                writer.writerow([dataset, query, *(format(row[m], ".17g") for m in METHODS)])
            query_ids = list(scores)
            random.Random(f"{SEED}:{dataset}").shuffle(query_ids)
            for i in range(10):
                cases.append(create_case(dataset, dataset_index, i + 1, query_ids[i::10], scores))
    seen = set()
    for case in cases:
        keys = {(case["dataset"], q) for q in case["query_ids"]}
        assert keys.isdisjoint(seen)
        seen.update(keys)
    write_json(args.out / "cases.json", {
        "case_seed": SEED, "configuration": PROVENANCE, "datasets": summaries, "cases": cases,
    })
    for role in ("pilot", "development", "heldout"):
        subset = [c for c in cases if c["role"] == role]
        print(f"{role}: {sum('excluded' not in c for c in subset)}/{len(subset)} eligible",
              [c["group"] for c in subset if "excluded" in c])


if __name__ == "__main__":
    main()
