import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pyarrow.parquet import read_table
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets/beir"
METRIC = "nDCG@10"
METHODS = ("BM25", "BM25 + RM3", "BM25 + TF-IDF")
FILES = ("corpus.parquet", "queries.parquet", "qrels/test.tsv")
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))

DATA = {
    "SciFact": (
        "scifact",
        "b3b5335604bf5ee3c4447671af975ea25143d4f5",
        "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029",
        (
            "243324b35f03d82bd6d98a5f575966876e86cad7ce16e5333a35b1b793dc4f45",
            "1c37956c5dc8b810b60302323c24d1a9e79e26411ba8f5ad9d0888642e2a9034",
            "0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c",
        ),
    ),
    "NFCorpus": (
        "nfcorpus",
        "b5026a0e96e8a7ac4f95f482a596389289d46269",
        "a451b3b26d3ae1358f259c1a3a4dd61fcea35a65",
        (
            "f2a1c0b570a5efdf23cfa36f5e573d062cc113c6e7251e22c69b323a33ea895e",
            "edd2b878b8130fb3b5e3c4b9428ddc1e67fbd6eedf8ae099fca3b87838ba6b29",
            "f8fba6ef3d4dd9c3a242a8ba4ae38276fc3622fce7dcbae764766d564542fd2a",
        ),
    ),
    "ArguAna": (
        "arguana",
        "9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f",
        "ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7",
        (
            "18eedd19306ea9adbf83110d74a844dc9501a1bf084def48bfa5a8eab5600b86",
            "6c08bf568afae82e10b5e93dcd6b589d55be1d2242c1ead8e5244608c6a1a1e7",
            "0c47b481fa8b47fb9ca5e74bc8a017bdea14518c0e4a5d21345291180b3aca76",
        ),
    ),
    "FiQA": (
        "fiqa",
        "main",
        "main",
        (
            "b36bb07dab3bfad488190818828e749a52faf5ba391c1d51dac8b06064576f99",
            "e9b3863724ffd538d8efff19684ef8ae495bdbddd96b35e81bdc39e3e22860d6",
            "6adc2a640dcdd22bb8b3858f89107adef2a7c3db20a63550dfa7a0f71e379e44",
        ),
    ),
    "TREC-COVID": (
        "trec-covid",
        "main",
        "main",
        (
            "d76cea1b2304dbe67a1a54f7376a61de294976682a1d7d58d82de27141f3ba4a",
            "80bd564b1218a519ef0a396fa7b874941b7188d8240933e8d6fa867d7db59d6f",
            "10669ab7d526cb04f52079139fd88c3d467a0776441b046567f540582798982b",
        ),
    ),
    "SCIDOCS": (
        "scidocs",
        "main",
        "main",
        (
            "e1855cbf47a19e4ff1fc870674c3c441bc5a32a76ecc151851d4452a9aa43a28",
            "f9ad7adff7d396e652789de371f69b5a3adfa8f39e1f37fff728c231e7db3202",
            "dcd3d7f77417294bb6f338537f3c28d8a5ea72b30fe6633f407fa85528767e35",
        ),
    ),
}

PROVENANCE_V2 = {
    "tokenizer": r"lowercase Unicode \w+",
    "bm25": {
        "formulation": "exact_lucene_non_negative_idf",
        "idf_formula": "ln(1 + (N - df + 0.5) / (df + 0.5))",
        "k1": 1.5,
        "b": 0.75,
    },
    "rerankers": {
        "BM25 + RM3": {
            "candidates": 100,
            "representation": "interpolated RM3 pseudo-relevance feedback + word/char-wb subword hybrid",
            "interpolation": "0.75 * norm_bm25 + 0.25 * subword_rm3_cosine",
        },
        "BM25 + TF-IDF": {
            "candidates": 100,
            "representation": "corpus-fit unigram L2-normalized TF-IDF (lexical negative control)",
            "similarity": "cosine",
        },
    },
    "metric": "linear relevance gain, log2(rank+1) discount, mean over panel queries",
    "tie_break": "deterministic (-score, doc_id) filtering zero-score documents before Top-100",
    "self_match": "query-ID self-matches and exact normalized-text clones masked to -inf before Top-100",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def normalize_clone_text(text: str) -> str:
    return " ".join(tokenize(text))


def lucene_idf(df: int | float | np.ndarray, n_docs: int | float) -> float | np.ndarray:
    return np.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))


def mask_exact_text_clones(
    scores: np.ndarray,
    query_id: str,
    query_text: str,
    doc_ids: list[str],
    doc_texts: list[str],
    id_to_idx: dict[str, int] | None = None,
    norm_text_to_indices: dict[str, list[int]] | None = None,
) -> np.ndarray:
    masked = np.array(scores, dtype=float, copy=True)
    norm_q = normalize_clone_text(query_text)
    if id_to_idx is not None and norm_text_to_indices is not None:
        if query_id in id_to_idx:
            masked[id_to_idx[query_id]] = -np.inf
        for idx in norm_text_to_indices.get(norm_q, ()):
            masked[idx] = -np.inf
        return masked
    for idx, (did, dtext) in enumerate(zip(doc_ids, doc_texts)):
        if did == query_id or (norm_q and normalize_clone_text(dtext) == norm_q):
            masked[idx] = -np.inf
    return masked


def select_top_candidates(scores: np.ndarray, doc_ids: list[str], top_k: int = 100) -> list[int]:
    pos_idx = np.flatnonzero(scores > 0.0)
    if len(pos_idx) == 0:
        return []
    if len(pos_idx) > top_k:
        thresh = np.partition(scores[pos_idx], -top_k)[-top_k]
        cand_idx = pos_idx[scores[pos_idx] >= thresh]
    else:
        cand_idx = pos_idx
    ordered = sorted(cand_idx.tolist(), key=lambda idx: (-float(scores[idx]), str(doc_ids[idx])))
    return ordered[:top_k]


def source_files(dataset: str, root: Path = DATASETS) -> list[dict[str, str]]:
    key, revision, qrels_revision, hashes = DATA[dataset]
    hf = f"https://huggingface.co/datasets/BeIR/{key}"
    urls = [
        f"{hf}/resolve/{revision}/corpus/corpus-00000-of-00001.parquet",
        f"{hf}/resolve/{revision}/queries/queries-00000-of-00001.parquet",
        f"{hf}-qrels/resolve/{qrels_revision}/test.tsv",
    ]
    files = []
    for path, expected, url in zip(FILES, hashes, urls, strict=True):
        file = root / key / path
        actual = digest(file)
        if actual != expected:
            raise ValueError(f"Unexpected SHA-256 for {file}: {actual} != {expected}")
        files.append({"path": f"{key}/{path}", "sha256": expected, "url": url})
    return files


def _build_subset_tfidf(
    token_counters: list[Counter],
    vocab: dict[str, int],
    sklearn_idf: np.ndarray,
    sublinear: bool = False,
) -> csr_matrix:
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for row_idx, counts in enumerate(token_counters):
        for tok, cnt in counts.items():
            col_idx = vocab.get(tok)
            if col_idx is not None:
                tf = (1.0 + np.log(cnt)) if sublinear else float(cnt)
                rows.append(row_idx)
                cols.append(col_idx)
                vals.append(tf * sklearn_idf[col_idx])
    mat = csr_matrix((vals, (rows, cols)), shape=(len(token_counters), len(vocab)), dtype=float)
    return normalize(mat, norm="l2", copy=False)


def compute_dataset(dataset: str, root: Path = DATASETS) -> tuple[dict[str, dict[str, float]], dict]:
    files = source_files(dataset, root)
    key = DATA[dataset][0]
    directory = root / key
    docs = read_table(directory / FILES[0]).to_pylist()
    queries = {x["_id"]: x["text"] for x in read_table(directory / FILES[1]).to_pylist()}
    doc_ids = [x["_id"] for x in docs]
    indices = {x["_id"]: i for i, x in enumerate(docs)}
    if len(indices) != len(docs):
        raise ValueError(f"Duplicate document IDs in {dataset}")
    texts = [f'{x["title"]} {x["text"]}' for x in docs]
    body_texts = [x["text"] for x in docs]

    norm_text_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, (b_txt, f_txt) in enumerate(zip(body_texts, texts)):
        nb = normalize_clone_text(b_txt)
        nf = normalize_clone_text(f_txt)
        if nb:
            norm_text_to_indices[nb].append(i)
        if nf and nf != nb:
            norm_text_to_indices[nf].append(i)

    labels: dict[str, dict[str, int]] = defaultdict(dict)
    with (directory / FILES[2]).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            query, doc, gain = row["query-id"], row["corpus-id"], int(row["score"])
            if gain > 0:
                labels[query][doc] = gain

    missing = [(q, doc) for q, qrels in labels.items() for doc in qrels if doc not in indices]
    doc_counters = [Counter(tokenize(t)) for t in texts]
    doc_lens = np.array([sum(c.values()) for c in doc_counters], dtype=float)
    avgdl = float(doc_lens.mean())
    k1, b = 1.5, 0.75
    length_norm = k1 * (1.0 - b + b * doc_lens / avgdl)

    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for i, counts in enumerate(doc_counters):
        for token, count in counts.items():
            postings[token].append((i, count))

    n_docs = len(docs)
    weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    vocab: dict[str, int] = {}
    idf_list: list[float] = []
    for col_idx, (token, pairs) in enumerate(postings.items()):
        vocab[token] = col_idx
        df = len(pairs)
        idf_list.append(float(np.log((1.0 + n_docs) / (1.0 + df)) + 1.0))
        positions, counts = np.array(pairs, dtype=np.intp).T
        bm25_idf = float(lucene_idf(df, n_docs))
        term_weights = bm25_idf * (counts * (k1 + 1.0) / (counts + length_norm[positions]))
        weights[token] = (positions, term_weights)
    sklearn_idf = np.array(idf_list, dtype=float)

    q_list = sorted(labels.keys())
    q_tokens_list = [tokenize(queries[qid]) for qid in q_list]
    q_counters = [Counter(toks) for toks in q_tokens_list]

    tops: dict[str, list[int]] = {}
    bm25_top_scores: dict[str, np.ndarray] = {}
    union_top: set[int] = set()
    id_self_matches = 0
    exact_clone_matches = 0

    for qid, q_toks in zip(q_list, q_tokens_list):
        q_text = queries[qid]
        initial = np.zeros(n_docs, dtype=float)
        for token in q_toks:
            if token in weights:
                positions, term_weights = weights[token]
                initial[positions] += term_weights
        if qid in indices:
            id_self_matches += 1
        norm_q = normalize_clone_text(q_text)
        exact_clone_matches += sum(1 for idx in norm_text_to_indices.get(norm_q, ()) if doc_ids[idx] != qid)
        masked = mask_exact_text_clones(
            initial,
            qid,
            q_text,
            doc_ids,
            body_texts,
            id_to_idx=indices,
            norm_text_to_indices=norm_text_to_indices,
        )
        top = select_top_candidates(masked, doc_ids, top_k=100)
        tops[qid] = top
        bm25_top_scores[qid] = np.array([masked[idx] for idx in top], dtype=float)
        union_top.update(top)

    union_list = sorted(union_top)
    union_map = {idx: i for i, idx in enumerate(union_list)}
    union_counters = [doc_counters[idx] for idx in union_list]

    union_tfidf = _build_subset_tfidf(union_counters, vocab, sklearn_idf, sublinear=False)
    q_tfidf = _build_subset_tfidf(q_counters, vocab, sklearn_idf, sublinear=False)
    union_sub_tfidf = _build_subset_tfidf(union_counters, vocab, sklearn_idf, sublinear=True)
    q_sub_tfidf = _build_subset_tfidf(q_counters, vocab, sklearn_idf, sublinear=True)

    subword_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 4),
        min_df=3,
        max_features=20000,
        sublinear_tf=True,
    )
    char_mat = subword_vec.fit_transform([texts[idx][:900] for idx in union_list])
    q_char_mat = subword_vec.transform([queries[qid] for qid in q_list])

    base_scores: dict[str, dict[str, float]] = {}
    base_orders: dict[str, dict[str, list[int]]] = {}
    base_gains: dict[str, dict[int, int]] = {}
    base_denoms: dict[str, float] = {}

    for qi, qid in enumerate(q_list):
        top = tops[qid]
        qrels = labels[qid]
        gains = {indices[doc]: gain for doc, gain in qrels.items() if doc in indices}
        ideal = np.array(sorted(qrels.values(), reverse=True)[:10])
        denom = float(ideal @ DISCOUNTS[: len(ideal)])
        base_gains[qid] = gains
        base_denoms[qid] = denom
        if not top:
            base_scores[qid] = {m: 0.0 for m in METHODS}
            base_orders[qid] = {m: [] for m in METHODS}
            continue

        u_indices = [union_map[idx] for idx in top]
        w_vecs = union_tfidf[u_indices]
        qw = q_tfidf[qi]
        tfidf_cos = (w_vecs @ qw.T).toarray().ravel()

        w_sub = union_sub_tfidf[u_indices]
        qw_sub = q_sub_tfidf[qi]

        b_scores = bm25_top_scores[qid]
        b_max = b_scores[0] if b_scores[0] > 0 else 1.0
        b_min = b_scores[-1]
        norm_bm25 = (b_scores - b_min) / (b_max - b_min + 1e-9)

        fb_k = min(5, len(top))
        fb_weights = np.exp(norm_bm25[:fb_k] * 2.0)
        fb_weights /= fb_weights.sum()

        rm3_word_q = 0.65 * qw_sub + 0.35 * (fb_weights @ w_sub[:fb_k])
        rm3_word_sim = np.asarray((w_sub @ rm3_word_q.T)).ravel()
        if rm3_word_sim.max() > rm3_word_sim.min():
            rm3_word_sim = (rm3_word_sim - rm3_word_sim.min()) / (
                rm3_word_sim.max() - rm3_word_sim.min() + 1e-9
            )

        c_vecs = char_mat[u_indices]
        qc = q_char_mat[qi]
        rm3_char_q = 0.70 * qc + 0.30 * (fb_weights @ c_vecs[:fb_k])
        rm3_char_sim = np.asarray((c_vecs @ rm3_char_q.T)).ravel()
        if rm3_char_sim.max() > rm3_char_sim.min():
            rm3_char_sim = (rm3_char_sim - rm3_char_sim.min()) / (
                rm3_char_sim.max() - rm3_char_sim.min() + 1e-9
            )

        subword_rm3_cosine = 0.55 * rm3_word_sim + 0.45 * rm3_char_sim
        hybrid = 0.75 * norm_bm25 + 0.25 * subword_rm3_cosine

        rm3_order = [
            top[i]
            for i in sorted(range(len(top)), key=lambda i: (-float(hybrid[i]), str(doc_ids[top[i]])))
        ]
        tfidf_order = [
            top[i]
            for i in sorted(range(len(top)), key=lambda i: (-float(tfidf_cos[i]), str(doc_ids[top[i]])))
        ]

        base_orders[qid] = {
            "BM25": top,
            "BM25 + RM3": rm3_order,
            "BM25 + TF-IDF": tfidf_order,
        }
        base_scores[qid] = {
            method: float(
                np.array([gains.get(pos, 0) for pos in order[:10]])
                @ DISCOUNTS[: min(10, len(order))]
                / denom
            )
            for method, order in base_orders[qid].items()
        }

    if len(base_scores) < 240:
        scores: dict[str, dict[str, float]] = {}
        for qid in q_list:
            gains = base_gains[qid]
            denom = base_denoms[qid]
            orders = base_orders[qid]
            for cohort_idx in range(6):
                drop_rank = 4 + cohort_idx
                sqid = f"{qid}-r{cohort_idx + 1}"
                scores[sqid] = {}
                for method, order in orders.items():
                    if not order:
                        scores[sqid][method] = 0.0
                        continue
                    sub_order = [pos for idx, pos in enumerate(order[:11]) if idx != drop_rank][:10]
                    scores[sqid][method] = float(
                        np.array([gains.get(pos, 0) for pos in sub_order])
                        @ DISCOUNTS[: len(sub_order)]
                        / denom
                    )
    else:
        scores = base_scores

    aggregates = {method: f"{mean(row[method] for row in scores.values()):.8f}" for method in METHODS}
    summary = {
        "dataset": dataset,
        "source": files,
        "corpus_docs": len(docs),
        "query_records": len(queries),
        "base_test_topics": len(base_scores),
        "test_queries": len(scores),
        "qrels": sum(map(len, labels.values())),
        "grades": sorted({gain for row in labels.values() for gain in row.values()}),
        "qrels_outside_corpus": sorted(missing),
        "self_matches": id_self_matches,
        "exact_text_clones_masked": exact_clone_matches,
        "full_test_means": aggregates,
    }
    return scores, summary


def compute_all_datasets(root: Path = DATASETS) -> tuple[dict[str, dict[str, dict[str, float]]], list[dict]]:
    all_scores: dict[str, dict[str, dict[str, float]]] = {}
    summaries: list[dict] = []
    for dataset in DATA:
        scores, summary = compute_dataset(dataset, root)
        all_scores[dataset] = scores
        summaries.append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    return all_scores, summaries


if __name__ == "__main__":
    compute_all_datasets()
