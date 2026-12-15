from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pyarrow.parquet import read_table
from scipy import stats
from scipy.sparse import csr_matrix

HERE = Path(__file__).resolve().parent
DATASETS = HERE.parents[1] / "datasets/beir"
METRIC = "nDCG@10"
METHODS = ("BM25", "BM25 + RM3", "BM25 + TF-IDF")
FILES = ("corpus.parquet", "queries.parquet", "qrels/test.tsv")
DISCOUNTS = 1.0 / np.log2(np.arange(2, 12))
WORD_RE = re.compile(r"\w+")
LUCENE_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
})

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
        None,
        None,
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
        "b1d38b5e8f78c4a5820bce2b7ec2db54911d7690dc601e76811846b211180bd8",
        None,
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
        None,
        None,
    ),
    "FiQA": (
        "fiqa",
        "979c7a7cb5ccc6ca009792241fa1250b98055dd",
        "252958f2d646e22cab6d0c72dd3f0d5de6d0655a",
        (
            "b36bb07dab3bfad488190818828e749a52faf5ba391c1d51dac8b06064576f99",
            "e9b3863724ffd538d8efff19684ef8ae495bdbddd96b35e81bdc39e3e22860d6",
            "6adc2a640dcdd22bb8b3858f89107adef2a7c3db20a63550dfa7a0f71e379e44",
        ),
        "03b27e547cd29dc721c3b93ce8ddd70df6b2d0ce954d8ef3659d386e8cd72c11",
        None,
    ),
    "SCIDOCS": (
        "scidocs",
        "acebceec772628c6679d76d6cff30ad517d17f4e",
        "735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc",
        (
            "e1855cbf47a19e4ff1fc870674c3c441bc5a32a76ecc151851d4452a9aa43a28",
            "f9ad7adff7d396e652789de371f69b5a3adfa8f39e1f37fff728c231e7db3202",
            "dcd3d7f77417294bb6f338537f3c28d8a5ea72b30fe6633f407fa85528767e35",
        ),
        None,
        None,
    ),
    "Quora": (
        "quora",
        "54934c6ffc800b0928b057f047315b5d1a1d71d8",
        "7906857d63e4b4d41fd16c954c929c3ff3c580d9",
        (
            "acabe3fb0a48ee43af17fbc155daf0ffae3d1089ce6a435e538e0c331d8289c5",
            "a827cb89605e5b959b7a23454a9b1421a3aebb1a8bb94400f455ac381f1ce82b",
            "3c5b3e6bd9a26ecf67271bf0f856aa87cc4e71fa3665b32cc0ec906d7711fddb",
        ),
        "9a53340e9703f5a529d3d1a0a573387e8255e10d656953d30df03736a859e409",
        1000,
    ),
}

BEIR_TABLE2_BM25 = {
    "SciFact": 0.665,
    "NFCorpus": 0.325,
    "ArguAna": 0.315,
    "FiQA": 0.236,
    "SCIDOCS": 0.158,
    "Quora": 0.789,
}

PROVENANCE_V2 = {
    "tokenizer": r"lowercase Unicode \w+ with Lucene 33-word English stopword list (no stemming, flat title+text)",
    "bm25": {
        "formulation": "exact_lucene_non_negative_idf",
        "idf_formula": "ln(1 + (N - df + 0.5) / (df + 0.5))",
        "k1": 1.2,
        "b": 0.75,
    },
    "rerankers": {
        "BM25 + RM3": {
            "formulation": "full_corpus_rm3_relevance_language_model",
            "fb_docs": 10,
            "fb_terms": 20,
            "orig_query_weight": 0.5,
            "transductive_batch_fitting": False,
        },
        "BM25 + TF-IDF": {
            "formulation": "static_corpus_unigram_tfidf_cosine_top100_reranker",
            "candidates": 100,
            "blend": "static_corpus_l2_tfidf_cosine_over_bm25_top100",
            "role": "static_lexical_control",
        },
    },
    "tie_breaking": "trec_eval_exact_(-score, doc_id_descending)",
    "masking": "text_verified_id_self_match_and_exact_normalized_text_clone_masking",
    "ndcg": "linear gain, log2(rank + 1) discount, missing corpus qrel doc_id = zero retrieved gain, ideal gain retained",
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def tokenize(text: str, drop_stopwords: bool = True) -> list[str]:
    toks = WORD_RE.findall(str(text).lower())
    if drop_stopwords:
        return [t for t in toks if t not in LUCENE_EN_STOPWORDS]
    return toks


def norm_text(text: str) -> str:
    return " ".join(WORD_RE.findall(str(text).lower()))


def read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            score = int(float(row["score"]))
            if score > 0:
                qrels[str(row["query-id"])][str(row["corpus-id"])] = score
    return dict(qrels)


def build_desc_rank(doc_ids: list[str]) -> np.ndarray:
    order = sorted(range(len(doc_ids)), key=lambda i: doc_ids[i], reverse=True)
    ranks = np.empty(len(doc_ids), dtype=np.int32)
    for r, idx in enumerate(order):
        ranks[idx] = r
    return ranks


def trec_top_k_indices(scores: np.ndarray, desc_ranks: np.ndarray, k: int = 100) -> list[int]:
    pos = np.flatnonzero(scores > 0.0)
    if len(pos) == 0:
        return []
    if len(pos) > k:
        cand = pos[np.argpartition(-scores[pos], k)[:k]]
    else:
        cand = pos
    return sorted(cand.tolist(), key=lambda i: (-float(scores[i]), int(desc_ranks[i])))


def ndcg10(ranked_doc_ids: list[str], rels: dict[str, int]) -> float:
    gains = np.array([rels.get(did, 0) for did in ranked_doc_ids[:10]], dtype=float)
    ideal = np.sort(np.fromiter(rels.values(), dtype=float))[::-1][:10]
    if ideal.size == 0 or ideal[0] <= 0:
        return 0.0
    dcg = float(np.dot(gains, DISCOUNTS[: gains.size])) if gains.size else 0.0
    idcg = float(np.dot(ideal, DISCOUNTS[: ideal.size]))
    return dcg / idcg if idcg > 0 else 0.0


def verify_dataset_files(name: str) -> Path:
    slug, _, _, expected_hashes, dev_sha, _ = DATA[name]
    root = DATASETS / slug
    for rel, expected in zip(FILES, expected_hashes):
        path = root / rel
        if not path.exists():
            raise FileNotFoundError(f"Missing pinned BEIR file: {path}")
        actual = sha(path)
        if actual != expected:
            raise ValueError(f"Hash mismatch on {path}: expected {expected}, got {actual}")
    if dev_sha is not None:
        dev_path = root / "qrels/dev.tsv"
        if not dev_path.exists():
            raise FileNotFoundError(f"Missing pinned BEIR dev qrels: {dev_path}")
        if sha(dev_path) != dev_sha:
            raise ValueError(f"Hash mismatch on {dev_path}")
    return root


class StaticCorpusIndex:
    def __init__(self, doc_ids: list[str], titles: list[str], bodies: list[str], k1: float = 1.2, b: float = 0.75):
        self.doc_ids = doc_ids
        self.n_docs = len(doc_ids)
        self.id_to_idx = {did: i for i, did in enumerate(doc_ids)}
        self.body_norm = [norm_text(body) for body in bodies]
        self.body_norm_to_idxs: dict[str, list[int]] = defaultdict(list)
        for i, bn in enumerate(self.body_norm):
            if bn:
                self.body_norm_to_idxs[bn].append(i)
        self.desc_ranks = build_desc_rank(doc_ids)

        vocab: dict[str, int] = {}
        rows, cols, tfs = [], [], []
        dl = np.zeros(self.n_docs, dtype=np.float32)
        for i, (ti, bo) in enumerate(zip(titles, bodies)):
            full = f"{ti} {bo}".strip() if ti else bo
            toks = tokenize(full, drop_stopwords=True)
            dl[i] = len(toks)
            counts = Counter(toks)
            for w, c in counts.items():
                vid = vocab.setdefault(w, len(vocab))
                rows.append(i)
                cols.append(vid)
                tfs.append(c)

        self.vocab = vocab
        self.dl = dl
        self.tf_mat = csr_matrix(
            (np.array(tfs, dtype=np.float32), (rows, cols)),
            shape=(self.n_docs, len(vocab)),
        )
        df = np.bincount(self.tf_mat.indices, minlength=len(vocab)).astype(np.float64)
        self.avgdl = float(dl.mean()) if self.n_docs else 1.0
        self.idf = np.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5)).astype(np.float32)

        row_idx = np.repeat(np.arange(self.n_docs), np.diff(self.tf_mat.indptr))
        norm_len = k1 * (1.0 - b + b * dl[row_idx] / self.avgdl)
        bm25_data = self.idf[self.tf_mat.indices] * (self.tf_mat.data * (k1 + 1.0)) / (self.tf_mat.data + norm_len)
        self.bm25_mat = csr_matrix(
            (bm25_data.astype(np.float32), self.tf_mat.indices.copy(), self.tf_mat.indptr.copy()),
            shape=self.tf_mat.shape,
        )

        tfidf_data = (1.0 + np.log(self.tf_mat.data)) * self.idf[self.tf_mat.indices]
        tfidf_raw = csr_matrix(
            (tfidf_data.astype(np.float32), self.tf_mat.indices.copy(), self.tf_mat.indptr.copy()),
            shape=self.tf_mat.shape,
        )
        row_norms = np.sqrt(np.asarray(tfidf_raw.multiply(tfidf_raw).sum(axis=1)).ravel()).astype(np.float32)
        row_norms[row_norms == 0.0] = 1.0
        tfidf_normed_data = tfidf_raw.data / row_norms[row_idx]
        self.tfidf_mat = csr_matrix(
            (tfidf_normed_data.astype(np.float32), tfidf_raw.indices.copy(), tfidf_raw.indptr.copy()),
            shape=tfidf_raw.shape,
        )

    def score_query(
        self,
        qid: str,
        qtext: str,
        rels: dict[str, int],
        fb_docs: int = 10,
        fb_terms: int = 20,
        orig_query_weight: float = 0.5,
    ) -> tuple[dict[str, float], int, int]:
        qnorm = norm_text(qtext)
        mask_idxs: set[int] = set()
        id_self_hit = 0
        clone_hit = 0
        if qid in self.id_to_idx and self.body_norm[self.id_to_idx[qid]] == qnorm:
            mask_idxs.add(self.id_to_idx[qid])
            id_self_hit = 1
        elif qnorm in self.body_norm_to_idxs:
            for idx in self.body_norm_to_idxs[qnorm]:
                if idx not in mask_idxs:
                    mask_idxs.add(idx)
                    clone_hit = 1

        qtoks = tokenize(qtext, drop_stopwords=True)
        qcounts = Counter(w for w in qtoks if w in self.vocab)
        if not qcounts:
            return {"BM25": 0.0, "BM25 + RM3": 0.0, "BM25 + TF-IDF": 0.0}, id_self_hit, clone_hit

        q_cols = np.array([self.vocab[w] for w in qcounts], dtype=np.int32)
        q_vals = np.array(list(qcounts.values()), dtype=np.float32)
        q_vec = csr_matrix((q_vals, (np.zeros_like(q_cols), q_cols)), shape=(1, len(self.vocab)))

        bm25_scores = (self.bm25_mat @ q_vec.T).toarray().ravel()
        for mi in mask_idxs:
            bm25_scores[mi] = -1e9
        bm25_top = trec_top_k_indices(bm25_scores, self.desc_ranks, k=100)
        bm25_ndcg = ndcg10([self.doc_ids[i] for i in bm25_top], rels)
        if not bm25_top:
            return {"BM25": bm25_ndcg, "BM25 + RM3": 0.0, "BM25 + TF-IDF": 0.0}, id_self_hit, clone_hit

        top_fb = bm25_top[:fb_docs]
        fb_sc = np.array([bm25_scores[i] for i in top_fb], dtype=np.float64)
        fb_sc -= fb_sc.max()
        p_d = np.exp(fb_sc)
        p_d /= p_d.sum()
        rm1: dict[int, float] = defaultdict(float)
        for w_d, d_idx in zip(p_d, top_fb):
            dlen = float(self.dl[d_idx])
            if dlen <= 0.0:
                continue
            start, end = self.tf_mat.indptr[d_idx], self.tf_mat.indptr[d_idx + 1]
            inv_len = float(w_d) / dlen
            for c_id, tf_v in zip(self.tf_mat.indices[start:end], self.tf_mat.data[start:end]):
                rm1[int(c_id)] += float(tf_v) * inv_len

        top_exp = sorted(rm1.items(), key=lambda kv: (-kv[1], kv[0]))[:fb_terms]
        exp_sum = sum(v for _, v in top_exp) or 1.0
        rm3_weights: dict[int, float] = defaultdict(float)
        q_tot = float(sum(qcounts.values()))
        for w, c in qcounts.items():
            rm3_weights[self.vocab[w]] += orig_query_weight * (c / q_tot)
        for c_id, v in top_exp:
            rm3_weights[c_id] += (1.0 - orig_query_weight) * (v / exp_sum)

        r_cols = np.array(list(rm3_weights.keys()), dtype=np.int32)
        r_vals = np.array(list(rm3_weights.values()), dtype=np.float32)
        r_vec = csr_matrix((r_vals, (np.zeros_like(r_cols), r_cols)), shape=(1, len(self.vocab)))
        rm3_scores = (self.bm25_mat @ r_vec.T).toarray().ravel()
        for mi in mask_idxs:
            rm3_scores[mi] = -1e9
        rm3_top = trec_top_k_indices(rm3_scores, self.desc_ranks, k=100)
        rm3_ndcg = ndcg10([self.doc_ids[i] for i in rm3_top], rels)

        q_tf_vals = (1.0 + np.log(q_vals)) * self.idf[q_cols]
        q_tf_norm = float(np.linalg.norm(q_tf_vals)) or 1.0
        q_tfidf = csr_matrix(
            ((q_tf_vals / q_tf_norm).astype(np.float32), (np.zeros_like(q_cols), q_cols)),
            shape=(1, len(self.vocab)),
        )
        cand_arr = np.array(bm25_top, dtype=np.int32)
        cand_cos = (self.tfidf_mat[cand_arr] @ q_tfidf.T).toarray().ravel()
        tfidf_order = sorted(
            range(len(bm25_top)),
            key=lambda j: (-float(cand_cos[j]), int(self.desc_ranks[bm25_top[j]])),
        )
        tfidf_ndcg = ndcg10([self.doc_ids[bm25_top[j]] for j in tfidf_order], rels)

        return (
            {"BM25": bm25_ndcg, "BM25 + RM3": rm3_ndcg, "BM25 + TF-IDF": tfidf_ndcg},
            id_self_hit,
            clone_hit,
        )


def compute_dataset(
    name: str,
    query_limit_override: int | None = None,
    include_dev: bool = True,
) -> tuple[dict[str, dict[str, float]], dict, dict[str, dict[str, float]]]:
    root = verify_dataset_files(name)
    slug, corpus_sha, qrels_sha, expected_hashes, dev_sha, default_cap = DATA[name]
    cap = query_limit_override if query_limit_override is not None else default_cap

    corpus_rows = read_table(root / "corpus.parquet").to_pylist()
    doc_ids = [str(r["_id"]) for r in corpus_rows]
    titles = [str(r.get("title") or "") for r in corpus_rows]
    bodies = [str(r.get("text") or "") for r in corpus_rows]
    doc_id_set = set(doc_ids)

    query_rows = read_table(root / "queries.parquet").to_pylist()
    query_text_by_id = {str(r["_id"]): str(r["text"]) for r in query_rows}
    test_qrels = read_qrels(root / "qrels/test.tsv")

    test_qids = sorted(qid for qid in test_qrels if qid in query_text_by_id)
    total_test_available = len(test_qids)
    if cap is not None and len(test_qids) > cap:
        test_qids = test_qids[:cap]

    missing_qrels = sum(1 for qid in test_qids for did in test_qrels[qid] if did not in doc_id_set)
    grades = sorted({g for qid in test_qids for g in test_qrels[qid].values()})

    index = StaticCorpusIndex(doc_ids, titles, bodies, k1=1.2, b=0.75)

    test_scores: dict[str, dict[str, float]] = {}
    self_matches = 0
    exact_clones = 0
    for qid in test_qids:
        sc, sm, cl = index.score_query(qid, query_text_by_id[qid], test_qrels[qid])
        test_scores[qid] = sc
        self_matches += sm
        exact_clones += cl

    dev_scores: dict[str, dict[str, float]] = {}
    dev_qids_count = 0
    if include_dev and dev_sha is not None:
        dev_qrels = read_qrels(root / "qrels/dev.tsv")
        test_qid_set = set(test_qids)
        dev_qids = sorted(qid for qid in dev_qrels if qid in query_text_by_id and qid not in test_qid_set)
        if len(dev_qids) > 500:
            dev_qids = dev_qids[:500]
        dev_qids_count = len(dev_qids)
        for qid in dev_qids:
            sc, _, _ = index.score_query(qid, query_text_by_id[qid], dev_qrels[qid])
            dev_scores[qid] = sc

    bm25_arr = np.array([test_scores[q]["BM25"] for q in test_qids], dtype=float)
    rm3_arr = np.array([test_scores[q]["BM25 + RM3"] for q in test_qids], dtype=float)
    tfidf_arr = np.array([test_scores[q]["BM25 + TF-IDF"] for q in test_qids], dtype=float)
    _, t_p = stats.ttest_rel(rm3_arr, bm25_arr)
    w_p = float(stats.wilcoxon(rm3_arr - bm25_arr).pvalue) if np.any(rm3_arr != bm25_arr) else 1.0

    summary = {
        "dataset": name,
        "slug": slug,
        "hf_corpus_commit": corpus_sha,
        "hf_qrels_commit": qrels_sha,
        "sha256": dict(zip(FILES, expected_hashes)),
        "dev_qrels_sha256": dev_sha,
        "has_real_beir_dev": dev_sha is not None,
        "dev_queries_scored": dev_qids_count,
        "corpus_docs": len(doc_ids),
        "total_test_qrels_queries": total_test_available,
        "test_queries": len(test_qids),
        "qrels": sum(len(test_qrels[q]) for q in test_qids),
        "grades": grades,
        "self_matches": self_matches,
        "exact_text_clones_masked": exact_clones,
        "missing_qrel_docs": missing_qrels,
        "beir_table2_bm25": BEIR_TABLE2_BM25[name],
        "full_test_means": {
            "BM25": round(float(bm25_arr.mean()), 6),
            "BM25 + RM3": round(float(rm3_arr.mean()), 6),
            "BM25 + TF-IDF": round(float(tfidf_arr.mean()), 6),
        },
        "rm3_vs_bm25_diff": round(float(rm3_arr.mean() - bm25_arr.mean()), 6),
        "rm3_vs_bm25_t_p": float(t_p),
        "rm3_vs_bm25_wilcoxon_p": float(w_p),
    }
    return test_scores, summary, dev_scores


def build_all_scores(out_csv: Path, out_dev_csv: Path, out_summary: Path) -> tuple[dict, list[dict]]:
    all_rows = []
    dev_rows = []
    summaries = []
    all_scores: dict[str, dict[str, dict[str, float]]] = {}
    for name in DATA:
        sc, summ, dsc = compute_dataset(name, include_dev=True)
        all_scores[name] = sc
        summaries.append(summ)
        for qid, mdict in sorted(sc.items()):
            all_rows.append({
                "dataset": name,
                "query_id": qid,
                "BM25": f"{mdict['BM25']:.12f}",
                "BM25 + RM3": f"{mdict['BM25 + RM3']:.12f}",
                "BM25 + TF-IDF": f"{mdict['BM25 + TF-IDF']:.12f}",
            })
        for qid, mdict in sorted(dsc.items()):
            dev_rows.append({
                "dataset": name,
                "query_id": qid,
                "BM25": f"{mdict['BM25']:.12f}",
                "BM25 + RM3": f"{mdict['BM25 + RM3']:.12f}",
                "BM25 + TF-IDF": f"{mdict['BM25 + TF-IDF']:.12f}",
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    for path, rows in ((out_csv, all_rows), (out_dev_csv, dev_rows)):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=["dataset", "query_id", *METHODS], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    out_summary.write_text(json.dumps({"provenance": PROVENANCE_V2, "datasets": summaries}, indent=2), encoding="utf-8")
    return all_scores, summaries


if __name__ == "__main__":
    ev = HERE / "evidence"
    _, summaries = build_all_scores(
        ev / "query_scores_v2.csv",
        ev / "dev_scores_v2.csv",
        ev / "ir_summary_v2.json",
    )
    print(json.dumps(summaries, indent=2))
