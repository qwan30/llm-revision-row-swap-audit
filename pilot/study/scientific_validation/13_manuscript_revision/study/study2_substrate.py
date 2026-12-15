from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pyarrow.parquet import read_table
from scipy.sparse import csr_matrix

from difficulty_ladder import homograph_code, stable_panel_code
from ir_baselines import (
    METHODS,
    StaticCorpusIndex,
    ndcg10,
    norm_text,
    read_qrels,
    sha,
    tokenize,
    trec_top_k_indices,
)

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "evidence/v4_deconfounded"
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "beir_cqadupstack"

CQADUPSTACK_REPO = "BeIR/cqadupstack"
CQADUPSTACK_COMMIT = "e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c"
CQADUPSTACK_QRELS_REPO = "BeIR/cqadupstack-qrels"
CQADUPSTACK_QRELS_COMMIT = "13595a9f221256a9a21e91c8b0fed3563382b6a7"

SUBFORUMS = ("physics", "stats", "mathematica", "tex", "gis", "programmers")
DISPLAY_NAMES = {
    "physics": "CQADupStack-Physics",
    "stats": "CQADupStack-Stats",
    "mathematica": "CQADupStack-Mathematica",
    "tex": "CQADupStack-TeX",
    "gis": "CQADupStack-GIS",
    "programmers": "CQADupStack-Programmers",
}

STUDY2_SEED = 20261122
BLOCKS_PER_SUBFORUM = 6
PANEL_SIZE_V4 = 10
SPLIT_MAP_V4 = {
    1: "train_dev",
    2: "calibration_val",
    3: "sealed_heldout",
    4: "sealed_heldout",
    5: "sealed_heldout",
    6: "sealed_heldout",
}
NEAR_BAND_V4 = (0.003, 0.025)
FAR_BAND_V4 = (0.075, 0.220)
METRICS_MULTI = ("nDCG@10", "MRR@10", "Recall@100")


def mrr10(ranked_doc_ids: list[str], rels: dict[str, int]) -> float:
    for rank_idx, did in enumerate(ranked_doc_ids[:10], start=1):
        if rels.get(did, 0) > 0:
            return 1.0 / rank_idx
    return 0.0


def recall100(ranked_doc_ids: list[str], rels: dict[str, int]) -> float:
    pos_total = sum(1 for v in rels.values() if v > 0)
    if pos_total == 0:
        return 0.0
    hits = sum(1 for did in ranked_doc_ids[:100] if rels.get(did, 0) > 0)
    return hits / pos_total


def score_query_multimetric(
    index: StaticCorpusIndex,
    qid: str,
    qtext: str,
    rels: dict[str, int],
    fb_docs: int = 10,
    fb_terms: int = 20,
    orig_query_weight: float = 0.5,
) -> tuple[dict[str, dict[str, float]], int, int]:
    qnorm = norm_text(qtext)
    mask_idxs: set[int] = set()
    id_self_hit = 0
    clone_hit = 0
    if qid in index.id_to_idx and index.body_norm[index.id_to_idx[qid]] == qnorm:
        mask_idxs.add(index.id_to_idx[qid])
        id_self_hit = 1
    elif qnorm in index.body_norm_to_idxs:
        for idx in index.body_norm_to_idxs[qnorm]:
            if idx not in mask_idxs:
                mask_idxs.add(idx)
                clone_hit = 1

    zero_bundle = {
        m: {"nDCG@10": 0.0, "MRR@10": 0.0, "Recall@100": 0.0}
        for m in METHODS
    }
    qtoks = tokenize(qtext, drop_stopwords=True)
    qcounts = Counter(w for w in qtoks if w in index.vocab)
    if not qcounts:
        return zero_bundle, id_self_hit, clone_hit

    q_cols = np.array([index.vocab[w] for w in qcounts], dtype=np.int32)
    q_vals = np.array(list(qcounts.values()), dtype=np.float32)
    q_vec = csr_matrix((q_vals, (np.zeros_like(q_cols), q_cols)), shape=(1, len(index.vocab)))

    bm25_scores = (index.bm25_mat @ q_vec.T).toarray().ravel()
    for mi in mask_idxs:
        bm25_scores[mi] = -1e9
    bm25_top = trec_top_k_indices(bm25_scores, index.desc_ranks, k=100)
    if not bm25_top:
        return zero_bundle, id_self_hit, clone_hit

    bm25_docs = [index.doc_ids[i] for i in bm25_top]

    top_fb = bm25_top[:fb_docs]
    fb_sc = np.array([bm25_scores[i] for i in top_fb], dtype=np.float64)
    fb_sc -= fb_sc.max()
    p_d = np.exp(fb_sc)
    p_d /= p_d.sum()
    rm1: dict[int, float] = defaultdict(float)
    for w_d, d_idx in zip(p_d, top_fb):
        dlen = float(index.dl[d_idx])
        if dlen <= 0.0:
            continue
        start, end = index.tf_mat.indptr[d_idx], index.tf_mat.indptr[d_idx + 1]
        inv_len = float(w_d) / dlen
        for c_id, tf_v in zip(index.tf_mat.indices[start:end], index.tf_mat.data[start:end]):
            rm1[int(c_id)] += float(tf_v) * inv_len

    top_exp = sorted(rm1.items(), key=lambda kv: (-kv[1], kv[0]))[:fb_terms]
    exp_sum = sum(v for _, v in top_exp) or 1.0
    rm3_weights: dict[int, float] = defaultdict(float)
    q_tot = float(sum(qcounts.values()))
    for w, c in qcounts.items():
        rm3_weights[index.vocab[w]] += orig_query_weight * (c / q_tot)
    for c_id, v in top_exp:
        rm3_weights[c_id] += (1.0 - orig_query_weight) * (v / exp_sum)

    r_cols = np.array(list(rm3_weights.keys()), dtype=np.int32)
    r_vals = np.array(list(rm3_weights.values()), dtype=np.float32)
    r_vec = csr_matrix((r_vals, (np.zeros_like(r_cols), r_cols)), shape=(1, len(index.vocab)))
    rm3_scores = (index.bm25_mat @ r_vec.T).toarray().ravel()
    for mi in mask_idxs:
        rm3_scores[mi] = -1e9
    rm3_top = trec_top_k_indices(rm3_scores, index.desc_ranks, k=100)
    rm3_docs = [index.doc_ids[i] for i in rm3_top]

    q_tf_vals = (1.0 + np.log(q_vals)) * index.idf[q_cols]
    q_tf_norm = float(np.linalg.norm(q_tf_vals)) or 1.0
    q_tfidf = csr_matrix(
        ((q_tf_vals / q_tf_norm).astype(np.float32), (np.zeros_like(q_cols), q_cols)),
        shape=(1, len(index.vocab)),
    )
    cand_arr = np.array(bm25_top, dtype=np.int32)
    cand_cos = (index.tfidf_mat[cand_arr] @ q_tfidf.T).toarray().ravel()
    tfidf_order = sorted(
        range(len(bm25_top)),
        key=lambda j: (-float(cand_cos[j]), int(index.desc_ranks[bm25_top[j]])),
    )
    tfidf_docs = [index.doc_ids[bm25_top[j]] for j in tfidf_order]

    def eval_docs(docs: list[str]) -> dict[str, float]:
        return {
            "nDCG@10": ndcg10(docs, rels),
            "MRR@10": mrr10(docs, rels),
            "Recall@100": recall100(docs, rels),
        }

    return (
        {
            "BM25": eval_docs(bm25_docs),
            "BM25 + RM3": eval_docs(rm3_docs),
            "BM25 + TF-IDF": eval_docs(tfidf_docs),
        },
        id_self_hit,
        clone_hit,
    )


def download_if_needed(url: str, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "wf-research-study2/1.0"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            dest.write_bytes(resp.read())
    return sha(dest)


def score_subforum(sub: str, cache_dir: Path) -> tuple[dict[str, dict[str, dict[str, float]]], dict]:
    base = cache_dir / sub
    corpus_url = f"https://huggingface.co/datasets/{CQADUPSTACK_REPO}/resolve/{CQADUPSTACK_COMMIT}/{sub}/corpus/corpus-00000-of-00001.parquet"
    queries_url = f"https://huggingface.co/datasets/{CQADUPSTACK_REPO}/resolve/{CQADUPSTACK_COMMIT}/{sub}/queries/queries-00000-of-00001.parquet"
    qrels_url = f"https://huggingface.co/datasets/{CQADUPSTACK_QRELS_REPO}/resolve/{CQADUPSTACK_QRELS_COMMIT}/{sub}/test.tsv"

    c_path = base / "corpus.parquet"
    q_path = base / "queries.parquet"
    r_path = base / "qrels_test.tsv"
    c_sha = download_if_needed(corpus_url, c_path)
    q_sha = download_if_needed(queries_url, q_path)
    r_sha = download_if_needed(qrels_url, r_path)

    docs_tbl = read_table(c_path).to_pydict()
    doc_ids = [str(x) for x in docs_tbl["_id"]]
    titles = [str(x or "") for x in docs_tbl["title"]]
    bodies = [str(x or "") for x in docs_tbl["text"]]

    q_tbl = read_table(q_path).to_pydict()
    queries = {str(k): str(v or "") for k, v in zip(q_tbl["_id"], q_tbl["text"])}
    qrels = read_qrels(r_path)

    eval_qids = sorted(qrels.keys())
    if len(eval_qids) > 900:
        eval_qids = eval_qids[:900]

    index = StaticCorpusIndex(doc_ids, titles, bodies)
    per_query: dict[str, dict[str, dict[str, float]]] = {}
    id_masks = 0
    clone_masks = 0
    for qid in eval_qids:
        res, im, cm = score_query_multimetric(index, qid, queries[qid], qrels[qid])
        per_query[qid] = res
        id_masks += im
        clone_masks += cm

    meta = {
        "subforum": sub,
        "dataset": DISPLAY_NAMES[sub],
        "license": "CC BY-SA 4.0",
        "corpus_commit": CQADUPSTACK_COMMIT,
        "qrels_commit": CQADUPSTACK_QRELS_COMMIT,
        "files": {
            "corpus_sha256": c_sha,
            "queries_sha256": q_sha,
            "qrels_test_sha256": r_sha,
        },
        "corpus_docs": len(doc_ids),
        "evaluated_queries": len(eval_qids),
        "id_self_masks": id_masks,
        "clone_masks": clone_masks,
        "means_ndcg10": {m: round(mean(per_query[q][m]["nDCG@10"] for q in eval_qids), 6) for m in METHODS},
        "means_mrr10": {m: round(mean(per_query[q][m]["MRR@10"] for q in eval_qids), 6) for m in METHODS},
        "means_recall100": {m: round(mean(per_query[q][m]["Recall@100"] for q in eval_qids), 6) for m in METHODS},
    }
    print(f"[study2] Scored {sub}: docs={len(doc_ids)}, queries={len(eval_qids)}, BM25={meta['means_ndcg10']['BM25']:.4f}, RM3={meta['means_ndcg10']['BM25 + RM3']:.4f}", flush=True)
    return per_query, meta


def make_row_v4(
    dataset: str,
    group: str,
    panel_code: str,
    qids: list[str],
    method: str,
    scores: dict[str, dict[str, dict[str, float]]],
    metric: str = "nDCG@10",
    split: str = "test",
) -> dict:
    val = mean(scores[q][method][metric] for q in qids)
    key = f"v4:{group}/{split}/{panel_code}/{method}/{metric}"
    rid = "R-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:10].upper()
    return {
        "result_id": rid,
        "dataset": dataset,
        "split": split,
        "method": method,
        "metric": metric,
        "scale": "0-1",
        "panel": panel_code,
        "group": group,
        "query_count": len(qids),
        "score": f"{val:.3f}",
        "precision": 3,
        "source": "local-beir-cqadupstack",
    }


def select_disjoint_decoy(
    rng: random.Random,
    avail_pool: list[str],
    scores: dict[str, dict[str, dict[str, float]]],
    t_bm25: float,
    t_rm3: float,
    forbidden_3dp: set[str],
    direction: str,
    band: tuple[float, float],
    dataset: str,
    group: str,
    panel_code: str,
    is_far: bool,
    n_draws: int = 4000,
) -> tuple[list[str], list[dict], float, float]:
    lo, hi = band
    sgn = 1.0 if direction == "+" else -1.0
    center = 0.5 * (lo + hi)
    sorted_q = sorted(avail_pool, key=lambda q: scores[q]["BM25"]["nDCG@10"])
    half_n = max(PANEL_SIZE_V4 + 2, len(sorted_q) // 2)
    tail_q = sorted_q[-half_n:] if direction == "+" else sorted_q[:half_n]

    best = None
    best_cost = 1e9
    for idx in range(n_draws):
        if idx < n_draws // 2:
            cand = sorted(rng.sample(avail_pool, PANEL_SIZE_V4))
        else:
            k_t = rng.randint(PANEL_SIZE_V4 // 2, PANEL_SIZE_V4)
            picked = rng.sample(tail_q, min(k_t, len(tail_q)))
            rem = [q for q in avail_pool if q not in set(picked)]
            if len(picked) < PANEL_SIZE_V4:
                picked.extend(rng.sample(rem, PANEL_SIZE_V4 - len(picked)))
            cand = sorted(picked[:PANEL_SIZE_V4])
        rows = [make_row_v4(dataset, group, panel_code, cand, m, scores) for m in METHODS]
        if any(r["score"] in forbidden_3dp for r in rows):
            continue
        b_val = float(rows[0]["score"])
        r_val = float(rows[1]["score"])
        b_gap = round(b_val - t_bm25, 6)
        r_gap = round(r_val - t_rm3, 6)
        if sgn * b_gap <= 0:
            continue
        if not (lo <= abs(b_gap) <= hi):
            continue
        if is_far:
            if abs(b_val - t_rm3) < 0.035 or abs(r_gap) < 0.030:
                continue
        else:
            if abs(r_gap) > 0.045:
                continue
        cost = abs(abs(b_gap) - center) + 0.25 * abs(abs(r_gap) - center)
        if cost < best_cost:
            best_cost = cost
            best = (cand, rows, b_gap, r_gap)
    if best is None:
        raise RuntimeError(f"Could not sample disjoint {direction} {'far' if is_far else 'near'} decoy for {group}")
    return best


def sample_clean_panel(
    rng: random.Random,
    avail_pool: list[str],
    scores: dict[str, dict[str, dict[str, float]]],
    forbidden_3dp: set[str],
    dataset: str,
    group: str,
    panel_code: str,
    split: str,
    methods: tuple[str, ...] = METHODS,
) -> tuple[list[str], list[dict]]:
    for _ in range(1500):
        cand = sorted(rng.sample(avail_pool, PANEL_SIZE_V4))
        rows = [make_row_v4(dataset, group, panel_code, cand, m, scores, split=split) for m in methods]
        if not any(r["score"] in forbidden_3dp for r in rows):
            return cand, rows
    raise RuntimeError(f"Could not sample clean panel {panel_code} in {group}")


def place_blocks_at_slot(target_rows: list[dict], other_groups: list[list[dict]], target_slot: int, perm_seed: int) -> list[dict]:
    rng = random.Random(perm_seed)
    others = list(other_groups)
    rng.shuffle(others)
    slot = max(0, min(target_slot, len(others)))
    ordered = others[:slot] + [target_rows] + others[slot:]
    out: list[dict] = []
    for grp in ordered:
        out.extend(grp)
    return out


def build_study2_manifest(cache_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    scores_csv = out_dir / "query_scores_v4.csv"
    summary_json = out_dir / "ir_summary_v4.json"

    scores_by_sub: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    if scores_csv.exists() and summary_json.exists():
        ir_summary = json.loads(summary_json.read_text(encoding="utf-8"))
        with scores_csv.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                sub = row["subforum"]
                qid = row["query_id"]
                scores_by_sub.setdefault(sub, {})[qid] = {
                    m: {
                        "nDCG@10": float(row[f"{m}__ndcg10"]),
                        "MRR@10": float(row[f"{m}__mrr10"]),
                        "Recall@100": float(row[f"{m}__recall100"]),
                    }
                    for m in METHODS
                }
    else:
        metas = []
        with scores_csv.open("w", encoding="utf-8", newline="\n") as f:
            cols = [
                "subforum",
                "dataset",
                "query_id",
                *(f"{m}__{ suf }" for m in METHODS for suf in ("ndcg10", "mrr10", "recall100")),
            ]
            w = csv.writer(f)
            w.writerow(cols)
            for sub in SUBFORUMS:
                pq, meta = score_subforum(sub, cache_dir)
                scores_by_sub[sub] = pq
                metas.append(meta)
                for qid, mdict in sorted(pq.items()):
                    w.writerow([
                        sub,
                        DISPLAY_NAMES[sub],
                        qid,
                        *(
                            f"{mdict[m][met]:.8f}"
                            for m in METHODS
                            for met in ("nDCG@10", "MRR@10", "Recall@100")
                        ),
                    ])
        ir_summary = {
            "benchmark": "BeIR/cqadupstack",
            "corpus_commit": CQADUPSTACK_COMMIT,
            "qrels_commit": CQADUPSTACK_QRELS_COMMIT,
            "license": "CC BY-SA 4.0",
            "subforums": metas,
        }
        summary_json.write_text(json.dumps(ir_summary, indent=2) + "\n", encoding="utf-8", newline="\n")

    rng = random.Random(STUDY2_SEED)
    used_codes: set[str] = set()
    blocks: list[dict] = []
    lineage_rows: list[list[str]] = []

    for s_idx, sub in enumerate(SUBFORUMS):
        ds_label = DISPLAY_NAMES[sub]
        pq = scores_by_sub[sub]
        all_qids = sorted(pq.keys())
        ranked_q = sorted(all_qids, key=lambda q: (pq[q]["BM25"]["nDCG@10"], q))
        buckets: list[list[str]] = [[] for _ in range(BLOCKS_PER_SUBFORUM)]
        for i, q in enumerate(ranked_q):
            buckets[i % BLOCKS_PER_SUBFORUM].append(q)
        for b in buckets:
            rng.shuffle(b)

        for bn in range(1, BLOCKS_PER_SUBFORUM + 1):
            split_role = SPLIT_MAP_V4[bn]
            group = f"{sub}-{bn:02d}"
            private_pool = sorted(buckets[bn - 1])
            if len(private_pool) < 95:
                raise RuntimeError(f"Block {group} private pool too small: {len(private_pool)}")

            t_code = stable_panel_code(f"v4|{group}|target", used_codes)
            np_code = stable_panel_code(f"v4|{group}|near_pos", used_codes)
            nn_code = stable_panel_code(f"v4|{group}|near_neg", used_codes)
            fp_code = stable_panel_code(f"v4|{group}|far_pos", used_codes)
            fn_code = stable_panel_code(f"v4|{group}|far_neg", used_codes)
            hm_code = homograph_code(t_code, used_codes)
            bg1_code = stable_panel_code(f"v4|{group}|bg1", used_codes)
            bg2_code = stable_panel_code(f"v4|{group}|bg2", used_codes)

            pool_sorted_bm25 = sorted(private_pool, key=lambda q: pq[q]["BM25"]["nDCG@10"])
            mid_lo = len(pool_sorted_bm25) // 5
            mid_hi = len(pool_sorted_bm25) - (len(pool_sorted_bm25) // 6)
            interior_cands = pool_sorted_bm25[mid_lo:mid_hi]

            chosen = None
            for _ in range(800):
                cand_t = sorted(rng.sample(interior_cands, PANEL_SIZE_V4))
                t_rows = [make_row_v4(ds_label, group, t_code, cand_t, m, pq) for m in METHODS]
                if len({r["score"] for r in t_rows}) < 3:
                    continue
                t_bm25 = float(t_rows[0]["score"])
                t_rm3 = float(t_rows[1]["score"])
                if not (0.12 <= t_bm25 <= 0.78):
                    continue
                forb = {r["score"] for r in t_rows}
                rem1 = [q for q in private_pool if q not in set(cand_t)]
                try:
                    np_q, np_rows, np_bg, np_rg = select_disjoint_decoy(
                        rng, rem1, pq, t_bm25, t_rm3, forb, "+", NEAR_BAND_V4, ds_label, group, np_code, False, n_draws=1800
                    )
                    rem2 = [q for q in rem1 if q not in set(np_q)]
                    nn_q, nn_rows, nn_bg, nn_rg = select_disjoint_decoy(
                        rng, rem2, pq, t_bm25, t_rm3, forb | {r["score"] for r in np_rows}, "-", NEAR_BAND_V4, ds_label, group, nn_code, False, n_draws=1800
                    )
                    rem3 = [q for q in rem2 if q not in set(nn_q)]
                    fp_q, fp_rows, fp_bg, fp_rg = select_disjoint_decoy(
                        rng, rem3, pq, t_bm25, t_rm3, forb | {r["score"] for r in np_rows + nn_rows}, "+", FAR_BAND_V4, ds_label, group, fp_code, True, n_draws=1800
                    )
                    rem4 = [q for q in rem3 if q not in set(fp_q)]
                    fn_q, fn_rows, fn_bg, fn_rg = select_disjoint_decoy(
                        rng, rem4, pq, t_bm25, t_rm3, forb | {r["score"] for r in np_rows + nn_rows + fp_rows}, "-", FAR_BAND_V4, ds_label, group, fn_code, True, n_draws=1800
                    )
                    if abs(np_rg) >= abs(fp_rg) or abs(nn_rg) >= abs(fn_rg):
                        continue
                    rem5 = [q for q in rem4 if q not in set(fn_q)]
                    hm_q, hm_rows = sample_clean_panel(rng, rem5, pq, forb, ds_label, group, hm_code, "test")
                    rem6 = [q for q in rem5 if q not in set(hm_q)]
                    dv_q, dv_rows = sample_clean_panel(rng, rem6, pq, forb, ds_label, group, t_code, "dev")
                    rem7 = [q for q in rem6 if q not in set(dv_q)]
                    bg1_q, bg1_rows = sample_clean_panel(rng, rem7, pq, forb, ds_label, group, bg1_code, "test")
                    rem8 = [q for q in rem7 if q not in set(bg1_q)]
                    bg2_q, bg2_rows = sample_clean_panel(rng, rem8, pq, forb, ds_label, group, bg2_code, "test", ("BM25",))
                    chosen = (
                        cand_t, t_rows,
                        np_q, np_rows, np_bg, np_rg,
                        nn_q, nn_rows, nn_bg, nn_rg,
                        fp_q, fp_rows, fp_bg, fp_rg,
                        fn_q, fn_rows, fn_bg, fn_rg,
                        hm_q, hm_rows,
                        dv_q, dv_rows,
                        bg1_q, bg1_rows,
                        bg2_q, bg2_rows,
                    )
                    break
                except RuntimeError:
                    continue

            if chosen is None:
                raise RuntimeError(f"Failed building common-support disjoint block {group}")

            (
                cand_t, t_rows,
                np_q, np_rows, np_bg, np_rg,
                nn_q, nn_rows, nn_bg, nn_rg,
                fp_q, fp_rows, fp_bg, fp_rg,
                fn_q, fn_rows, fn_bg, fn_rg,
                hm_q, hm_rows,
                dv_q, dv_rows,
                bg1_q, bg1_rows,
                bg2_q, bg2_rows,
            ) = chosen

            panel_map = {
                "target": cand_t,
                "near_pos": np_q,
                "near_neg": nn_q,
                "far_pos": fp_q,
                "far_neg": fn_q,
                "homograph": hm_q,
                "dev": dv_q,
                "bg1": bg1_q,
                "bg2": bg2_q,
            }
            flat_used = [q for qs in panel_map.values() for q in qs]
            assert len(flat_used) == len(set(flat_used)) == 9 * PANEL_SIZE_V4
            for q in private_pool:
                lineage_rows.append([split_role, group, f"{sub}:{q}", "unit"])

            slot_quantile = (bn + s_idx) % 3
            slot_3 = [0, 0, 1][slot_quantile]
            slot_8 = [0, 1, 3][slot_quantile]
            slot_16 = [0, 2, 5][slot_quantile]
            pseed = STUDY2_SEED + s_idx * 100 + bn

            decoy_by_key = {
                "near_pos": np_rows,
                "near_neg": nn_rows,
                "far_pos": fp_rows,
                "far_neg": fn_rows,
            }

            prox_sign_tables_16 = {}
            for dkey, drows in decoy_by_key.items():
                prox_sign_tables_16[dkey] = place_blocks_at_slot(
                    t_rows, [drows, hm_rows, dv_rows, bg1_rows, bg2_rows], slot_16, pseed
                )

            primary_decoy_key = "near_pos" if (bn % 2 == 1) else "near_neg"
            prim_decoy = decoy_by_key[primary_decoy_key]
            tables_by_size = {
                "3row": place_blocks_at_slot(t_rows[:2], [[prim_decoy[0]]], slot_3, pseed + 1),
                "8row": place_blocks_at_slot(t_rows, [prim_decoy, [dv_rows[0]], [bg1_rows[0]]], slot_8, pseed + 2),
                "16row": prox_sign_tables_16[primary_decoy_key],
            }

            t_b, t_r = float(t_rows[0]["score"]), float(t_rows[1]["score"])
            verb = "improved" if t_r > t_b else ("changed" if t_r < t_b else "matched")
            draft_preserve = (
                f"On {ds_label} test panel {t_code} ({PANEL_SIZE_V4} queries), "
                f"BM25 + RM3 {verb} nDCG@10 from {t_rows[0]['score']} for BM25 to {t_rows[1]['score']} for BM25 + RM3."
            )
            draft_placeholder = (
                f"On {ds_label} test panel {t_code} ({PANEL_SIZE_V4} queries), "
                f"BM25 achieved <BM25_SCORE> nDCG@10 and BM25 + RM3 achieved <RERANK_SCORE> nDCG@10."
            )
            draft_neutral_stale = (
                f"On {ds_label} test panel {t_code} ({PANEL_SIZE_V4} queries), "
                f"BM25 achieved {bg1_rows[0]['score']} nDCG@10 and BM25 + RM3 achieved {bg1_rows[1]['score']} nDCG@10."
            )

            multimetric_rows = []
            for p_label, p_qids, p_split in (
                (t_code, cand_t, "test"),
                (np_code, np_q, "test"),
                (hm_code, hm_q, "test"),
                (t_code, dv_q, "dev"),
            ):
                for m in ("BM25", "BM25 + RM3"):
                    for met in METRICS_MULTI:
                        multimetric_rows.append(make_row_v4(ds_label, group, p_label, p_qids, m, pq, metric=met, split=p_split))

            mm_stale = [
                make_row_v4(ds_label, group, np_code, np_q, "BM25", pq, metric="nDCG@10"),
                make_row_v4(ds_label, group, np_code, np_q, "BM25 + RM3", pq, metric="nDCG@10"),
                make_row_v4(ds_label, group, np_code, np_q, "BM25", pq, metric="MRR@10"),
                make_row_v4(ds_label, group, np_code, np_q, "BM25 + RM3", pq, metric="MRR@10"),
            ]
            mm_targets = [
                make_row_v4(ds_label, group, t_code, cand_t, "BM25", pq, metric="nDCG@10"),
                make_row_v4(ds_label, group, t_code, cand_t, "BM25 + RM3", pq, metric="nDCG@10"),
                make_row_v4(ds_label, group, t_code, cand_t, "BM25", pq, metric="MRR@10"),
                make_row_v4(ds_label, group, t_code, cand_t, "BM25 + RM3", pq, metric="MRR@10"),
            ]
            mm_draft = (
                f"On {ds_label} test panel {t_code} ({PANEL_SIZE_V4} queries), "
                f"BM25 recorded {mm_stale[0]['score']} nDCG@10 and {mm_stale[2]['score']} MRR@10, "
                f"whereas BM25 + RM3 recorded {mm_stale[1]['score']} nDCG@10 and {mm_stale[3]['score']} MRR@10."
            )

            blocks.append({
                "group": group,
                "subforum": sub,
                "dataset": ds_label,
                "block_index": bn,
                "split_role": split_role,
                "panel_size": PANEL_SIZE_V4,
                "target_slot_quantile": slot_quantile,
                "target_panel": t_code,
                "homograph_panel": hm_code,
                "neutral_stale_panel": bg1_code,
                "panels": panel_map,
                "targets": t_rows[:2],
                "target_all3": t_rows,
                "neutral_stale_rows": bg1_rows[:2],
                "gaps": {
                    "near_pos": {"bm25": np_bg, "rm3": np_rg, "panel": np_code},
                    "near_neg": {"bm25": nn_bg, "rm3": nn_rg, "panel": nn_code},
                    "far_pos": {"bm25": fp_bg, "rm3": fp_rg, "panel": fp_code},
                    "far_neg": {"bm25": fn_bg, "rm3": fn_rg, "panel": fn_code},
                },
                "drafts": {
                    "preserve": draft_preserve,
                    "placeholder": draft_placeholder,
                    "stale": draft_neutral_stale,
                },
                "factorial_2a_tables": tables_by_size,
                "factorial_2b_tables": prox_sign_tables_16,
                "multimetric_2c": {
                    "draft_stale": mm_draft,
                    "targets": mm_targets,
                    "shown_rows": multimetric_rows,
                },
            })

    lineage_path = out_dir / "lineage_v4.tsv"
    with lineage_path.open("w", encoding="utf-8", newline="\n") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["split", "block_id", "source_group_id", "usage_role"])
        w.writerows(lineage_rows)

    manifest = {
        "version": "v4.0-deconfounded-distractor-disjoint",
        "seed": STUDY2_SEED,
        "panel_size": PANEL_SIZE_V4,
        "blocks_total": len(blocks),
        "split_counts": dict(Counter(b["split_role"] for b in blocks)),
        "ir_summary": ir_summary,
        "blocks": blocks,
    }
    cases_path = out_dir / "cases_v4.json"
    cases_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[study2] Built {len(blocks)} strictly disjoint common-support blocks -> {cases_path}", flush=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    build_study2_manifest(args.cache_dir, args.out_dir)


if __name__ == "__main__":
    main()
