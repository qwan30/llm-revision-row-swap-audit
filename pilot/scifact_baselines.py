import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from pyarrow.parquet import read_table
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import ndcg_score


def main():
    data = Path(__file__).resolve().parents[1] / "datasets/beir/scifact"
    docs = read_table(data / "corpus.parquet").to_pylist()
    ids = [doc["_id"] for doc in docs]
    texts = [f'{doc["title"]} {doc["text"]}' for doc in docs]
    queries = {row["_id"]: row["text"] for row in read_table(data / "queries.parquet").to_pylist()}
    judgments = defaultdict(dict)
    with (data / "qrels/test.tsv").open(encoding="utf-8", newline="") as qrels:
        for row in csv.DictReader(qrels, delimiter="\t"):
            judgments[row["query-id"]][row["corpus-id"]] = int(row["score"])
    assert len(judgments) == 300 and all(max(labels.values()) > 0 for labels in judgments.values())

    def tokenize(value):
        return re.findall(r"\w+", value.lower())

    bm25 = BM25Okapi([tokenize(text) for text in texts])
    vectorizer = TfidfVectorizer(tokenizer=tokenize, token_pattern=None)
    vectors = vectorizer.fit_transform(texts)
    scores = {"bm25": [], "bm25_tfidf_top100": []}
    assert ndcg_score([[1, 0]], [[1, 0]], k=10) == 1
    for query_id, labels in sorted(judgments.items()):
        query = queries[query_id]
        relevance = np.array([[labels.get(doc_id, 0) for doc_id in ids]])
        ranking = np.argsort(-bm25.get_scores(tokenize(query)), kind="stable")
        top100 = ranking[:100]
        cosine = (vectors[top100] @ vectorizer.transform([query]).T).toarray().ravel()
        reranked = top100[np.argsort(-cosine, kind="stable")]
        for name, order in zip(scores, (ranking, np.concatenate((reranked, ranking[100:])))):
            ranks = np.empty(len(ids))
            ranks[order] = np.arange(len(ids), 0, -1)
            scores[name].append(ndcg_score(relevance, ranks[None, :], k=10))

    output = Path(__file__).with_name("scifact_results.csv")
    with output.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["result_id", "dataset", "split", "method", "metric", "query_count", "score"])
        for number, (method, values) in enumerate(scores.items(), 1):
            assert len(values) == len(judgments) and all(0 <= value <= 1 for value in values)
            writer.writerow([f"SCIFACT-TEST-{number:02}", "SciFact", "test", method, "nDCG@10", len(values), f"{mean(values):.8f}"])
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
