# Pilot step 1

## Five source-verified comparisons

| ID | Dataset | Comparison as reported | Source |
| --- | --- | --- | --- |
| P01 | SciFact | BM25 0.665 versus BM25 + cross-encoder 0.688 | [BEIR Table 2](https://arxiv.org/html/2104.08663#S5.T2) |
| P02 | NFCorpus | BM25 0.325 versus BM25 + cross-encoder 0.350 | [BEIR Table 2](https://arxiv.org/html/2104.08663#S5.T2) |
| P03 | SciFact | Contriever 67.7 versus Contriever + FIRST 74.6 | [FIRST Table 1](https://aclanthology.org/2024.emnlp-main.491.pdf) |
| P04 | NFCorpus | Contriever 32.8 versus Contriever + FIRST 37.4 | [FIRST Table 1](https://aclanthology.org/2024.emnlp-main.491.pdf) |
| P05 | SciFact | BM25 0.691 versus BM25 + NAIL 0.710 | [NAIL Table 2](https://aclanthology.org/2023.emnlp-main.156.pdf) |

All scores are nDCG@10. FIRST uses a 0–100 scale and reranks the top 100 Contriever results. BEIR uses a 0–1 scale and its cross-encoder reranks the top 100 BM25 results. NAIL uses BM25 candidates and a 0–1 scale. Compare scores within each reported setting.

For a calibration check, moving 0.688 from BEIR SciFact to NFCorpus should count as a wrong dataset. Moving 74.6 from FIRST's Contriever candidates to BM25 candidates should count as a wrong retrieval configuration. Using 0.746 in place of 74.6 is valid when the scale is stated correctly.

## Local experiment log

From the workspace root, run `./.venv/Scripts/python.exe pilot/scifact_baselines.py`. The script evaluates every query with a positive test judgment, uses no test labels for retrieval or reranking, and writes `pilot/scifact_results.csv`. The TF-IDF vocabulary and IDF come from the corpus. These local results have their own implementation and provenance.
