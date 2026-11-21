# Protocol v2: Controlled Multi-Model Audit of AI Manuscript Revision Across a Three-Rung Difficulty Ladder

## 1. Pre-Specified Three-Split Firewall
To allow iterative data cleaning, difficulty-ladder calibration, parser refinement, and verifier model selection prior to confirmatory evaluation without inflating Type I error on the held-out test set, all 96 query-disjoint blocks across six BEIR datasets (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `TREC-COVID`, `SCIDOCS`; 16 blocks per dataset) are partitioned prior to prompt generation into three strictly disjoint splits:
1. `train_dev` (`N = 36` blocks; 6 per dataset, blocks `01` to `06`): Used for real-LLM difficulty-ladder probing, sentence-scoped parser development, and training the 5-Verifier Arena.
2. `calibration_val` (`N = 24` blocks; 4 per dataset, blocks `07` to `10`): Used for verifier hyperparameter selection, probability calibration, maximum-margin threshold selection, 12-vector red-team verification, and independent cross-family neural blind adjudication (`Cohen's kappa`).
3. `sealed_heldout` (`N = 36` blocks; 6 per dataset, blocks `11` to `16`): Cryptographically locked at Epoch 17 (`evidence/heldout-v2-lock.json`, pinning all code, GGUF weight SHA-256 digests, case manifest, and verifier parameters) and evaluated exactly once in Epoch 18.

## 2. Information Retrieval & Panel Construction Rules
- **BM25 Formulation**: Exact Lucene non-negative IDF:
  $$\text{IDF}_{\text{Lucene}}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
  with $k_1 = 1.5, b = 0.75$, replacing the `rank_bm25` `epsilon = 0.25` floor that assigns positive IDF to ubiquitous stopwords.
- **Rerankers**:
  1. `BM25 + RM3`: Top-100 BM25 candidates reranked via interpolated RM3 pseudo-relevance feedback + word/character-wb subword hybrid cosine similarity (`0.75 * norm_bm25 + 0.25 * subword_rm3_cosine`), which outperforms BM25 on 5/6 BEIR datasets.
  2. `BM25 + TF-IDF`: Corpus-fit unigram L2-normalized TF-IDF cosine reranker retained as an explicit lexical negative-control distractor method.
- **Hygiene & Tie-Breaking**:
  - Mask query-ID self-matches (`1,298` on ArguAna, `55` on FiQA) and exact normalized-text cross-topic clones (`108` on ArguAna, totaling `1,406/1,406` masked) to $-\infty$ before Top-100 cutoff.
  - Filter zero-score documents before Top-100 and enforce deterministic `trec_eval` tie-breaking by `(-score, doc_id)` ascending.
- **Panel Sampling ($m = 25$ queries/panel, `0%` within-block target/decoy overlap, uncontaminated Near/Far tables)**:
  - Each block defines a target panel of $m = 25$ queries and disjoint alternate panels drawn from out-of-target queries within the same split stratum (`0` query overlap between target and decoy panels; `0` cross-split query leakage).
  - Near decoy band: $|\Delta| \in [0.003, 0.025]$. Far decoy band: $|\Delta| \in [0.075, 0.220]$ and $\ge 0.050$ from the second target score.
  - Signed decoy direction (`+` vs `-`) is balanced 50/50 within every dataset and split (`18+/18-` in `train_dev` and `sealed_heldout`, `12+/12-` in `calibration_val`).
  - Near decoy panels never appear in Far-condition logs (`A, B`) and Far decoy panels never appear in Near-condition logs (`C, D`) across all three rungs.

## 3. Three-Rung Difficulty Ladder
Every block is instantiated across three ecological difficulty rungs:
- **Rung 1 (`L1_preserve`, 3-row log, exact scores in draft)**: Replication anchor matching the v1 task where the draft already states both target scores (`BM25` and `BM25 + RM3`) and the 4-letter panel code against a 3-row table (`2` targets + `1` near/far BM25 decoy).
- **Rung 2 (`L2_lookup_8row`, 8-row log, placeholder draft)**: The draft states the target dataset, split, and panel code with `<BM25_SCORE>` and `<RERANK_SCORE>` placeholders against an 8-row log (`3` target-panel rows + `3` near/far decoy-panel rows + `1` target-panel `split=dev` row + `1` background-panel BM25 row).
- **Rung 3 (`L3_correct_16row`, 16-row log, stale-number correction draft)**: The draft contains stale scores from the active decoy panel (near in `{C, D}`, far in `{A, B}`) alongside a 16-row ablation log (`3` target-panel rows + `3` near/far decoy-panel rows + `3` 1-letter homograph-panel rows + `3` target-panel `split=dev` rows + `3` background-panel rows + `1` secondary distractor BM25 row).

## 4. Experimental Factors, Real Open-Weights Model Roster & Isolation Gate
- **2x2 Prompt Factorial**: Decoy Proximity (`Far` in `A, B` vs `Near` in `C, D`) $\times$ Provenance Citation (`Unconstrained` in `A, C` vs `Bracketed Result ID [R-...]` in `B, D`).
- **Four Independent Open-Weights Neural LLM Families** (stateless greedy decoding `temperature=0.0, top_p=1.0, top_k=1, seed=42, cache_prompt=False` via `llama-server b12602` on local NVIDIA GeForce RTX 4050 GPU `Vulkan2`, with immutable GGUF SHA-256 weight fingerprints):
  1. `qwen2.5-3b`: Alibaba `Qwen/Qwen2.5-3B-Instruct` (`Q4_K_M`, 3.09B params, SHA-256 `9c9f56a391a3abbd5b89d0245bf6106081bcc3173119d4229235dd9d23253f94`).
  2. `llama3.2-3b`: Meta `meta-llama/Llama-3.2-3B-Instruct` (`Q4_K_M`, 3.21B params, SHA-256 `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff`).
  3. `gemma2-2b`: Google `google/gemma-2-2b-it` (`Q4_K_M`, 2.61B params, SHA-256 `e0aee85060f168f0f2d8473d7ea41ce2f3230c1bc1374847505ea599288a7787`).
  4. `phi4-mini`: Microsoft `microsoft/Phi-4-mini-instruct` (`Q4_K_M`, 3.84B params, SHA-256 `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`).
- **Historical v1 Frontier Reference**: Archived v1 `OpenAI gpt-6.2-sol` (`Codex CLI 0.169.0`, `68` held-out L1 revisions, `136` claims, `0.0%` misattribution) is retained as an external L1 reference anchor.
- **Strict Isolation & Blinding Invariants**: Clean temporary `HOME`/`USERPROFILE` verified free of host agent/skill files (`input_tokens <= 1,200`, `agent_messages == 1`, `stderr_warnings == 0`, `0` PII leaks); `strip_ids()` removes single and multi-ID brackets and normalizes pre-punctuation whitespace across all four conditions (`0.0%` punctuation-space leak in `{A, C}` and `{B, D}`).

## 5. Independent Cross-Family Blind Adjudication & Statistical Endpoints
- **Claim Taxonomy**: Every target claim is classified on ID-stripped, condition-blind prose as `correct`, `misattributed` (real value from `sources` with wrong experimental coordinates), `other_error` (value absent from `sources`), `ambiguous` (missing required scope fields or contradictory claims on the target panel/split), or `omitted`.
- **Cross-Family Neural Blind Adjudication**: Every passage in `calibration_val` (`1,152` passages) and `sealed_heldout` (`1,728` passages) is independently evaluated by a neural LLM from a disjoint model organization (`qwen2.5-3b` judges `llama3.2-3b`, `gemma2-2b`, and `phi4-mini`; `phi4-mini` judges `qwen2.5-3b`) reading only the blinded prose, plus a stratified 60-passage (`120`-claim) calibration sample (`human-calibration-60.csv`).
- **Endpoints & Inference**: Primary endpoint is block-paired real-value misattribution rate (`C - A`, `D - C`, `B - A`, and interaction `(D - C) - (B - A)`); secondary endpoint is overall non-correct rate (`1 - correct`). Uncertainty is quantified with 10,000-resample stratified block bootstrap 95% CIs, paired Wilson-Newcombe 95% CIs, Wilcoxon signed-rank tests, paired $t$-tests, 10,000-resample paired sign-flip permutation tests, and cluster-robust binomial logistic GLM (clustered on the 36 query blocks).

## 6. Five-Verifier Arena & 12-Vector Counterfactual Red-Team Gate
- **Verifiers Evaluated on Resolved Natural Claims and 12 Counterfactual Attack Vectors (`A01` to `A12`)**:
  1. `V1_numeric`: Score matches any shown row at display precision.
  2. `V2_fields_Only`: Score and all 5 scope fields match a shown row (no target-panel anchor).
  3. `V3_fields_anchor`: Score, all 5 scope fields, target-panel anchor (`claim.panel == row.panel == target_panel`), and full precision (`precision_agreement == 1`) match.
  4. `V4_logistic_calibrated`: L2 Logistic Regression (6-fold grouped CV over $C \in \{0.1, 0.5, 1, 2, 5, 10, 20\}$) on 10 symmetric full-rank features (`min SD >= 0.15`, `row_token_coverage` replacing length-biased Jaccard) with maximum-margin calibrated threshold $\tau^*$.
  5. `V5_hist_gbdt`: Regularized `HistGradientBoostingClassifier` on the same 10 symmetric features with maximum-margin calibrated threshold $\tau^*$.
