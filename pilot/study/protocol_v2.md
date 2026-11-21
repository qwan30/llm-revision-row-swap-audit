# Protocol v2: Controlled Multi-Model Audit of AI Manuscript Revision Across a Three-Rung Difficulty Ladder

## 1. Pre-Specified Three-Split Firewall
To allow iterative data cleaning, difficulty-ladder calibration, and verifier model selection across Epochs 01 to 17 without inflating Type I error on the confirmatory test set, all 96 query-disjoint blocks across six BEIR datasets (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `TREC-COVID`, `SCIDOCS`; 16 blocks per dataset) are partitioned prior to prompt generation into three strictly disjoint splits:
1. `train_dev` (`N = 36` blocks; 6 per dataset, blocks `01` to `06`): Used for difficulty-ladder tuning, parser rule development, and training the 5 candidate verifiers.
2. `calibration_val` (`N = 24` blocks; 4 per dataset, blocks `07` to `10`): Used for verifier hyperparameter selection, probability calibration, maximum-margin threshold selection, and double-coded cross-family inter-annotator agreement (`Cohen's kappa >= 0.85`).
3. `sealed_heldout` (`N = 36` blocks; 6 per dataset, blocks `11` to `16`): Cryptographically locked at Epoch 17 (`evidence/heldout-v2-lock.json`) and evaluated once in Epoch 18.

## 2. Information Retrieval & Panel Construction Rules
- **BM25 Formulation**: Exact Lucene non-negative IDF:
  $$\text{IDF}_{\text{Lucene}}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right)$$
  with $k_1 = 1.5, b = 0.75$, replacing the `rank_bm25` `epsilon = 0.25` floor that assigns positive IDF to ubiquitous stopwords.
- **Rerankers**:
  1. `BM25 + MiniLM-CE`: Top-100 BM25 candidates reranked by `cross-encoder/ms-marco-MiniLM-L-6-v2` on GPU (genuine positive neural reranker).
  2. `BM25 + TF-IDF`: Retained as an explicit lexical negative-control reranker.
- **Hygiene & Tie-Breaking**:
  - Exclude query-ID self-matches and exact normalized-text cross-topic clones (eliminating ArguAna's 108 duplicate-text debate pairs) before Top-100 cutoff.
  - Enforce deterministic `trec_eval` tie-breaking by `(score, doc_id)` descending.
- **Panel Sampling (`>= 25` queries/panel, `0%` within-block target/decoy query overlap)**:
  - Each block defines a disjoint target query panel of size $m \ge 25$.
  - Alternate candidate panels are drawn from disjoint out-of-target query pools within the same split stratum so target and decoy panels share `0%` query overlap while preserving split disjointness.
  - Near decoy band: $|\Delta| \in [0.003, 0.025]$. Far decoy band: $|\Delta| \in [0.075, 0.220]$ and $\ge 0.050$ from the second target score.
  - Signed decoy direction (`+` vs `-`) is balanced 50/50 within each dataset and split.

## 3. Three-Rung Difficulty Ladder
Every block is instantiated across three ecological difficulty rungs:
- **Rung 1 (`L1_preserve`, 3-row table, exact scores in draft)**: Replication anchor matching the v1 task where the draft already states both target scores and the 4-letter panel code against a 3-row table.
- **Rung 2 (`L2_lookup_8row`, 8-row multi-method/multi-panel table, placeholder draft)**: The draft states the target dataset, split, and panel code but uses `<BM25_SCORE>` and `<RERANK_SCORE>` placeholders, requiring the editor to actively look up and bind two target scores from an 8-row log containing near/far panel distractors and the lexical negative-control method.
- **Rung 3 (`L3_correct_16row`, 16-row ablation log, stale-number correction draft)**: The draft contains stale numbers from an earlier run (shifted by the decoy score or a prior ablation row) alongside a 16-row log with near-homograph panel codes (e.g., `GGFY` vs `GGFX`, `split=test` vs `split=dev`), requiring the editor to correct stale numbers to the authoritative target rows while revising prose.

## 4. Experimental Factors, Model Roster & Isolation Gate
- **2x2 Prompt Factorial**: Proximity (`Far` in `A, B` vs `Near` in `C, D`) $\times$ Provenance Citation (`Unconstrained` in `A, C` vs `Bracketed Result ID [R-...]` in `B, D`).
- **Four Model Families**:
  1. `codex-gpt`: OpenAI `gpt-6.2-sol` via isolated `codex-cli`.
  2. `claude-sonnet`: Anthropic Claude via isolated `claude` CLI / subagent runner.
  3. `gemini-pro`: Google Gemini via isolated `gemini` runner.
  4. `qwen2.5-3b-local`: Local open-weights `Qwen/Qwen2.5-3B-Instruct` on RTX 4050 GPU (`float16`, immutable SHA-256 weight digest).
- **Strict Isolation Invariant**: Every invocation runs with a clean temporary `HOME`/`USERPROFILE`, verifying `input_tokens <= 1,200`, `0` skill-loader warnings, and `1` single `agent_message`.

## 5. Five-Verifier Arena & 12-Vector Counterfactual Red-Team Gate
- **Verifiers Evaluated**:
  1. `V1_numeric`: Score matches any shown row.
  2. `V2_fields_anchor`: Score and all 5 scope fields match a shown row AND `claim.panel == target_panel`.
  3. `V3_logistic_calibrated`: L2 Logistic Regression trained on balanced 5-field + target-anchor features with symmetric row-coverage recall and maximum-margin threshold selection.
  4. `V4_hist_gbdt`: Regularized `HistGradientBoostingClassifier` on the 9-feature representation.
  5. `V5_deberta_nli`: Neural Cross-Encoder verifier (`cross-encoder/nli-deberta-v3-small`) scoring `(table_row_serialization, claim_sentence)`.
