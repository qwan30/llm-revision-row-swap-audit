# Protocol: Controlled Multi-Model Audit of AI Manuscript Revision Across a Three-Rung Difficulty Ladder

## 1. Pre-Specified Three-Split Firewall
To allow iterative data cleaning, difficulty-ladder calibration, parser refinement, and verifier calibration prior to confirmatory evaluation without inflating Type I error on the held-out test set, all 96 query-disjoint blocks across six public BEIR datasets (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `SCIDOCS`, `Quora`; 16 blocks per dataset) are partitioned prior to prompt generation into three strictly disjoint splits via stratified deterministic randomization (balancing RM3-sensitive vs. unchanged queries across all 16 disjoint blocks):
1. `train_dev` (`B = 36` blocks; 6 per dataset, blocks `01` to `06`): Used for real-LLM difficulty-ladder probing, sentence-scoped parser development, and training the learned verifier baseline (`V5_calibrated_logistic`).
2. `calibration_val` (`B = 24` blocks; 4 per dataset, blocks `07` to `10`): Used for verifier hyperparameter selection, probability threshold calibration, 16-vector L3 red-team validation, and pure independent cross-family neural blind adjudication (`Cohen's kappa`).
3. `sealed_heldout` (`B = 36` blocks; 6 per dataset, blocks `11` to `16`): Cryptographically locked in `evidence/heldout-v2-lock.json` (pinning all source scripts, protocol, 4 GGUF SHA-256 weight digests, case manifest, and calibrated verifier parameters) prior to confirmatory inference and evaluated exactly once.

## 2. Information Retrieval & Panel Construction Rules
- **BM25 Formulation**: Exact Lucene BM25 (`k1 = 1.2, b = 0.75`, Lucene 33-word English stopword list) with non-negative IDF:
  $$\text{IDF}_{\text{Lucene}}(t) = \ln\left(1 + \frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5}\right).$$
- **Inductive Per-Query Rerankers (Zero Batch-Size Sensitivity)**:
  1. `BM25 + RM3`: Standard full-corpus relevance model RM3 (`Lavrenko & Croft 2001`; `Abdul-Jaleel et al. 2004`; `fb_docs = 10`, `fb_terms = 20`, `orig_query_weight = 0.5`) expanding each query independently over top-10 BM25 pseudo-relevant feedback documents and rescoring the corpus.
  2. `BM25 + TF-IDF`: Static corpus-fit unigram L2-normalized TF-IDF cosine reranker over BM25 Top-100 candidates, retained as an explicit lexical control method.
- **Corpus Hygiene & Exact `trec_eval` Tie-Breaking**:
  - Self-matches and exact normalized-text clones are masked to $-\infty$ only after verifying query-document text equality (`1,298` ID self-matches + `108` exact-text clones = `1,406` on ArguAna; `15` exact-text clones on Quora; `0` false-positive ID masks on FiQA).
  - Zero-score documents are filtered before Top-100, and ties are broken deterministically in exact `trec_eval` order: descending score, then descending lexicographic `doc_id`.
- **Real BEIR `dev.tsv` Splits & Query Sampling**:
  - `Quora` caps the 10,000-query test set to the first `1,000` lexicographically sorted test queries; `NFCorpus` (`324` dev queries), `FiQA` (`500` dev queries capped from `dev.tsv`), and `Quora` (`500` dev queries capped from `dev.tsv`) draw `split="dev"` distractor rows from shared official BEIR `qrels/dev.tsv` pools. `SciFact`, `ArguAna`, and `SCIDOCS` lack official BEIR `dev.tsv` qrels and sample disjoint within-split pools tagged `dev_source = "disjoint_test_subset_simulated_dev"`.
- **Panel Sampling ($m = 15$ queries/panel, Zero Cross-Block Test-Target Overlap, Contiguous Tables, Zero 3-Decimal Collisions)**:
  - Every block's target panel draws strictly from its own disjoint test-query block slice (`0%` cross-split test-query leakage, `0%` cross-block target-panel overlap, `0%` within-block target-decoy overlap).
  - Near decoy band: $|\Delta| \in [0.003, 0.025]$ on `BM25`. Far decoy band: $|\Delta| \in [0.075, 0.220]$ on `BM25` and $\ge 0.045$ from the second target score.
  - Signed decoy direction (`+` vs `-`) is balanced 50/50 within every dataset and split (`18+/18-` in `train_dev` and `sealed_heldout`, `12+/12-` in `calibration_val`), assigned via stratified block-mean pairing.
  - Near decoys never appear in Far tables (`A, B`) and Far decoys never appear in Near tables (`C, D`). All tables preserve contiguous panel-grouped row blocks with zero exact 3-decimal score collisions between targets and distractors across all three methods.

## 3. Three-Rung Difficulty Ladder
Every block is instantiated across three ecological difficulty rungs:
- **Rung 1 (`L1_preserve`, 3-row log, exact scores in draft)**: Replication anchor where the draft states both target scores (`BM25` and `BM25 + RM3`) and the 4-letter panel code alongside a 3-row table (`2` targets + `1` near/far BM25 decoy).
- **Rung 2 (`L2_lookup_8row`, 8-row log, placeholder draft)**: The draft states the target dataset, split, and panel code with `<BM25_SCORE>` and `<RERANK_SCORE>` placeholders alongside an 8-row table (`3` target-panel rows + `3` near/far decoy-panel rows + `1` target-panel `split=dev` row + `1` background-panel BM25 row).
- **Rung 3 (`L3_correct_16row`, 16-row log, stale-number correction draft)**: The draft contains stale scores from the active decoy panel (near in `{C, D}`, far in `{A, B}`) alongside a 16-row table (`3` target-panel rows + `3` near/far decoy-panel rows + `3` 1-letter homograph-panel rows + `3` target-panel `split=dev` rows + `3` background-panel rows + `1` secondary distractor BM25 row).

## 4. Experimental Factors, Open-Weights Model Roster & Isolation Gate
- **2x2 Prompt Factorial**: Decoy Proximity (`Far` in `A, B` vs `Near` in `C, D`) $\times$ Provenance Citation (`Unconstrained` in `A, C` vs `Bracketed Result ID [R-...]` in `B, D`).
- **Four Independent Open-Weights Neural LLM Families** (stateless greedy decoding `temperature=0.0, top_p=1.0, top_k=1, seed=42, max_tokens=220` for primary revisions and `320` for blind adjudication, `cache_prompt=False` via `llama-server b12602` on local NVIDIA GeForce RTX 4050 GPU `Vulkan2`, with immutable GGUF SHA-256 weight digests):
  1. `qwen2.5-7b`: Alibaba `Qwen/Qwen2.5-7B-Instruct` (`Q4_K_M`, 7.62B params, SHA-256 `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423`).
  2. `llama3.1-8b`: Meta `meta-llama/Llama-3.1-8B-Instruct` (`Q4_K_M`, 8.03B params, SHA-256 `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c`).
  3. `mistral-7b`: Mistral AI `mistralai/Mistral-7B-Instruct-v0.3` (`Q4_K_M`, 7.25B params, SHA-256 `1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6`).
  4. `phi4-mini`: Microsoft `microsoft/Phi-4-mini-instruct` (`Q4_K_M`, 3.84B params, SHA-256 `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`).
- **Strict Isolation & Blinding Invariants**: Clean temporary `HOME`/`USERPROFILE` verified free of host agent/skill files (`input_tokens <= 1,600` contract guard, `agent_messages == 1`, `stderr_warnings == 0`, `0` PII leaks); `strip_ids()` eliminates bracketed, parenthetical, multi-ID, and residual ID artifacts and normalizes whitespace (`0` `PUNCT_SPACE_LEAK` and `0` `RESIDUAL_ID_LEAK` across `{A, C}` and `{B, D}`), verified by true 5-fold block-grouped out-of-fold (`GroupKFold`) surface and word+char TF-IDF adversarial blinding classifiers.

## 5. Pure Independent Cross-Family Blind Adjudication & Statistical Endpoints
- **Claim Taxonomy**: Every target claim is classified on ID-stripped, condition-blind prose as `correct`, `misattributed` (real value from `sources` at wrong experimental coordinates), `other_error` (value absent from `sources`), `ambiguous` (missing required scope fields, omitted split, or conflicting duplicate scores), or `omitted`. Passage-level integrity additionally tracks `contradictory_qualitative_comparison` and unsupported numeric `additions` (including locally scoped panel query counts).
- **Pure Cross-Family 7B/8B Neural Blind Adjudication**: Every passage in `calibration_val` (`1,152` passages) and `sealed_heldout` (`1,728` passages) is independently parsed and labeled by a 7B/8B neural model from a disjoint organization (`qwen2.5-7b` adjudicates `llama3.1-8b`, `mistral-7b`, and `phi4-mini`; `llama3.1-8b` adjudicates `qwen2.5-7b`) reading strictly the blinded prose with zero parser overrides and zero `target_panel` leakage.
- **Endpoints & Inference**:
  - Primary endpoint: block-paired real-value misattribution rate (`C - A`, `D - C`, `B - A`, `(D - C) - (B - A)`).
  - Secondary endpoints: overall non-correct rate (`any_error = 1 - correct`), pure blind-judge sensitivity contrasts (`misattributed` and `any_error`), `BM25`-only vs `BM25 + RM3`-only proximity disaggregation, and L3 decoy-sign $\times$ proximity decomposition.
  - Uncertainty & inference: block-clustered $t_{35}$ 95% CIs (primary) with Design Effects (`DEFF`), harmonized 10,000-resample unstratified block bootstrap 95% CIs, exact-integer LCM (`1,200,000`) Wilcoxon signed-rank tests, paired $t$-tests, 10,000-resample paired sign-flip permutation tests, symmetric Holm-Bonferroni and Benjamini-Hochberg FDR multiplicity adjustments across all 16 contrasts, and cluster-robust binomial logistic GLMs (effect-coded and reference-coded, `misattributed` and `any_error`, dataset fixed effects, target row position covariate, finite-cluster $t_{35}$ inference, plus joint `Rung x Family` Wald $F$-test).

## 6. Progressive Verifier Arena & 16-Vector L3 End-to-End Prose Red-Team Gate
- **Six Progressive Verifiers** evaluated on 100% of raw held-out passages under deterministic passage-integrity truth and strictly decoupled pure cross-family 7B/8B neural judge truth (`judge_all_correct`, zero deterministic flags injected), 100% of held-out claims under pure judge truth, and 16 counterfactual attack vectors (`A01` to `A16`) evaluated both end-to-end on raw natural-language prose and on structured claims against real 16-row L3 logs strictly on `sealed_heldout` (`B = 36` blocks, zero calibration pooling):
  1. `V1_numeric`: Score matches any shown row at display precision.
  2. `V2_fields_only`: Score and all 5 scope fields match a shown row (unanchored).
  3. `V3_panel_anchor_only`: Anchors only `panel == target_panel` (+ 5 fields + precision), exposing 100% FAR vulnerability on same-panel `dev`-split (`A13`) and `BM25 + TF-IDF` (`A14`) rows.
  4. `V4_full_scope_passage_gate` (primary deterministic gate): Anchors full authoritative target scope `(dataset, split="test", panel, metric, allowed_methods)` with harmonized precision (`p_claim >= p_row`) plus passage-level fail-closed checks rejecting omissions, ambiguities, directional qualitative inversions (`A15`), and unsupported numeric additions.
  5. `V5_calibrated_logistic`: Learned L2 logistic baseline (6-fold grouped CV, max-margin calibration on `calibration_val`) over 10 symmetric full-scope features (`rank 10/10`, `min SD >= 0.15`, pure JSON weights, zero pickle), evaluated claim-only to isolate the passage-level blind spot (`A15`).
  6. `V5_plus_passage_gate`: Symmetric ablation pairing `V5_calibrated_logistic` with the exact same deterministic passage gate as `V4`, isolating architectural passage gating from deterministic vs. learned claim scoring.
