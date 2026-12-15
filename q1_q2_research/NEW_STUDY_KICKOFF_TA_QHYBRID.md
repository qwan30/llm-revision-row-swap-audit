# New Study Kickoff Contract (wf-research v3.2)

**Working Title:** *Quantization-Induced Tie Collapse in Hybrid Retrieval: Tie-Equitable Rank Fusion and Calibration-Locked Selective Full-Precision Escalation for Local RAG (`TA-QHybrid / Q-Escalate`)*

## 1. Research Question, Literature Sweep & Generalization Scope
- **Research Question & Plausible Null:**
  - **RQ1:** Does compressing dense document embeddings (`1-bit binary`, `INT8`, and `Matryoshka-128/256/384 + 1-bit`) inside BM25+Dense hybrid retrieval (`RRF`, `Convex/Linear`, `Z-score`) cause statistically significant per-query rank-reversal harm (excess *Quantization-Amplified Fusion Tax*) and non-zero corpus-order permutation variance from Hamming tie-buckets relative to FP32 hybrid retrieval?
  - **RQ2:** Does exact **Tie-Equitable Expected-RRF (`TE-RRF`)** eliminate permutation variance (`0.0`) and improve worst-case/mean nDCG@10 over arbitrary tie-broken RRF?
  - **RQ3:** Does **Calibration-Locked Selective FP32 Escalation (`CS-Escalate`)**—triggered by $O(K)$ runtime boundary tie-density and sparse–dense rank disagreement—strictly Pareto-dominate random escalation, dense-only score-margin escalation, and 0%/100% static rescoring on held-out BEIR queries (within-corpus and leave-one-corpus-out)?
  - **RQ4:** Do quantized hybrid ranking flips measurably degrade downstream local-RAG evidence recall and factual faithfulness on 3.8B–8B Q4 readers, and does `CS-Escalate` ($b \le 25\%$ disk FP32 I/O) recover FP32-hybrid RAG faithfulness?
  - **Plausible Null:** (a) If top-10 Hamming tie-buckets are rare at $d \ge 768$, permutation spread may stay $< 0.002$ nDCG@10 outside compact Matryoshka prefixes ($d \le 384$); (b) if dense-only score-margin escalation matches cross-leg disagreement escalation under LOCO transfer, we report that equivalence honestly rather than claiming superiority.
- **Primary Proceedings & Journal Sweep (verified 2026-12-02):**
  - OpenAlex (292 Q1–Q2 journal papers across 18 journals), Semantic Scholar + Crossref (`search_papers.py`, 66 deduplicated hits), ACL Anthology (`aclanthology.org`), arXiv full-text HTML (`crawl4ai`), and Exa semantic search (`agent-reach web`).
  - Closest prior works verified at full-text level: *The Fusion Tax* (Chauhan & Agarwal, IEEE Access, Oct 2026, `arXiv:2610.30612`), *scrydb* (Breuer, Aug 2026, `arXiv:2608.24060`), *MRVQ* (Culatana et al., NeurIPS 2026 MLForSys, `arXiv:2610.03651`), *Quanta* (Livieris, Sep 2026, `arXiv:2609.18248`), *Matryoshka Hash Representations* (Hua & Xiao, Oct 2026, `arXiv:2609.07276`), *Balancing Hierarchical Representation and Quantization* (*Information Sciences*, 2026).
- **Strongest Non-ML & Task-Specific Baselines:**
  - Deterministic retrieval/fusion baselines: `BM25` (Anserini/rank-bm25), `Dense-FP32`, `Dense-INT8`, `Dense-1bit` (symmetric & asymmetric dot-product), `Plain RRF (k=60)` across 20 random corpus-ID permutations, `Convex Interpolation (alpha)` tuned on `calibration_val`, `Z-score Fusion`, `0% Rescore` vs `100% Rescore`.
  - Escalation baselines: `Random Escalation` at matched budget $b$, `Dense-Only Margin Escalation` (top-$k$ Hamming/INT8 gap without BM25), `BM25-Only QPP (NQC/WIG)` escalation, `Oracle Escalation` upper bound.
- **Pre-Declared Generalization Scope:**
  - **Retrieval corpora (all 7 already downloaded in `datasets/beir/`):** `SciFact`, `NFCorpus`, `FiQA`, `ArguAna`, `SciDocs`, `TREC-COVID`, `Quora`.
  - **Open embedding families (4 families, Matryoshka-capable + standard, pinned by HF commit SHA):** `nomic-ai/nomic-embed-text-v1.5` (768d, MRL 128/256/512/768), `BAAI/bge-small-en-v1.5` (384d), `mixedbread-ai/mxbai-embed-large-v1` (1024d, binary-aware), `Snowflake/snowflake-arctic-embed-m-v1.5` (768d, MRL 256/768).
  - **Downstream local RAG readers (already in `local_llm/models/`):** `Meta-Llama-3.1-8B-Instruct-Q4_K_M`, `Qwen2.5-7B-Instruct-Q4_K_M`, `Mistral-7B-Instruct-v0.3-Q4_K_M`, `microsoft_Phi-4-mini-instruct-Q4_K_M` + `Bespoke-MiniCheck-7B-Q4_K_M` verifier (plus deterministic gold-evidence attribution checks).

## 2. Target Track, Page Budget & Blind Identity Policy
- **Target Track:** `double-blind` (for *Information Processing & Management* / *ACM TOIS* / *TMLR*) or `single-blind` (*Knowledge-Based Systems* / *IEEE Access* — confirm journal policy before submission).
- **Target Venue Ladder:**
  1. **Primary Q1:** *Information Processing & Management* (Elsevier, Q1, 2yr citedness 11.05, H-index 204) or *ACM Transactions on Information Systems (TOIS)* (Q1, 17.08).
  2. **Zero-APC Q1/Q2:** *Transactions on Machine Learning Research (TMLR)* (2yr citedness 17.18, open review, no APC; original research + negative results explicitly welcomed).
  3. **Fast-Track Q1-Scopus / Q2-JCR:** *Data & Knowledge Engineering* (Elsevier Q2, 6.58) or *IEEE Access* (Scopus Q1 / JCR Q2, 8.50).
- **Page & Typography Limits:** Follow target journal LaTeX template (`elsarticle` / `acmart` / `tmlr`); `min_font_pt >= 7.0`; split wide multi-corpus tables cleanly rather than `\resizebox`.
- **Hashed Blind Identity Config:** Store author/host blocklist hashes outside workspace via `--identity-file` before generating double-blind submission ZIP.

## 3. Data Lineage & Probability Sampling Frame (`verify_freeze.py` + `verify_analysis.py`)
- **Primary Inference Unit (`usage_role = unit`):** `query_id` (stratified by corpus).
- **Auxiliary / Shared Context (`usage_role = shared_context`):** Corpus document collections (fixed per BEIR dataset; corpus revision SHA pinned in `freeze.json`).
- **Splits (`lineage.tsv`):**
  - Corpora with official `dev.tsv` (`FiQA`, `NFCorpus`, `Quora`): `calibration_val = dev`, `sealed_heldout = test`.
  - Corpora with `test.tsv` only (`SciFact`, `ArguAna`, `SciDocs`, `TREC-COVID`): deterministic stratified 30% `calibration_val` / 70% `sealed_heldout` split (hashed seed frozen prior to threshold tuning) PLUS **Leave-One-Corpus-Out (LOCO)** cross-corpus validation where entire held-out corpora are untouched during calibration.
- **Transitive Code & Model Pinning:** Freeze AST transitive `.py` closure, `llama.cpp` binary SHA-256, GGUF SHA-256 (`models_manifest.json`), and exact HF `revision=<commit_sha>` for all 4 embedding encoders.

## 4. Scorer Factor-Invariance, Pilot Controls & Manipulation Checks
- **Pilot Controls (`require_pilot_controls = true`):**
  - `positive_control`: Synthetic 8-bit/16-bit severe tie-collapse injection on `SciFact` dev verifying `TE-RRF` variance drops to `0.0` and `CS-Escalate` detects tie congestion.
  - `negative_control`: Unquantized FP32-identical tie-free scores verifying `TE-RRF == RRF` to $10^{-12}$ and `CS-Escalate` triggers `0` tie alerts.
- **Scorer Factor-Invariance Check:** Verify BEIR `trec_eval` / `ndcg_cut_10` matches official reference to $10^{-8}$ (already validated on `SciFact` in `pilot/scifact_baselines.py`) and ensure RAG faithfulness scoring uses deterministic evidence-ID recall + factor-invariant `any_error` alongside `Bespoke-MiniCheck-7B`.
- **Realized Manipulation Check:** Verify actual Hamming tie-bucket sizes, unique score cardinalities, and corpus-order permutation spreads on every `(dataset, encoder, bit-width, MRL-dim)` cell before running escalation experiments.

## 5. Operating-Point Lock, Hypothesis Test Type & Gold Audit Ledger
- **Operating-Point Calibration Lock:** Lock fusion weights ($\alpha$), tie-density weights, and escalation budget thresholds $\tau(b)$ ($b \in \{0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.50\}$) strictly as serialized floats on `calibration_val` / LOCO training corpora. Zero tuning on `sealed_heldout`.
- **Primary Hypothesis Test Type:** Paired per-query bootstrap CIs (10,000 resamples) + Wilcoxon signed-rank with Holm–Bonferroni correction across the 7 corpora ($m=7$) for superiority over matched-budget baselines; one-sided non-inferiority test ($\Delta = -0.005$ nDCG@10) against 100%-rescore FP32 hybrid retrieval.
- **Gold Label Provenance:** Official human-annotated BEIR qrels (`independent_human`) for all retrieval/escalation endpoints; downstream RAG faithfulness uses deterministic gold-evidence attribution + `Bespoke-MiniCheck-7B` (`author_supervised_ai_assisted`, explicitly labeled as such, with a 100-item manual audit sheet).

## 6. Licensing & Release Gate (`verify_analysis.py` -> `verify_release.py`)
- **Code License & Third-Party Notices:** MIT code license + `THIRD_PARTY_NOTICES.md` citing all 7 BEIR dataset licenses and 4 embedding model licenses.
- **Mandatory Gate Sequence:** Exit `0` on `verify_freeze.py` -> `verify_analysis.py --require-sections all` -> clean-room cross-vendor blind audit -> `verify_release.py --strict-blind-manifest`.
