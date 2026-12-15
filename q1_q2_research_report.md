# Q1-Q2 Research Data Collection, Acceptance Patterns & Recommended Study Proposal

> [!NOTE]
> **Evidence & Honesty Boundary:** All journal metrics, corpus statistics, editorial policies, and prior-art overlaps below are **measured** from live data collected on `2026-12-02` via `crawl4ai` (`crwl`), `agent-reach` (`web` Exa/Jina, `youtube` yt-dlp), OpenAlex API, and `search_papers.py` (OpenAlex, Semantic Scholar, Crossref). The proposed study is a **research proposal**, not an experimentally validated result; falsification conditions and plausible nulls are explicitly specified.

---

## 1. Collected Dataset & Provenance

All raw and structured artifacts are saved under `d:/projects/research-paper/q1_q2_research/`:

| Deliverable | Contents | File |
| :--- | :--- | :--- |
| **Q1-Q2 Papers Corpus (CSV / JSON)** | **292 unique 2024-2026 articles** across **18 verified Q1-Q2 journals** (title, DOI, OA URL, abstract, citations, archetype, compute class) | [q1_q2_papers_corpus.csv](file:///d:/projects/research-paper/q1_q2_research/q1_q2_papers_corpus.csv) · [q1_q2_papers_corpus.json](file:///d:/projects/research-paper/q1_q2_research/q1_q2_papers_corpus.json) |
| **Journal Metadata (18 Venues)** | Verified OpenAlex `source_id`, `2yr_mean_citedness`, `h_index`, `works_count`, OA status, and Q1/Q2 tier | [journals_metadata.json](file:///d:/projects/research-paper/q1_q2_research/journals_metadata.json) |
| **Crawled Editorial Policies (`crawl4ai`)** | Live Markdown crawls of TMLR Editorial Policies & Acceptance Criteria, TACL About & Anthology, Springer EMSE / LRE / Applied Intelligence scopes | [tmlr_criteria.md](file:///d:/projects/research-paper/q1_q2_research/raw/tmlr_criteria.md) · [tacl_about.md](file:///d:/projects/research-paper/q1_q2_research/raw/tacl_about.md) · [emse_scope.md](file:///d:/projects/research-paper/q1_q2_research/raw/emse_scope.md) |
| **Agent-Reach Signals & Prior-Art Probes** | 12 Exa semantic web searches + YouTube search + full-text HTML crawls of 4 closest 2026 papers (`arXiv:2610.30612`, `2608.24060`, `2610.03651`, `2609.18248`) | [reach_signals_parsed.txt](file:///d:/projects/research-paper/q1_q2_research/reach_signals_parsed.txt) · [probes_parsed.txt](file:///d:/projects/research-paper/q1_q2_research/probes_parsed.txt) · [six_source_search.txt](file:///d:/projects/research-paper/q1_q2_research/scoop_check/six_source_search.txt) |
| **Ready-to-Run Study Kickoff Contract** | `wf-research` v3.2 kickoff template pre-filled for the recommended proposal | [NEW_STUDY_KICKOFF_TA_QHYBRID.md](file:///d:/projects/research-paper/q1_q2_research/NEW_STUDY_KICKOFF_TA_QHYBRID.md) |

**Tooling & Source Boundaries Logged Honestly:**
- `scimagojr.com` returned an anti-bot block to `crwl` (`SCIMAGO_LEN=2`); per policy, no bypass was attempted and journal metrics were verified via OpenAlex `sources` API and official publisher pages.
- `agent-reach github` hit unauthenticated GitHub API rate limiting (`RATE_LIMITED`, wait ~3420s); per `agent-reach` rules, retries were halted immediately and collection proceeded via `agent-reach web` (Exa/Jina), `agent-reach youtube` (yt-dlp), `crawl4ai`, and academic APIs.
- During the 6-source `search_papers.py` scoop check, OpenAlex (`30`), Crossref (`30`), and Semantic Scholar (`10`, partial HTTP 429) returned **66 unique papers** (`4` duplicates merged), while `arxiv` returned HTTP 403 and `dblp` returned an empty parse; arXiv coverage was backfilled directly via `agent-reach web` and `crwl` HTML crawls.

---

## 2. Empirical Anatomy of 292 Published Q1-Q2 Papers (2024-2026)

### 2.1 Venue Coverage & Citation Benchmarks (Measured from OpenAlex)

| Journal | Tier | 2-Yr Mean Citedness | H-Index | OA | Papers in Corpus |
| :--- | :--- | :---: | :---: | :---: | :---: |
| *Transactions of the Association for Computational Linguistics (TACL)* | Q1 | 41.87 | 163 | Yes | 15 |
| *Information Fusion* | Q1 | 24.74 | 239 | Hybrid | 13 |
| *Transactions on Machine Learning Research (TMLR)* | Q1/Q2 (TMLR) | 17.18 | 147 | Yes (0 APC) | 41 |
| *ACM Transactions on Information Systems (TOIS)* | Q1 | 17.08 | 171 | Hybrid | 13 |
| *Expert Systems with Applications (ESWA)* | Q1 | 13.28 | 392 | Hybrid | 19 |
| *Engineering Applications of Artificial Intelligence (EAAI)* | Q1 | 12.08 | 204 | Hybrid | 12 |
| *Information Processing & Management (IP&M)* | Q1 | 11.05 | 204 | Hybrid | 15 |
| *Knowledge-Based Systems (KBS)* | Q1 | 10.53 | 240 | Hybrid | 13 |
| *Neurocomputing* | Q1/Q2 | 9.99 | 278 | Hybrid | 13 |
| *Information and Software Technology (IST)* | Q1 | 9.58 | 189 | Hybrid | 12 |
| *IEEE Access* | Q1-Scopus / Q2-JCR | 8.50 | 436 | Yes | 29 |
| *Journal of Systems and Software (JSS)* | Q1 | 7.92 | 194 | Hybrid | 16 |
| *Empirical Software Engineering (EMSE)* | Q1 | 7.58 | 147 | Hybrid | 19 |
| *Data & Knowledge Engineering (DKE)* | Q2 | 6.58 | 119 | Hybrid | 13 |
| *Computer Speech & Language (CSL)* | Q1/Q2 | 5.93 | 127 | Hybrid | 12 |
| *Natural Language Processing / Engineering* | Q2 | 5.38 | 96 | Hybrid | 11 |
| *Language Resources and Evaluation (LRE)* | Q2 | 5.26 | 91 | Hybrid | 13 |
| *Applied Intelligence* | Q2 | 4.80 | 142 | Hybrid | 13 |

### 2.2 What Paper Archetypes & Compute Regimes Win Q1-Q2? (Measured, `N = 292`)

| Tier Group | Total Papers | Non-Survey | Low-to-Modest Compute (Consumer GPU / CPU) | Median Citations |
| :--- | :---: | :---: | :---: | :---: |
| **Q1** (`IP&M`, `KBS`, `ESWA`, `EAAI`, `IST`, `JSS`, `TOIS`, `TACL`, `InfoFusion`, `EMSE`) | 147 | 109 | **86 (58.5%)** | 112.0 |
| **Q1/Q2 (TMLR)** | 41 | 32 | **33 (80.5%)** | 539.0 |
| **Q1-Scopus / Q2-JCR** (`IEEE Access`) | 29 | 20 | **21 (72.4%)** | 54.0 |
| **Q1/Q2** (`Neurocomputing`, `CSL`) | 25 | 19 | **17 (68.0%)** | 79.0 |
| **Q2** (`Applied Intelligence`, `DKE`, `LRE`, `NLP`) | 50 | 45 | **25 (50.0%)** | 41.0 |
| **All Corpus (`2024: 159`, `2025: 87`, `2026: 46`)** | **292** | **225 (77.1%)** | **182 (62.3%)** | **-** |

**Key Empirical Finding on Compute:** Among the **225 non-survey papers**, **123 (54.7%)** require only low/inference-only/consumer-GPU compute, **85 (37.8%)** require moderate single-GPU tuning, and only **17 (7.6%)** require multi-GPU pretraining. **92.4% (208/225)** of non-survey Q1-Q2 papers do not depend on pretraining clusters.

**Dominant Winning Archetypes (Across 292 Papers):**
1. **Benchmark / Evaluation Framework / Diagnostic Audit (`109 / 292 = 37.3%`)**: Controlled multi-model / multi-dataset discovery of a real failure mechanism (e.g., *Lost in the Middle*, TACL Q1; *State of What Art?*, TACL Q1; *Judging the Judges*, TMLR 2026; *Reliability Scaling Laws for Quantized LLMs*, TMLR 2026; *The Fusion Tax*, IEEE Access Oct 2026).
2. **Lightweight / Post-Hoc Method + Rigorous Ablation (`116 / 292 = 39.7%`)**: A clean algorithmic or mathematical fix paired with strong non-LLM/deterministic baselines, statistical intervals, and efficiency trade-offs (e.g., *FrugalGPT*, TMLR; *SmoothLLM*, TMLR; *LANCET*, IP&M Q1 Jul 2026; *TeaRAG*, ACM TOIS Q1 Jul 2026; *Fair-GPTQ*, TACL Q1 Oct 2026).
3. **Survey / Taxonomy (`67 / 292 = 22.9%`)**: High citation counts, but intensely crowded in 2025-2026 and lower novelty differentiation for a single researcher.

### 2.3 Editorial Acceptance vs. Desk-Reject Signals (Crawled Primary Policies)

- **TMLR (`tmlr_criteria.md`)**: Explicitly rejects hype-chasing. Acceptance hinges on two rules: *(1) Are claims supported by accurate, convincing evidence?* (narrowing claims is explicitly valid) and *(2) Would some researchers learn actionable insights?* Zero APC, open review, and honors rigorous negative results.
- **Elsevier Q1 (`ESWA` / `KBS` / `IP&M`) & Springer `Applied Intelligence`**: *ESWA* reports ~11% overall acceptance. *Applied Intelligence* explicitly rejects *"reports on the application of existing technologies to different sets of data"*. Thin domain framing, missing deterministic baselines, and no ablation/statistical significance trigger fast desk rejection.
- **Empirical Software Engineering (`emse_scope.md`) & TACL (`tacl_about.md`)**: Prioritize replicable controlled studies, explicit generalization bounds, and strong artifact packages.

---

## 3. Crowded / Already-Scooped 2026 Directions We Filtered Out

Live 2026 probing via `agent-reach web` and `crawl4ai` caught **six tempting ideas that were already published in mid-to-late 2026**, saving months of wasted effort:

| Candidate Direction Screened | Verdict | Blocking 2026 Prior Art Found |
| :--- | :---: | :--- |
| Weight/KV-cache quantization impact on RAG faithfulness | **Scooped (Avoid)** | *Does Quantization Erode Grounding?* (ACL GroundLM Oct 2026); *Faithfulness Is Not Free: Offline KV-Cache Quantization* (ACL GroundLM Oct 2026) |
| Hallucination detector ranking on quantized 3B-8B local LLMs | **Scooped (Avoid)** | *Does the Ranking Hold? Hallucination Detectors on Small, Quantized, On-Device LLMs* (`arXiv:2611.17339`, Nov 2026); *Measurement Artifacts in Quantized SLMs* (`arXiv:2611.32848`, Nov 2026) |
| Grammar-constrained JSON decoding causing hallucination / uncertainty inversion | **Scooped (Avoid)** | *PhantomFill* (`arXiv:2607.20492`, Jul 2026); *Constrained Decoding Can Reverse Which Inputs Look Uncertain* (UncertainNLP Oct 2026); *The Constraint Tax* (`arXiv:2605.26128`, May 2026) |
| PDF-to-Markdown parser table/layout corruption in RAG | **Scooped (Avoid)** | *Silent Structured-Content Corruption in Document Parsing* (ACL DocInsights Oct 2026); *D-RAC* (`arXiv:2609.24220`, Sep 2026) |
| Code-RAG API deprecation & stale repo context | **Crowded (Avoid)** | *LibEvoBench* (`arXiv:2606.25402`); *When Retrieval Hurts Code Completion* (`arXiv:2605.14478`); *VersionRAG* (`arXiv:2510.08109`); *CIPBench* (`arXiv:2610.25108`) |
| Iterative RAG query-rewriting error propagation & stopping | **Crowded (Avoid)** | *FAIR-RAG* (`arXiv:2510.22344`); *Self-Correcting Agentic RAG* (EMNLP Oct 2026); *BeliefRAG* (`arXiv:2609.39139`) |

---

## 4. Recommended Q1-Q2 Research Proposal (1 Idea)

### Title
**`TA-QHybrid / Q-Escalate`: Quantization-Induced Tie Collapse in Hybrid Retrieval, Tie-Equitable Rank Fusion, and Calibration-Locked Selective Full-Precision Escalation for Local RAG**

### Why This Exact Idea Hits the Q1-Q2 Sweet Spot
1. **Verified Low-Overlap White Space (Level 4 Scoop Check):** Combines formal mathematics, controlled multi-corpus IR diagnostics, a zero-training $O(K)$ systems algorithm, and downstream local-RAG faithfulness validation.
2. **Zero-Friction Local Hardware & Data Readiness:** All **7 BEIR benchmarks** (`SciFact`, `NFCorpus`, `FiQA`, `ArguAna`, `SciDocs`, `TREC-COVID`, `Quora`) and **5 local GGUF models** (`Llama-3.1-8B-Q4`, `Qwen2.5-7B-Q4`, `Mistral-7B-Q4`, `Phi-4-mini-Q4`, `Bespoke-MiniCheck-7B-Q4`) are **already on your machine**. Runs 100% locally on your **RTX 4050 (6 GB) + CPU** with **\$0 API cost**.
3. **Proven Venue Precedent:** *The Fusion Tax* (Chauhan & Agarwal, IEEE Access, Oct 2026) was published by two independent researchers with zero funding on the **exact same 7 BEIR corpora** studying full-precision hybrid fusion alone. Extending from full-precision diagnostics to **quantized hybrid tie-collapse + closed-form variance-free fusion + selective FP32 escalation + downstream RAG faithfulness** directly elevates this into Q1 territory (*IP&M* / *ACM TOIS* / *KBS* / *TMLR*).

---

### 4.1 Core Problem & Technical Mechanism

Production search and RAG stacks (Qdrant, Elasticsearch BBQ, Vespa, Milvus, pgvector, SQLite `scrydb`) combine **BM25** with **1-bit binary / INT8 / Matryoshka-compressed dense embeddings**. Two structural failures occur that no prior work has formalized or fixed:

1. **Failure 1 - Quantization Tie Collapse & Permutation Variance in Hybrid Fusion:**
   Under 1-bit binary quantization at practical dimensions ($d \in \{128, 256, 384, 768\}$), Hamming distances $d_H \in \{0, \dots, d\}$ collapse multiple distinct top-$K$ candidates into **identical integer tie-buckets**. Standard Reciprocal Rank Fusion assigns distinct integer ranks $r, r+1, \dots, r+m-1$ to tied documents based on arbitrary corpus-ID or index traversal order, injecting hidden **order-dependent rank variance** and amplifying per-query fusion losses. In convex score fusion, coarse quantization steps distort min-max and z-score normalization tails.
2. **Failure 2 - The All-or-Nothing Disk Rescoring Dilemma:**
   Dense-only quantization has no cheap independent anchor to detect when quantization corrupted a query (as shown by MRVQ's failed dense-only predictor in Oct 2026), so vector databases force **100%-of-queries disk-backed FP32 rescoring**, incurring severe I/O latency penalties. In **quantized hybrid retrieval**, however, two **zero-cost $O(K)$ runtime signals** are already available:
   - **Boundary Tie-Density / Margin Collapse** around rank $k$ in the quantized dense list.
   - **Cross-Leg Sparse-Dense Rank Disagreement** (BM25 surfacing strong exact-match candidates that fall inside congested quantized dense buckets).

```mermaid
flowchart LR
    Q["Query q"] --> S["Sparse Leg (BM25 Top-K)"]
    Q --> D["Quantized Dense Leg (1-bit / INT8 / Matryoshka Top-K)"]
    D --> TE["1. Tie-Equitable Expected-RRF (TE-RRF): Exact midrank over Hamming tie-buckets"]
    S --> TE
    D --> SIG["2. O(K) Structural Signals: Boundary Tie-Density + BM25-Dense Disagreement"]
    S --> SIG
    SIG --> GATE{"u(q) > tau(b)? (Locked on calibration_val)"}
    GATE -->|"No (75-85% queries)"| FAST["Serve RAM-Only TE-RRF List (0 Disk FP32 I/O)"]
    GATE -->|"Yes (15-25% queries)"| ESC["3. Selective FP32 Escalation: Disk FP32 Rescore Top-M Union + Re-Fuse"]
    FAST --> RAG["Downstream Local 4B-8B Q4 RAG Reader + Attribution/Faithfulness Audit"]
    ESC --> RAG
```

#### Concrete Mathematical Components
1. **Tie-Equitable Expected-RRF (`TE-RRF`):** For any tie-bucket $B$ of documents with identical quantized distance spanning ranks $[r_{\text{start}}, r_{\text{end}}]$, assign every $d \in B$ its exact expectation over uniform tie-breaking permutations:
   $$\text{ERR}(B; k) = \frac{1}{|B|} \sum_{r = r_{\text{start}}}^{r_{\text{end}}} \frac{1}{k + r}$$
   *Theoretical property to prove (Theorem 1):* Zero permutation variance across arbitrary index orderings, exact unbiasedness under random tie-breaking, and strict domination of worst-case deterministic ID tie-breaking.
2. **Calibration-Locked Selective FP32 Escalation (`CS-Escalate`):** Define a zero-training uncertainty score $u(q) = w_1 \cdot \text{TieDensity}_k(q) + w_2 \cdot \text{MarginCollapse}_k(q) + w_3 \cdot \text{Disagreement}_{S,D}(q)$, with weights and budget threshold $\tau(b)$ ($b \in \{5\%, 10\%, 15\%, 20\%, 25\%, 30\%, 50\%\}$) locked strictly on disjoint `calibration_val` (and tested under **Leave-One-Corpus-Out** transfer). Only queries with $u(q) > \tau(b)$ trigger disk-backed FP32 rescoring over the top-$M$ union candidates.
3. **Downstream Local-RAG Faithfulness Validation:** Feed top-5 retrieved passages into 4 local quantized readers (`Llama-3.1-8B-Q4`, `Qwen2.5-7B-Q4`, `Mistral-7B-Q4`, `Phi-4-mini-Q4`) on `SciFact`, `NFCorpus`, and `FiQA`, evaluating gold-evidence recall and claim faithfulness (deterministic citation check + `Bespoke-MiniCheck-7B` + 100-item manual audit).

---

### 4.2 Full-Text Verified Scoop Check

**Overall Verdict:** **Level 4 - Low Overlap**

**One-Sentence Delta Statement:**
> Unlike *The Fusion Tax* (Chauhan & Agarwal, IEEE Access Oct 2026), which diagnoses per-query fusion losses only on full-precision FP32 dense vectors without RAG evaluation, and *scrydb* / *MRVQ* / *Quanta* (2026), which either compress dense vectors in isolation or apply arbitrary tie-broken plain RRF with all-or-nothing (0% or 100%) FP32 rescoring, `TA-QHybrid / Q-Escalate` mathematically characterizes and empirically quantifies how 1-bit/INT8/Matryoshka tie-collapse destabilizes hybrid fusion and local-RAG faithfulness, and introduces `TE-RRF` plus calibration-locked, tie-and-disagreement-triggered selective FP32 escalation to recover near-FP32 effectiveness while avoiding disk FP32 rescoring on 75-85% of queries.

| Prior Work (Full-Text / Abstract Verified) | Venue & Date | Axes Matched | Overlap Level | Why It Does Not Scoop This Proposal |
| :--- | :--- | :---: | :---: | :--- |
| **The Fusion Tax** (`arXiv:2610.30612`) | IEEE Access (Q1/Q2), Oct 2026 | 1/4 (Domain) | Level 4 | Full-precision FP32 only; no quantization, no Hamming tie-collapse, no selective rescoring, explicitly excludes RAG generation. |
| **scrydb: SQLite is Enough** (`arXiv:2608.24060`) | arXiv, Aug 2026 | 1/4 (Domain) | Level 4 | Single 4096d encoder (`Qwen3-8B`), plain unweighted RRF, all-or-nothing (0% vs 100%) rescoring, no tie-variance or adaptive escalation. |
| **MRVQ** (`arXiv:2610.03651`) | NeurIPS 2026 MLForSys Workshop | 1/4 (Domain) | Level 4 | Dense-only residual quantization; no BM25/hybrid fusion, no selective FP32 rescoring; dense-only ranking predictor failed its bar. |
| **Quanta** (`arXiv:2609.18248`) | arXiv, Sep 2026 | 1/4 (Domain) | Level 4 | Library architecture on 100 synthetic Greek clinical records; explicitly conducts zero relevance-labeled retrieval evaluation. |
| **Matryoshka Hash Representations** (`arXiv:2609.07276`) & **Balancing MRL & Quantization** (`10.1016/j.ins.2026.124271`) | arXiv Oct 2026 / *Information Sciences* (Q1) 2026 | 0-1/4 | Level 4-5 | Dense-only hashing/quantization benchmarks; no sparse-dense hybrid fusion, no tie-aware RRF, no selective FP32 escalation. |
| **Qdrant / Elasticsearch BBQ / Vespa / MongoDB Docs** | Industry 2025-2026 | 1/4 (Domain) | Level 4 | All use unconditional 100%-query FP32 rescoring (Qdrant explicitly flags disk rescoring latency penalty); none use query-adaptive tie/disagreement gating. |

---

### 4.3 Target Q1-Q2 Journal Submission Ladder

| Priority | Target Journal | Ranking | APC | Why It Fits |
| :---: | :--- | :--- | :---: | :--- |
| **1 (Primary Q1)** | *Information Processing & Management* (Elsevier) | **Q1** (2yr cit: 11.05, H: 204) | \$0 (Subscription) | Core IR + RAG journal; strongly values formal fusion analysis, multi-corpus BEIR rigor, and practical retrieval-to-RAG impact. |
| **2 (Zero-APC ML/IR)** | *Transactions on Machine Learning Research (TMLR)* | **Q1/Q2** (2yr cit: 17.18, H: 147) | **\$0 (Diamond OA)** | Explicitly rewards sound empirical + algorithmic work and honest negative/boundary findings without hype. |
| **3 (Primary Q1 Alt)** | *ACM Transactions on Information Systems (TOIS)* or *Knowledge-Based Systems* | **Q1** (17.08 / 10.53) | \$0 (Subscription) | Ideal if Theorem 1 + Pareto curves + downstream RAG gains hold cleanly across all 7 BEIR corpora. |
| **4 (Fast Q1/Q2 Fallback)** | *Data & Knowledge Engineering* (Elsevier) or *IEEE Access* | **Q2** (6.58) / **Q1-Scopus, Q2-JCR** (8.50) | \$0 (DKE sub) / APC (Access) | Proven exact venue precedent (*The Fusion Tax* accepted at IEEE Access in Oct 2026). |

---

### 4.4 Falsification Plan & 4-Week Local Execution Roadmap

**Pre-Declared Plausible Nulls (Honest Guardrails):**
- If top-10 Hamming ties prove rare at full width ($d \ge 768$) and only degrade RRF at compact Matryoshka prefixes ($d \in \{128, 256, 384\}$), report the exact dimensional phase boundary rather than overclaiming universal tie collapse.
- If cross-leg disagreement does not outperform dense-only score-margin escalation under Leave-One-Corpus-Out transfer, publish the exact negative transfer comparison (matching TMLR / IP&M evidence standards).

**Execution Plan on Your Local Machine (`d:/projects/research-paper`):**
1. **Week 1 (Pilot & Manipulation Check):** Encode `SciFact` and `NFCorpus` (already in `datasets/beir/`) with 4 pinned open encoders (`nomic-embed-text-v1.5`, `bge-small-en-v1.5`, `mxbai-embed-large-v1`, `snowflake-arctic-embed-m-v1.5`). Verify actual Hamming tie-bucket sizes and 20-permutation RRF variance vs. `TE-RRF`. *(Go/No-Go gate before scaling to all 7 corpora!)*
2. **Week 2 (Full 7-Corpus Retrieval Matrix & `verify_freeze.py`):** Run full `(7 BEIR corpora x 4 encoders x 4 quantization levels x 3 fusion rules)` matrix on CPU/RTX 4050; lock `CS-Escalate` thresholds $\tau(b)$ strictly on disjoint `calibration_val` and LOCO folds; evaluate Pareto curves on `sealed_heldout` with 10,000 paired bootstrap resamples and Holm-Bonferroni correction.
3. **Week 3 (Downstream Local-RAG Faithfulness Validation):** Run `SciFact`, `NFCorpus`, and `FiQA` top-5 retrieved contexts through your 4 local GGUF readers (`Llama-3.1-8B-Q4`, `Qwen2.5-7B-Q4`, `Mistral-7B-Q4`, `Phi-4-mini-Q4`) + `Bespoke-MiniCheck-7B` + 100-item manual audit sheet to quantify end-to-end RAG faithfulness recovery.
4. **Week 4 (Audit & Manuscript Assembly):** Run `wf-research` Gate 4 (`verify_analysis.py --require-sections all`, cross-vendor blind audit, `verify_release.py`) and draft the manuscript in the target journal LaTeX template (`elsarticle` / `tmlr`) strictly from the frozen `analysis_receipt.json`.
