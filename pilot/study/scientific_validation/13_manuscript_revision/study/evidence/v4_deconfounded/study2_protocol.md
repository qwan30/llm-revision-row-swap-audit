# Study 2 Pre-Registered Kickoff Contract (`v4_deconfounded`)

## 1. Research Question, Falsifiable Null, and Strongest Baseline
- **Research Question:** When draft state, table row count, decoy proximity, decoy sign, and vertical row order are varied orthogonally across strictly distractor-disjoint clusters, which specific experimental factors cause real-value numerical misattribution during LLM Results editing, and does deterministic full-scope passage verification (`V4` / `V4_arth`) reduce false acceptance relative to external pretrained NLI (`MiniCheck-DeBERTa-v3-Large`) and zero-shot cross-family LLM verification at matched false-rejection rates?
- **Primary Contribution & Falsifiable Nulls:**
  1. *Task-factor decomposition (`Sub-Experiment 2A`, $3 \times 3$ `Draft State x Table Size`):* $H_0^{(2A\text{-draft})}$: Stale-draft seeding produces zero increase in misattribution over placeholder lookup at matched table size (`Stale - Placeholder = 0` pp); $H_0^{(2A\text{-size})}$: Increasing table density from 3 to 8 to 16 rows produces zero increase in misattribution at matched draft state (`16-row - 3-row = 0` pp).
  2. *Deconfounded within-block `Proximity x Sign` (`Sub-Experiment 2B`, $2 \times 2$ on 16-row logs with identical neutral-stale draft and identical row-order frame in common-support blocks):* $H_0^{(2B\text{-prox})}$: Near decoys (`|gap| in [0.003, 0.025]`) do not increase misattribution over Far decoys (`|gap| in [0.075, 0.220]`, pre-specified practical equivalence margin $\pm 5.0$ pp TOST); $H_0^{(2B\text{-sign})}$: Within the same block, higher-score (`+`) decoys produce the same misattribution rate as lower-score (`-`) decoys (`(+) - (-) = 0` pp).
  3. *Decoding, scale, and multi-metric generalization (`Sub-Experiment 2C`):* $H_0^{(2C)}$: At matched false-rejection rate on multi-metric natural revisions (`nDCG@10` + `MRR@10`) and stochastic decoding (`temperature = 0.7`, `k = 3` seeds), `V4` / `V4_arth` achieves no lower false acceptance than `MiniCheck-DeBERTa-v3-Large` or a zero-shot cross-family `LLM-Verifier`.
- **Strongest Non-ML / Simple Baseline:** Deterministic full-scope passage gate (`V4` and arithmetic-aware `V4_arth`), compared directly against pure token set-membership (`V0`, `PatchWrite`), scoped numeric/field/panel gates (`V1`–`V3`), external pretrained NLI (`MiniCheck-DeBERTa-v3-Large`, Tang et al., EMNLP 2024), and zero-shot cross-family `LLM-Verifier`.
- **Why Learned Component Is Needed (if any):** None claimed; Study 1 proved in-domain logistic `V5` collapses algebraically to `V4`. Study 2 tests `V4`/`V4_arth` directly against external pretrained NLI and zero-shot LLM fact-checkers without refitting weights on held-out.

## 2. Target Track & Venue Policy Lock
- **Target Tracks:** Dual-track build from single canonical data source:
  1. `double-blind` (`acl.sty` `[review]`, $\le 8$ content pages main body + unlimited `Limitations`, `Ethics Statement`, `References`, and `Appendix`).
  2. `preprint` (`acl.sty` `[preprint]`, author-attributed, $\le 8$ content pages main body + unlimited backmatter).
- **Anonymity / AI Disclosure Rules:** Zero author/host PII in `double-blind` PDF and ZIP; explicit Generative AI disclosure and per-source dataset/model license table in `Ethics Statement` and `THIRD_PARTY_NOTICES.md`.

## 3. Data Lineage & Sampling Unit Contract
- **Substrate:** Six untouched `BeIR/cqadupstack` scientific and technical benchmarks (`physics`, `stats`, `mathematica`, `tex`, `gis`, `programmers`; CC BY-SA 4.0; corpus commit `e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c`, qrels commit `13595a9f221256a9a21e91c8b0fed3563382b6a7`), 0.0% overlap with Study 1 (`v1` and `v2`).
- **Primary Inference Unit (`usage_role = unit`):** `subforum:query_id` partitioned strictly without replacement into 36 private block pools (every panel — `target`, `near_pos`, `near_neg`, `far_pos`, `far_neg`, `homograph`, `dev`, `bg1`, `bg2` — draws 10 unique queries exclusively from its own block's private pool).
- **Auxiliary / Shared Context (`usage_role = shared_context`):** **NONE** (`0` shared queries across splits, across blocks, or across panels within a block).
- **Splits (`lineage_v4.tsv`):** `train_dev` (`B = 6`), `calibration_val` (`B = 6`), `sealed_heldout` (`B = 24`, 4 blocks per domain).
- **Confirmatory Primary Estimands & Multiplicity Families:**
  - Family 2A ($m = 4$ pre-specified contrasts on `sealed_heldout` $B = 12$, blocks `03`–`04` per domain across all 6 domains, Holm-adjusted): `Stale - Placeholder` (pooled across 3/8/16 rows), `Placeholder - Preserve` (pooled), `16-row - 8-row` (pooled), `8-row - 3-row` (pooled), reported with both 12-block $t_{11}$ CIs and 6-domain $t_5$ sensitivity CIs (plus 16-row slice & interaction diagnostics).
  - Family 2B ($m = 3$ pre-specified within-block contrasts on `sealed_heldout` $B = 24$, blocks `03`–`06` per domain across all 6 domains, Holm-adjusted + $\pm 5.0$ pp TOST on `Near - Far`): `Near - Far` marginal, `(+) - (-)` marginal decoy sign, and `(Near - Far)_+ - (Near - Far)_-` interaction under identical row-order frame and identical neutral-stale draft, reported with both 24-block $t_{23}$ CIs and 6-domain $t_5$ sensitivity CIs.
  - Sub-Experiment 2C (`sealed_heldout` $B = 12$, blocks `05`–`06` per domain across all 6 domains): 24-row multi-metric (`nDCG@10` + `MRR@10`) revision under greedy (`seed = 42`) and stochastic (`temperature = 0.7`, `k = 3` seeds `101, 202, 303`) decoding, plus 96-passage 2-annotator full-passage gold evaluation of `V0`–`V4_arth` vs. `MiniCheck-DeBERTa-v3-Large` and zero-shot cross-family `LLM-Verifier` at default and matched FRR.

## 4. Pilot Control & Adjudication Plan
- **Positive Control Case (`positive_control`):** Accurate target-scope multi-claim passage on `train_dev` block `physics-01` verified accepted by `V4`/`V4_arth` and real `llama-server` inference.
- **Negative / Failure Control Case (`negative_control`):** Homograph/stale swap passage on `train_dev` block `physics-01` verified rejected fail-closed by `V4`/`V4_arth`.
- **Evaluator / Judge Independence:** Multi-annotator cross-family LLM adjudication (two distinct non-editor families per passage, zero calls to `grade.classify`) + external `MiniCheck-DeBERTa-v3-Large` + deterministic arithmetic audit.
- **Mock Quarantine Rule:** Production runner (`study2_runner_v4.py`) enforces `source_kind == "model"` via real `llama-server` GGUF inference and refuses to open `sealed_heldout` unless `verify_freeze.py freeze_v4.json review_v4.json` exits `0`.

## 5. Licensing & Release Gate (`verify_release.py`)
- **Code License & Third-Party Notices:** `LICENSE` (MIT for code) + `THIRD_PARTY_NOTICES.md` (exact per-revision BEIR, CQADupStack CC BY-SA 4.0, Llama 3.1 Community, Apache-2.0, and MIT model notices).
- **Post-Review Rule:** Any edit after final review invalidates approval and requires re-running `verify_release.py`.
