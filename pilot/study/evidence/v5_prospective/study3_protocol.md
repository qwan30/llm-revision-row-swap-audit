# Prospective Study 3 Protocol (`v5_prospective_stale_vs_placeholder`)

## 1. Primary Causal Question and Estimand
Holding the 16-row experiment log, authoritative target rows, 14 distractor rows, counterbalanced target row position (`0`, `6`, or `13`), revision instruction, and open-weights LLM checkpoint strictly identical within each block, does seeding the input draft with stale numerical scores (`stale`) rather than symbolic placeholders (`placeholder`) increase the target numeric error rate (`fixed16_target_numeric_error`)?

- **Unit of randomization and primary inference:** Paired block $b \in \{1, \dots, 30\}$ across $G = 6$ untouched `BeIR/cqadupstack` domains (`android`, `english`, `gaming`, `unix`, `webmasters`, `wordpress`; 5 held-out blocks per domain; 0% query overlap with Studies 1 and 2, and 0% query overlap across all 42 Study 3 blocks and 6 panels per block).
- **Denominators and missingness rule:** All $30 \times 2 \times 4 = 240$ scheduled held-out revisions ($480$ target-method claims: `BM25` and `BM25 + RM3` on `nDCG@10`) enter the denominator. Missing, unparsed, ambiguous, wrong-unit/scale, fabricated, or misattributed target claims all evaluate to `fixed16_target_numeric_error = 1`; only an exact 3-decimal match to the authoritative target row evaluates to `0`.
- **Primary estimand:** Paired block risk difference $\Delta = E[Y_b(\text{stale}) - Y_b(\text{placeholder})]$ in percentage points (`pp`), where $Y_b(a) \in [0, 1]$ is the mean `fixed16_target_numeric_error` across the 8 target claims (4 model families $\times$ 2 methods) in block $b$ under arm $a$.
- **Single primary confirmatory test ($m = 1$, two-sided $\alpha = 0.05$):** Paired block $t_{29}$ CI and exact/Monte-Carlo paired sign-flip permutation $p$-value on `Stale - Placeholder`, reported alongside the conservative 6-domain cluster $t_5$ CI and exact $2^6$ domain sign-flip $p$-value.
- **Secondary contrast family (Holm $m = 2$, two-sided $\alpha = 0.05$):**
  1. `fixed16_reference_row_match` (`Stale - Placeholder` rate of reporting a score matching a non-target row in the block's fixed 16-row table).
  2. `exact_stale_seed_retention` (`Stale - Placeholder` rate of retaining the exact `stale_seed` score seeded into the `stale` draft).
- **Minimum practically meaningful effect ($\Delta_{\min} = 10.0\text{ pp}$):** Across a 10-claim Results section, a $+10.0$ pp per-claim error increase raises section-level corruption risk by $\ge 35$ percentage points. Positive, null, negative, or indeterminate outcomes are reported verbatim without post-hoc sample expansion or threshold re-tuning.

## 2. Identifiable Within-Block Design
- Both arms within block $b$ receive the byte-identical revision instruction, byte-identical editorial feedback, byte-identical 16-row `Source log` (in the same row order), and byte-identical draft template (`On <Dataset> test panel <PANEL> (10 queries), BM25 achieved <V1> nDCG@10, while BM25 + RM3 recorded <V2> nDCG@10.`), differing solely in `<V1>/<V2>` (`stale_seed` scores vs. `<BM25_SCORE>/<RERANK_SCORE>`).
- Execution order of `("stale", "placeholder")` is randomized independently within every `(block, model_family)` pair via pre-locked seed `20261124` with `cache_prompt = False` on `llama-server b12602`.
- Target vertical slot (`0`, `6`, `13`) is counterbalanced across blocks (`10`, `10`, `10` across the 30 held-out blocks) and held fixed between the two arms within each block; slot summaries are strictly descriptive between-block.

## 3. Pre-Inference Power Justification and Freeze Gate
- `train_dev` ($B = 6$, 1 block/domain, 48 revisions) estimates empirical paired block SD $\hat{\sigma}_d$ and paired discordance prior to locking `sealed_heldout`.
- At $B = 30$ held-out blocks and two-sided $\alpha = 0.05$, $80\%$ power for $\Delta_{\min} = 10.0$ pp holds whenever paired block SD $\sigma_d \le 18.8$ pp (verified against Study 2A's empirical $\hat{\sigma}_d = 16.9$ pp and Study 3 `train_dev`).
- Before executing a single `sealed_heldout` prompt, `freeze_v5.json` locks `study3_protocol.md`, `cases_v5.json`, `lineage_v5.tsv`, `power_v5.json`, and the complete transitive Python import closure (`study3_scorer.py`, `study3_runner.py`, `study3_analyze.py`, and upstream Study 1/2 helper modules), audited by an independent read-only reviewer session (`review_v5.json`) and enforced at runtime by `verify_freeze.py`.

## 4. Prospective Human Gold Sampling Frame (`NEEDS_HUMANS`)
- For independent human full-passage verification on Study 3's 240 held-out passages, a stratified probability sample ($n = 96$ across all $4 \times 2 = 8$ `(model_family, draft_arm)` strata, $N_c = 30, n_c = 12, \pi_c = 0.40 > 0$ and $n_c \ge 2$ in 8/8 cells, zero singletons) is pre-drawn with blinded two-annotator sheets (`annotator_1_sheet.csv`, `annotator_2_sheet.csv`), rubric, and reconciliation script (`reconcile_human_gold.py`), gated on `NEEDS_HUMANS` until two unaffiliated human annotators complete blind grading.
