# Study 3 Wave 2 Extension Protocol (`v5_ext_3arm_deconfounded`)

## 1. Two-Wave Extension Objective
In Wave 1 of Study 3 (`placeholder` vs `in_table_stale`, 240 held-out revisions, locked under `freeze_v5.json` SHA-256 `a393b5ed33bbb3a545cabc2f460e62762a13b27613aa150d684c9ad5f40008e4`), the stale draft seed was drawn from a live `test`-split distractor panel (`stale_seed_panel`) that simultaneously appeared verbatim inside `shown_rows_16` on all 42/42 blocks. To examine how models respond when stale draft numbers are absent from the table, Wave 2 adds a third arm (`out_of_table_stale`) on the exact same 30 held-out `CQADupStack` blocks and 4 GGUF checkpoints (`120` new held-out generations; `360` total across all 3 arms), leaving Wave 1 `heldout_raw_generations_v5.json` untouched. Because Wave 2 changes the stale seed numbers (only 21/60 seed pairs sit on the same side of the target, mean |seed - target| is 0.1423 vs 0.1736, and 32/60 synthetic seeds fall outside the 16-row [min, max] range) alongside table membership and execution wave, the `In-Table Stale - Out-of-Table Stale` comparison contrasts two stale-drafting constructions rather than isolating table membership alone.

## 2. Within-Block 3-Arm Prompt Structure
- Within every block $b \in \{1, \dots, 30\}$, all three arms (`placeholder`, `out_of_table_stale`, `in_table_stale`) share the **byte-identical** `UNIFIED_INSTRUCTION`, `FEEDBACK`, 16-row `Source log` (`shown_rows_16` in identical row order and target slot `0`, `6`, or `13`), and sentence template, differing solely in `<V1>/<V2>`:
  1. `placeholder` (Wave 1): `<BM25_SCORE>` and `<RERANK_SCORE>`.
  2. `out_of_table_stale` (Wave 2): synthetic 3-decimal IR scores in `[0.085, 0.815]`, matching the comparative sign of `in_table_stale`, distance $\ge 0.040$ from target and $\ge 0.011$ from every score in `shown_rows_16` with zero 3-decimal or 2-decimal collisions.
  3. `in_table_stale` (Wave 1 frozen `stale` arm): 3-decimal scores from `stale_seed_panel` that also appear verbatim in `shown_rows_16`.

## 3. Contrasts and Estimators
Evaluated on `fixed16_target_numeric_error` and decomposed into `exact_arm_seed_retention` vs `fresh_nonseed_table_swap` under paired block $t_{29}$ + sign-flip permutation, 6-domain exact $2^6$ sign-flip, and **Crossed `Block x Model` Random Effects (Satterthwaite df)** with Holm $m = 3$ multiplicity control:
- **(a) Wave 1 Confirmatory Contrast:** `In-Table Stale - Placeholder`.
- **(b) Wave 2 Extension vs Placeholder:** `Out-of-Table Stale - Placeholder`.
- **(c) Two Stale-Draft Constructions:** `In-Table Stale - Out-of-Table Stale` (co-varying table membership, seed values/distances, and wave; reported alongside the $B = 12$ strictly in-range block subgroup).
- **(d) Descriptive Between-Block Target Row-Slot Summary & Query-Similarity Decoy Sub-Shares:** Descriptive between-block error summary across target slots `row_0`, `row_6`, `row_13` (`10` distinct blocks each; causal attribution to row depth would require within-table slot rotation) and descriptive query-similarity distractor sub-shares (`decoy_near` vs `decoy_far`) within `Placeholder` fresh swaps.

## 4. Model-Generated Pilot Controls & Dual-Family Blind Gold Audit
- Both `positive_control` (`pilot-v5-ext-pos-01`) and `negative_control` (`pilot-v5-ext-neg-01`, `pilot-v5-ext-neg-02`) are executed live via `llama-server.exe` (`source_kind = "model"`) on `train_dev` (`android-s3-01`) with full SHA-256 prompt/output receipts.
- Full-passage factual and strict gold labels across all 360 held-out Study 3 passages use blind non-self dual-family CoT rubric passes with item-level author table adjudication (`author_supervised_dual_llm_adjudicated_gold`); blank two-annotator human replication sheets covering all 3 arms (`N = 360, n = 144`, 12 strata $\times$ 12 at $\pi_c = 0.40$, zero singletons) ship in `evidence/human_audit_packet/`.

## 5. Provenance and Automated-Check Disclosure
- Wave 2 held-out inference (`heldout_oot_generations_v5.json`, `heldout_oot_receipts_v5.jsonl`) executed on `2026-11-24` gated by an automated integrity check emitted by `study3_runner.py:write_freeze_ext()` (`review_v5_ext.json`), **not** an independent third-party pre-inference review.
- `freeze_v5_ext.json` and `review_v5_ext.json` were subsequently updated post-inference (prior R4 digest `6850c31e8f2729ce33a63ca6df147c5ab6709203c0322e1a26f8aed6c3e39a7a`) during archive cleanup and when restoring Wave 1's verbatim pre-inference `frozen_code/study3_analyze.py` (`f5bf3b42...`). Raw Wave 1 (`heldout_raw_generations_v5.json`) and Wave 2 (`heldout_oot_generations_v5.json`) model outputs and prompt receipts remain byte-identical to their original GPU runs.
