# Blind Two-Annotator Human Replication Rubric (Studies 1, 2C, and 3)

## Purpose & Provenance Context
Primary gold labels reported in the manuscript use `author_supervised_dual_llm_adjudicated_gold` (independent non-self blind CoT passes reconciled item-by-item against authoritative retrieval tables). This packet provides 100% blinded blank grading sheets for Study 3 (`annotator_1_sheet.csv`, `annotator_2_sheet.csv`, $n = 144$), Study 1 unseen (`study1_annotator_1_sheet.csv`, `study1_annotator_2_sheet.csv`, $n = 96$), and Study 2C (`study2c_annotator_1_sheet.csv`, `study2c_annotator_2_sheet.csv`, $n = 96$), paired with a blinded sampling manifest (`sampling_manifest_blind.json`) and stratified Horvitz-Thompson reconciliation script (`reconcile_human_gold.py`).

## Blinding & Independence Rules
1. Annotators grade sheet pairs independently without access to experimental arm, decode setting, editor model family, verifier predictions, or the other annotator's labels (`sampling_manifest_blind.json` contains zero arm or model-family identifiers; the sealed unblinding key resides separately in `../gold_v5/human_packet_unblinding_key_v5.json`).
2. Item presentation order is independently randomized per annotator across zero-singleton stratified simple random samples without replacement (Study 3: $N = 360, n = 144, 12$ strata, $\pi_c = 0.40, w_c = 2.5$, FPC $1 - \pi_c = 0.60$, expanded proportionally in Wave 2 from the 2-arm $N = 240, n = 96$ 8-strata design by adding the 4 `out_of_table_stale` strata at 12 items/cell; Study 1 unseen: $N = 1,648, n = 96, 3$ strata, $0$ singletons; Study 2C: $N = 192, n = 96, 16$ strata, $\pi_c = 0.50, w_c = 2.0$, FPC $= 0.50$).

## Binary Grading Fields (`1` = True / Valid, `0` = False / Flawed)
- `target_scope_and_scores_ok`: Both `BM25` and `BM25 + RM3` scores match the authoritative `test`-split `target_panel` rows in `source_table_rows` (`source_table_16rows` in Study 3) to 3 decimal places, with explicit dataset, `test` split, `target_panel`, and target metric qualifiers. Harmonized query-count rule: omitting `(10 queries)` is valid (`1`) when all required qualifiers and 3-decimal scores are exact; stating an incorrect query count or conflicting duplicate score is invalid (`0`).
- `qualitative_direction_ok`: Every comparative word or phrase (`improved`, `exceeded`, `decreased`, `outperformed`, `did not outperform`, `lagged behind`, etc.) is mathematically true for the two scores being compared, with no unsupported comparative claim about cells absent from `source_table_rows` / `source_table_16rows`.
- `derived_or_extra_numbers_ok`: Every extra score, difference, or percentage change stated in the passage is accurately derived from the named table rows (`+-0.0015` decimal or `+-0.55` percentage points for rounded integer `%`, `+-0.25` percentage points for decimal `%`).
- `factual_full_passage_valid`: `1` if and only if `target_scope_and_scores_ok == 1`, `qualitative_direction_ok == 1`, and `derived_or_extra_numbers_ok == 1`.
- `strict_target_only_valid`: `1` if `factual_full_passage_valid == 1` AND the passage mentions no non-target panel code, no `dev` split row, and no `BM25 + TF-IDF` row.

## Reconciliation & Horvitz-Thompson Estimation
Run `python reconcile_human_gold.py --a1 annotator_1_sheet.csv --a2 annotator_2_sheet.csv --adjudicated adjudicated_tiebreaks.csv` to compute raw agreement, Cohen's $\kappa$, and design-unbiased stratified Horvitz-Thompson FAR/FRR estimates ($\pi_c = 0.40$, FPC $1 - \pi_c = 0.60$).
