# Proposed corrections for v7

These edits apply to the manuscript only after author approval. No source or archived score was edited.

1. **Major · Appendix D, p. 23, C015.** Replace “any log-present number token” with “V0 accepts when the cleaned passage contains at least one extracted decimal token and every extracted decimal string occurs in the shown score set.” Identify the extraction regex in schema_gate_v5.py lines 1998–2000. Recomputing an existential variant would be a new experiment.
2. **Major · Appendix D, p. 22, C013.** Replace the MAR assertion with “The 66 unseen H2 rows contain no V3-positive cases. They cannot alone identify performance for the 80 previously inspected V3-positive rows without extrapolation. We therefore report the unseen target and sensitivity bounds.” Keep the reported estimand.
3. **Moderate · Introduction, C011.** Specify lookup within the named dataset, test split and nDCG@10, keyed on target panel and method. The scoped 60/60 result holds.
4. **Moderate · Table 26, C014.** Use “Fraction of distinct row tokens present in the claim, invariant to adding unmatched claim tokens.” Define zero for empty row-token sets.
5. **Scope · Appendix D, C012.** State that the separation argument is for candidate rows aggregated to claims in Study 1. Number agreement forces zero distance. Record the deployed cutoff 0.4616409712121634. The V4 passage filter also checks comparisons, additions and ambiguity. Full operational equivalence would require a separate proof covering feature extraction, floating arithmetic and aggregation.

A human replication, new checkpoints and natural span localization would each constitute new evidence. None follows from replaying the published labels.
