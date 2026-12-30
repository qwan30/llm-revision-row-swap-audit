# Further findings after the two formal reviews

The following additions are separate from the original reviewer-approved correction file. They leave the locked specification, original paper, labels and outputs unchanged.

|Priority|Location|Evidence|Proposed correction and effect|
|---|---|---|---|
|Low|C052–C053, Figure 1|[Actual instruction and drafts](evidence/walkthrough.json)|Mark the instruction and draft as schematic. The generic instruction asks for the named panel. The draft and table supply ZQRM. The displayed instruction explicitly names ZQRM and the displayed placeholders abbreviate the real strings. This affects interpretation of the prompt, with no change to the measured contrast.|
|Low|C095 and C272, Related Work|[Public abstract](evidence/citations/abstracts.json) for Bukkapatnam et al.|Call TABFAITH the benchmark. STAF measures claim-to-cell alignment and CAVE repairs unsupported spans. The paper's comparison to a revision pipeline still applies.|
|Low|C631, Table 24, page 39|[Interval check](evidence/arena.json)|For 21 false rejections among 65 clean calibration passages, the upper Clopper–Pearson limit is 45.0549567%. Use 45.1% when rounding once to one decimal. The stored limit of 45.05% rendered as 45.0%. This affects a displayed endpoint only.|
|Low|C454, Wave 1 pilot power|[Six pilot block differences and both power calculations](evidence/diagnostics.json)|State that 91.74% uses the displayed 15.81-point SD. Using 15.8113883 gives 91.73%. The separate planning value of 87.94% at 16.90 points is unchanged.|
|Low|C367, C368, C381 and C404, Tables 9–10|[Endpoint audit](APPENDIX_AUDIT.md)|Round once from full precision. Four 0.01-point differences were independently confirmed. No direction or test result changes.|
|Interpretation|C564–C566, Appendix D|[Quarantined example](evidence/gold.json)|Retain the paper's request for re-adjudication. On VYKD the additional BM25 score 0.307 matches the evidence. A strict target-only violation and factual inaccuracy are different decisions. The record is outside the 281 unseen passages.|

C491 and C554 repeat issues C013 and C015. C653 repeats the symmetry issue C014. The [original proposals](PAPER_CORRECTIONS.md) and [counterexamples](counterexamples/findings.md) remain applicable. Any relabeling or new scoring definition would be a new analysis.
