# Reviewer A · cross-review of Reviewer B

Reviewed B's original report at SHA-256 `a7095608567f9f3d26f64e4dfdbb392d8a01eca0e202bce0d8c538cb0cf761fc`. The locked `Spec/Claims.lean` still hashes to `aa2072e152352c04f384a985baf5d473273b51caddf52311c644875e23bfff12`.

| Finding | Decision | Independent check |
|---|---|---|
| B1 | ACCEPT | Parsing the published fit with decimal arithmetic gives 2233435217404769 for all eight bits true with zero coverage and distance. Dropping only precision and raising coverage to one gives −3888262075611542. The revised C010 contains both exact bounds. |
| B2 | ACCEPT | I executed the public passage evaluator on a synthetic table containing the two target rows from Figure 1. The mixed-value test below distinguishes the printed phrase's existential reading from the implemented rule. The executable uses a nonempty collection and requires exact membership for every extracted decimal string. Reported rates concern this implementation. |
| B3 | ACCEPT | Lines 506–546 and 573–579 of the released `verifier_v2.py` separate candidate-row decisions and passage gates. Table 28 A15 independently distinguishes them on the printed evidence, with 36/36 V5-Log accepts and 0/36 V4 accepts. C007/C010 cover the two mathematical components scoped in round 1. |
| B4 | ACCEPT | I read the released aggregate `study3c_blind/statistics.tsv`. The parser and reread rows give 70/33 and 72/35, both +15.42 pp. Their intervals are [6.78, 24.06] and [7.41, 23.42]. The flagged adverse comparison gives 68/38 or +12.50 pp. This cross-check addresses released summaries. Human validation and errors outside flagged slots remain open. |
| B5 | ACCEPT | The released oracle reads two ordered column indices, fills the known placeholders, and counts exact equality of reconstructed and reference strings. The released TeX records 30/30 excerpts, 60/60 targets and 0/60 donor tokens. The main text specifies 8 expert and 22 medium-tier articles. This supports the finite known-location reading. |

**B2 replication.** The two executable source files agreed line-for-line with the anonymous ZIP after newline normalization. I called `evaluate_passage_v5(text, TableSchema.from_rows(rows, rows))["v0_accept"]` on two target rows, both CQADupStack-Android, test, ZQRM, nDCG@10, with method/score pairs BM25/0.298 and BM25 + RM3/0.289. Inputs and observed decisions were as follows.

| Prose | Accept |
|---|---|
| Empty string | False |
| `0.298` | True |
| `0.999` | False |
| `0.298 0.999` | False |
| `0.999 0.298` | False |
| `0.298 0.298` | True |
| `0.2980` | False |
| `298` | False |

An existential rule accepts both mixed cases. The source has the same explicit universal quantifier in `study/schema_gate_v5.py` lines 1998–2000 and `study/study1_sensitivity_v4.py` lines 712–714. The decimal spellings test also shows why the correction should describe extracted **strings**.
# Reviewer B cross-review of Reviewer A

The reference is the v7 PDF with SHA-256 6d7826d2ea2866bb4bb07299a2ca8bc6021c1682852e0da49cd76d9b22654d1e. I tested A's five objections against a fresh local extraction of the released supplement. I looked for a narrower reading on which each disputed statement remained valid. My round 1 report preceded access to A's report.

| ID | Decision | Independent result and scope |
|---|---|---|
| A01 | ACCEPT, pre-freeze repair confirmed | From the JSON decimal literals, the all-true lower envelope is the intercept plus the eight indicator weights. The upper envelope with any missing flag subtracts the smallest indicator weight (precision) and adds full coverage. Scaling by 10^15 gives 2233435217404769 and −3888262075611542. The earlier lower bound exceeds its attained minimum by six. Corrected spec aa2072e1… matches both values. |
| A02 | ACCEPT, larger obligation open | I calculated the deliberately infeasible all-on, coverage-zero, distance-one probability as 0.012626543949268071, below 0.4616409712121634. With matching numbers the released feature extractor sets distance to zero. The finite fallback certifies C007/C010 only within their given domains. The scorer takes a maximum over candidate rows and also has early exits. The archived A15 passage control accepts 36/36 under V5-Log and 0/36 under V4. This agrees with the manuscript's explicit claim-level qualification. Formalizing the full operational bridge remains open. |
| A03 | ACCEPT, manuscript wording needs correction | I built 146 finite records matching the H2 split, 80 with V=1 and 66 with V=0, alternating outcome Y within each stratum. For R=1−V, all conditional probabilities P(R=1 given V,Y=0) and P(R=1 given V,Y=1) equaled P(R=1 given V), exactly 0 for V=1 and 1 for V=0. This shows the published selection facts are consistent with MAR conditional on V and zero selection probability on inspected rows. The joint data do not identify the missing-outcome mechanism for every conditioning set. Evidence for the narrower unseen-population estimand survives. |
| A04 | ACCEPT, scope clarification | I tested both lookup definitions on every released target cell. All 60 two-field queries produced multiple candidates, and all 60 became singleton correct cells after filtering dataset, test split and nDCG@10. For android-s3-03 / ZQRM / BM25, the test row gives 0.298 and the dev row 0.430. The lookup success count reproduces within the named scope. |
| A05 | ACCEPT, clarify the intended invariance | I evaluated extract_symmetric_features on a real Study 1 target row. With a claim containing all five distinct row tokens plus one extra token, coverage was 1. Reversing the two token-set roles by appending the extra token to the candidate row produced 5/6. Appending another unshared claim token left coverage at 1. Directional row recall and invariance to irrelevant claim tokens reconcile the observed values and the wording intended by the feature test; literal symmetry under set interchange fails. |

The independent command output is in [cross-check.txt](reviewer_B_evidence/cross-check.txt). A01 concerns a pre-freeze draft and closed before proof writing. A03–A05 concern the published wording. A02 limits claims about the end-to-end implementation and does not invalidate the nine audited declarations.
