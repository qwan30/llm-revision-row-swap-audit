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
