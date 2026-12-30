# Supplemental Reviewer B decision on C012

**REPRODUCED for all 9,216 released Study 1 target opportunities.** V4 and V5-Log gave the same claim decision on every opportunity in both the stored parse and the fresh parse. Both rejected all 1,207 unresolved opportunities. Their passage decisions differed on 256 of 4,608 revisions.

| Released split | Passages | Target opportunities | Both accept | Unresolved | Scored candidate pairs | Passage disagreements |
|---|---:|---:|---:|---:|---:|---:|
| Development | 1,728 | 3,456 | 2,486 | 453 | 26,959 | 105 |
| Calibration | 1,152 | 2,304 | 1,588 | 312 | 18,148 | 63 |
| Held-out | 1,728 | 3,456 | 2,454 | 442 | 27,420 | 88 |
| Total | 4,608 | 9,216 | 6,528 | 1,207 | 72,527 | 256 |

I verified the fit, scoring packets, raw run files and parser against the v7 ZIP in my separate extraction. I indexed the raw generations, independently matched the displayed rows to their assigned study conditions and re-created each scoring packet's blinded text from its raw revision. With the released parser and number normalization, I reconstructed the eight binary flags, coverage, distance, affine score, sigmoid, cutoff decision, and the added V4 passage tests in separate code. I matched the stored and recomputed decisions against every row of the submitted CSV, with no duplicate or unmatched split/ID/method key. All split counts and the observed extrema matched the summary. The smallest all-indicators-on probability was 0.903212082019199 and the largest any-indicator-off probability was 0.02006986040512903. They bracket the recorded cutoff 0.4616409712121634.

The finite agreement now has direct empirical support. It measures equivalence of the two decisions on the released corpus, including the fitted model's development and calibration inputs. It does not certify factual accuracy, new inputs, other fits, or equality of the two passage gates. The earlier open proof obligation still applies to a universal operational claim including all reachable features, parser behavior, floating-point evaluation and row aggregation.

Reviewed SHA-256 values are df84c8b9911dd07de36ef08775332667794085321d25b8a04e1241a415c44c68 for [decisions.py](../scripts/decisions.py), 99bc655eecaa13970bb14360dbf98c387c1d0567be04fe83fb34906d88e63564 for [decisions.json](../evidence/decisions.json), and c825e44fc728cea014b4bc87a2f186ef8dd60f60a108eab7864b312ec5c97952 for the [decision trace](../evidence/claim-decisions.csv).
