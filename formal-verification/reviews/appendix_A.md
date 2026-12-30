# Reviewer A · Appendix Tables 9 and 10

**Confirmed four discrepancies of 0.01 percentage points.** The published values reproduce the two rounding operations in the released analyzer. Rounding the unrounded endpoints directly to two decimal places gives the last column.

| Table, endpoint, rung and signed contrast | Bound | Unrounded (pp) | Published (pp) | Rounded once (pp) |
|---|---|---:|---:|---:|
| 9, parser any error, L3, D − C | Lower | −3.244565866 | −3.25 | −3.24 |
| 9, parser any error, L3, B − A | Lower | −1.625123849 | −1.62 | −1.63 |
| 9, pure judge any error, L2, (D − C) − (B − A) | Upper | +5.565145088 | +5.56 | +5.57 |
| 10, pure judge misattribution, L3, B − A | Upper | −1.194963069 | −1.20 | −1.19 |

I worked from the published aggregate `study/tables_v2/master-analysis-v2.json` in the v7 anonymous ZIP, member SHA-256 `03fb6cdeeb3335cbfd551a19df16231a56917607955362f82e7286f9584c186c`. Each row has 36 paired blocks and eight claims per block and condition. Let x be the signed contrast in counts within a block. Integer enumeration of the possible sum S and sum of squares Q recovered a unique pair for each released mean (two decimals, pp) and standard error (three decimals, pp). In table order, (S,Q) was (14,134), (16,108), (−5,105) and (−25,127). I evaluated the mean as 100S/288 and the standard error as (100/8)√[(Q−S²/36)/(35×36)]. Using the 0.975 quantile of Student's t with 35 degrees of freedom gave the endpoints above and reproduced each archived two-sided t-test p-value within 2×10⁻¹⁶. This independent reconstruction used published aggregates without reading individual held-out records.

The archived `study/analyze_v2.py` first rounds the proportional endpoint to five decimal places (line 333), then multiplies by 100 and rounds again to two decimal places (line 380). Executing those operations with Python float reproduced all four manuscript values. Rounding once changes the displayed precision only. All three Table 9 intervals still include zero, and the Table 10 interval stays below zero. The four paired point estimates and their directions are unaffected.
