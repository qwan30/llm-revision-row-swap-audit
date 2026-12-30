# Counterexamples and scope

## C013 · Appendix D, p. 22, main.tex lines 355 and 366

Use the finite population of 146 H2 rows. Let V indicate passing V3 and R indicate eligibility for the unseen analysis. There are 80 with V=1, R=0 and 66 with V=0, R=1. For any outcome Y with any distribution on those rows, P(R=1 | V,Y)=1−V=P(R=1 | V) on its support. Missing at random conditional on V is compatible with the selection. Positivity fails at V=1. This refutes the inference from selection alone. The manuscript leaves the conditioning set implicit. It does not identify missing outcomes or establish that the actual process is MAR for every choice of covariates.

## C015 · Appendix D, p. 23

On the example table, 0.298 is displayed and 0.999 absent. The text “0.298 0.999” has a match. The public evaluator rejects it. See reviews/cross_A.md for direct tests including order reversal. This distinguishes existential and universal membership even on two tokens. It does not invalidate rates from the actual evaluator.

## C011 · Figure 1a and introduction

Rows 00 and 10 have ZQRM and BM25 in common, with test 0.298 and dev 0.430. Scripts/bridge.py counts two matches on each of 60 unqualified keys, exactly one with the full scope. Only two-field uniqueness fails.

## C014 · Table 26

Row tokens {BM25}, claim tokens {BM25, other}. Row recall is 1. Exchanging roles gives 1/2. Adding unmatched claim tokens leaves the original recall unchanged. These are different invariances.

## C010 · rejected draft only

With denominator one, all flags on and zero coverage and distance, the decimal fit gives 2233435217404769 at scale 10^15. See prelock.txt for the erroneous higher floor. The locked spec incorporates the precise value. The displayed four-place probability remains 0.9032.
