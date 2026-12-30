# Supplementary checks of the v7 appendix

## C012 · finite classifier agreement

The [decision trace](evidence/claim-decisions.csv) joins each archived target to its split, blind ID and method. The [summary](evidence/decisions.json) includes the cutoffs and measured extrema. [Reviewer B](reviews/appendix_B.md) independently matched the decisions.

|Split|Targets|Both accept|Unresolved, both reject|Passage disagreements|
|---|---:|---:|---:|---:|
|Development|3,456|2,486|453|105/1,728|
|Calibration|2,304|1,588|312|63/1,152|
|Held-out|3,456|2,454|442|88/1,728|
|Total|9,216|6,528|1,207|256/4,608|

Both the stored and reparsed claims yielded zero V4 versus V5-Log disagreements. The 72,527 scored candidate pairs bracket the deployed cutoff as predicted. Development and calibration are included in the finite comparison. Agreement measures neither external accuracy nor human endorsement. Passage V4 adds comparison, addition and ambiguity checks. The universal operational proof remains open.

## Tables 6 through 17

The [Study 1 calculations](evidence/study1-tables.json), [retrieval checks](evidence/retrieval.json) and [Study 2 calculations](evidence/study2.json) cover 107 data rows and 747 numeric entries in source order. Each JSON record gives the TeX path and line, printed values, recalculated values and zero-based mismatch positions. Numeric comparisons allow half a unit in the last printed place plus a floating-point tolerance of at most 1e−9. Missing markers are excluded. All 107 rows have individual entries in the [ledger](CLAIM_TRACEABILITY.csv).

**743 of 747** numeric entries agree directly. Four interval endpoints differ by 0.01 percentage points when rounded once. The archived implementation rounds the proportion to five decimals before converting it to points and rounding again. That reproduces all four published endpoints. No interval changes whether it includes zero. The strict [comparison log](evidence/study1-tables.log) retains a failing exit code. [Reviewer A](reviews/appendix_A.md) independently confirmed the four differences.

|Claim|Location|Printed|Single rounding|
|---|---|---:|---:|
|C367|Table 9, parser L3 D−C lower|−3.25|−3.24|
|C368|Table 9, parser L3 B−A lower|−1.62|−1.63|
|C381|Table 9, judge L2 interaction upper|+5.56|+5.57|
|C404|Table 10, judge L3 B−A upper|−1.20|−1.19|

**Proposed minor correction.** Retain full-precision proportions through the analysis and round once at display time. If keeping historical outputs, document the two rounding stages instead. No changes were made to the originals.

Study 1 uses archived parser and judge labels. The rerun reconstructs paired counts, t intervals, sign flips, multiplicity adjustments and crossed random effects from block-by-model matrices. Study 2 uses the released parser on archived revisions with independent aggregation and constrained restricted likelihood optimization. Study 2A reproduces +12.15 points with the frozen display-scoped definition and +17.71 points with the later fixed-16 definition. These are separate endpoints.

An initial Study 2B comparison applied the overall 24-block sign contrast to RM3, producing −1.04 points. The [first output](evidence/study2-first.json) records that scope error. Appendix C, main.tex line 291 and study2_cre_reanalysis.py lines 652–670 specify 16 blocks with opposite realized near signs, ordered by the RM3 gap. Reconstructing those signs gives −4.6875 points and exact p = 0.58984375. All 19 rows of Tables 12, 14 and 17 pass at displayed precision.

Retrieval means for Tables 8 and 15 use 4,677 and 5,017 released query scores respectively. Document counts, baseline references and Table 16 means were compared with packaged metadata. Full corpus ranking, external baseline provenance and training exposure remain unverified. The 747 values are a mixture of recomputations and consistency checks. They overlap with other ledger entries.

## Tables 18, 22, 23, 26 and 28 and Appendix F

[55 additional verifier rows](evidence/verifier-tables.json) contain 417 numeric comparisons and 46 categorical checks. The printed values matched in all cases. Table 26 checks the archived fit's training summaries, coefficients, threshold, rank and selected cross-validation margin. It does not refit the classifier or resolve C014. Table 22 recomputes six false-accept and false-reject operating points from released supports and medians from archived lengths. Table 18 and the extension recompute rates and counts using frozen labels and model decisions. The explicit C873 denominator row was previously skipped because it begins with a LaTeX rule.

For Table 23, the RQHU example contains BM25 = 0.666 and BM25 + RM3 = 0.628. Both schema settings accepted the baseline and all 12 false mutations, including the claim that the two methods tied. Both rejected the two explicit controls. The check takes the fixture's validity labels as supplied. Reproducing these decisions confirms the reported failure. It does not certify the prose verifier.

For Table 28 the released adversarial generator and passage evaluator ran 16 variants on 36 held-out blocks, with six decisions per generated passage. Direction inversion (A15) was accepted by V5-Log on 36/36 and V4 on 0/36. This controlled example and the separate 256 naturally occurring passage disagreements support the same scope distinction.

Taken together the 162 rows have 1,164 numeric and 46 categorical comparisons. Four numeric endpoints differ with single rounding. All other comparisons matched at printed precision. Printed counts, denominators and rates are correlated and should never be treated as independent replications.

## Additional appendix checks

[Blinded assessment](evidence/ratings.json) and [test log](evidence/ratings.log). Both raters marked the same 86 invalid and 58 valid passages under both factual and strict criteria. All 13 direction discrepancies had the same orientation. Agreement was 131/144 with kappa 125/281. Adjudication records cover those 13 IDs. These artifacts cannot establish independence of the sessions or accuracy against human judgment.

For 12 independent strata of 30 units sampled without replacement at 12 per stratum, the check maximizes the probability of seeing zero events over every allocation of a fixed total of events. It multiplies the hypergeometric probabilities within each allocation and retains the largest product at each subtotal. Seven events give a maximum of 0.0279936 and eight give 0.01679616. Inverting at 0.025 leaves an upper count of seven. Dividing by the observed denominators gives 8.1395% and 12.0690%. The rounded paper values match. For an outward-rounded bound use 8.14% and 12.07%.

[Post-freeze verification](evidence/postfreeze.json) regenerated inputs, decisions and summaries in an isolated copy and checked 1,061 decisions against 1,255 unique scored prompts. Both conjunctions accepted the original passage. They rejected 11/12 and 12/12 of the false mutations that passed the schema gate. In a separate [ordinal comparison test](evidence/extensions.json), replay accepted all 30 true variants and all 60 false variants. For example the Android panel ZQRM has BM25 0.298 and BM25 + RM3 0.289. Appending a sentence that the latter finished ahead of the former still passed.

[TabFact overlap](evidence/overlap.json) matched 48 earlier pairs by input hash, table, document, statement and label. At 0.631 the later Bespoke scores give 37/48 with 11 false rejects, 0 false accepts and Wilson interval 63.46–86.69%. Across all 200 items, Bespoke and DeBERTa respectively got 149 and 120 correct, including 112 and 93 on the 152 additional items. The overlapping sample is dependent. The check used released scores without rerunning inference.

[TeX and hosted replay](evidence/extensions.json) matched 240 TeX prompt and output hashes and all positive ledger items. Counts were 136 versus 46 anywhere and 90 versus 43 attributed to the original method on the target panel. Replacement also introduced 25 ties. The hosted replay reproduced 259/1,260 responses and bounds spanning zero for each of three effects. Only the Flash configuration completed all prompts.

[Study 3C readings](evidence/overlap.log) agree with each other on all 480 slots and differ from the parser on seven, affecting four stale indicators. Totals shift from 70/33 to 72/35. The contrast remains 15.42 points, with different block-level uncertainty. [Secondary checks](evidence/secondary.json) reconstruct all seven Study 3C paired intervals and two-sided sign-flip probabilities from the block differences, and the Holm adjustment from 15 recorded checkpoint probabilities. The non-target panel mention comparison illustrates the distinction between the paired t interval [0.48, 9.52] points and the exact probability 0.0703125. Historical Q8 manifest bytes remain unavailable for 120 responses.

## Worked example, diagnostics and amendment history

The [Figure 1 reconstruction](evidence/walkthrough.json) compares six displayed Android rows with the log, checks nine revisions and joins NFCorpus blind prose with its adjacent citation. The actual prompt identifies the target implicitly through the draft. In the example, three models kept both in-table stale scores but recovered both targets in the other two arms. The [additional corrections](SUPPLEMENTAL_FINDINGS.md) distinguish schematic text from a literal quotation.

The [amendment rerun](evidence/amendment.json) matched all ten report sections. Fifteen of the 24 frozen Study 1 artifacts changed. Rescoring 1,008 Study 2 passages left all 2,400 target labels unchanged. Passage flags did change, including 35 among the 816 Study 2A and 2B passages. [Model records](evidence/provenance.json) agree across the two locks and attribution notices. We did not authenticate the original GPU hardware, runtime, timing or first access to held-out material.

[Study 1 diagnostics](evidence/diagnostics.json) give five-way kappa 0.83284 on 3,456 target claims. Of the 555 misattributions, 13 had the target score. The L3 stale score recurred in 259/408 misattributions. Among 262 cited-arm misattributions with a different score, only five had a target ID immediately adjacent, while 41 included it somewhere in the passage. [Decoy position](evidence/decoding.json) covaried with proximity. In 15 shallower blocks C minus A was −19.17 points, compared with −4.41 in 17 deeper blocks. Four tied on position.

In Study 2C, 11/192 greedy and 24/576 stochastic claims were swaps. Averaging the three seeds within prompt gave +1.56 points with paired interval [−6.10, +9.22] and equivalence-test p = 0.172. This does not establish equivalence within five points. Wave 2 had 114/240 non-correct slots. Of the 50 exact synthetic-score matches, 46 were out-of-log errors and four were ambiguous. The conditional power calculation integrates the rejection probability over the chi-square distribution of the variance estimate. At a 10-point effect, power falls from 87.94% at the planning standard deviation of 16.90 to 54.4% at the observed 25.59.

## Verifier audit

The [legacy rerender](evidence/render-legacy.json) matched 31 TeX files including the macros. An earlier attempt exhausted memory. [Comparison of 46 rows](evidence/arena.json) checks printed values against archived aggregates, recomputes the 40 dominance classifications and reconstructs the pooled three-family PoT rates from individual decisions. The Manski and Imbens–Manski entries were compared with stored summaries. This comparison alone cannot validate the assumptions of those bounds. [Paired inference](evidence/paired.json) independently reproduced the 36 unweighted rate differences, exact McNemar probabilities and block-based significance markers. The stars use block means and the parenthetical probabilities use discordant passages.

The [gold-label audit](evidence/gold.json) checked 2,092 response hashes and non-self assignments, four agreement coefficients and 1,046 reference decisions. The 705 adjudications included 400 disagreements, 193 missing-score cases and 112 unanimous audits. Across all routes, 274 factual labels differed from initially unanimous votes. All six human replication sheets had blank validity columns. Of the 281 unseen passages, 242 share 32 blocks with previously inspected passages, with zero exact passage matches. Changing just the two specified significance judgments moves the weighted schema FAR from 1.17 to 1.83% and FRR from 4.54 to 4.08%. No label was edited.

## Citation coverage

The [comparison workbook](evidence/citations/citation_crosscheck.xlsx) covers all 94 rendered bibliography keys. The submitted bibliography hash agrees with the archived adjudication, which reports 86 core agreements and eight qualified records. The new non-blind public metadata check recovered 77 machine-readable records. The [gate](evidence/citations/cx_gate.json) flags all 94 for review because independent isolation cannot be attested. Formatting differences, abbreviated page metadata and alternate names require judgment. This check confers no bibliographic certification.

[Public abstract evidence](evidence/citations/contexts.json) contains 49 abstracts across 60 selected records. The closest-work check supports detection of outdated spans by Zou et al., cell-level checking and repair by Bukkapatnam et al., altered evidence in SciClaimEval, a 4B table-referencing critic by Yang et al. and prespecified report content by Fan et al. C095 compresses the benchmark and its two companion methods. Kruthof et al. describe Edit-Ripple Adherence, PatchWrite checks compilation and numeric provenance, and Liu et al. analyze a salient-constraint shortcut. The Alfaqeeh abstract supports numeric decoys but does not by itself establish the exact offset rule. The Karamat publisher page returned HTTP 403. Topic-level corroboration does not establish every comparison, technical detail, or novelty assertion.

## Additional checks of the figures and power calculations

[Vector graphics](evidence/figures.json) were read from the two generated PDF figures in the submitted TeX tree. The audit used the horizontal tick positions to recover the values. All 15 checkpoint markers and 30 interval endpoints agreed within 0.001 percentage point with the archived contrasts. The unused checkpoint-table.tex also matches the 15 estimates to two decimals. All six SciGen bar lengths agree with their printed labels and table values at displayed precision. This checks the figure rendering against the saved analysis. It does not independently establish historical model outputs or certify all legacy plots.

The [diagnostic calculations](evidence/diagnostics.json) reproduce all nine position-by-arm summaries from the archived revisions. For C263, the placeholder arm at R0 had 2/80 non-correct claims. The ten block rates give 2.50% and an unclipped 95% interval of [−3.16, 8.16]%. The negative lower limit is a property of the t interval. For C426, the strict ID rule rejected 505/1,181 numerically correct claims in the cited arms, or 42.76%. This comprises 445 missing IDs, 57 other-row IDs and three unknown IDs.

For C454, the six development-block differences in points are 50, 62.5, 25, 62.5, 62.5 and 37.5. Their sample SD is 15.8113883. For a 10-point effect with 30 planned paired blocks at two-sided 5%, direct integration gives 91.73283% power. Rounding the SD to 15.81 before integration gives 91.73731%. The paper's reported 91.74% follows from the latter. This pilot comparison is separate from the assumed planning SD and does not affect the primary inference.
