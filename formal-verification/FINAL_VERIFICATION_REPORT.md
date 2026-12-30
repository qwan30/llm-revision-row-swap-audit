# When Similar Results Get Swapped · TMLR v7 verification

**Partial verification.** The prespecified Wave 1 comparison reproduced from archived outputs. Replacing placeholders with stale scores increased non-correct claims from 57/240 to 162/240, a paired difference of **+43.75 percentage points** (95% interval +34.20 to +53.30). The main limitation is interpretation. Fixed-parser outcomes from these four checkpoints cannot establish independent human judgments or general performance.

The latest submission commit is 5dc0aaab001adde99912f2dc8719abfc8bde8c28. [Input hashes](evidence/inputs.json) cover the v7 tree and 606 archive entries. The anonymous PDF has 48 pages. All 37 local TeX files agree with their packaged counterparts after normalizing line endings and legacy paths. The offline [clean-room replay](evidence/cleanroom_replay.json) regenerated 14 products plus the PDF and ZIP byte for byte. [39 tests](evidence/tests.log) passed. These are checks of archived analysis and packaging. The original experiments were not rerun.

## Findings requiring attention

|Priority|Claim|Evidence and consequence|
|---|---|---|
|Major|C015, Appendix D p.23|A displayed decimal followed by an absent decimal fails V0. The existential reading of “any” would accept it. Report the actual universal check.|
|Major|C013, Appendix D p.22|The 66 unseen rows exclude all 80 inspected V3-positive rows. This defeats positivity. Selection can still be independent of outcomes conditional on V3. The stated MAR inference needs revision.|
|Major scope gap|C012, p.23|The affine bounds and 768 endpoint tests support separation. The full deployed classifier, including floating arithmetic, extraction and aggregation, remains unproved. Table 28 A15 precludes lifting the claim to passages.|
|Moderate|C011, pp.1–2|Every unqualified panel/method key has two matches. Adding dataset, test split and metric recovers 60/60.|
|Moderate|C014, Table 26|Row recall is directional. Reversing a one-token and two-token set changes 1 to 1/2.|
|Minor|C367, C368, C381, C404 and C631, Tables 9, 10 and 24|Rounding once changes four confidence limits by 0.01 point and one by 0.1 point. The strict Study 1 check exits 1. The signs and main conclusions are unchanged.|
|Minor|C454, pilot power|The six pilot blocks give 91.73% power at full precision. The displayed SD of 15.81 points gives the published 91.74%. State the input precision.|

[Minimal examples](counterexamples/findings.md) and [proposed corrections](PAPER_CORRECTIONS.md) give the original conditions, competing interpretations and prioritized edits. The original source and raw data remain unchanged. The draft arithmetic error identified by both reviewers was in this audit and was repaired before lock. It does not change the paper's rounded probabilities.

## What passed

The [frozen specification](SPEC_LOCK.json) and [mapping](mapping.txt) bind C001–C008 and C010 to nine proofs. Lean 4.19.0 accepted all nine after a clean build. Six are calculations on given counts. Three are supporting results about conditional thresholds, cancellation and exact decimal logits. The [axiom audit](evidence/audit.log) reports no axioms for the six and only propext and Quot.sound for the three. No original paper proof was verified step by step.

The native Windows environment had no comparator or bwrap on PATH. The fallback used Lean core, a dependency-free Lake manifest, frozen propositions, a separately pinned lock digest and typed audit module. No Mathlib dependency was needed. No paranoid comparator or independent kernel replay is claimed. [Wrong type](evidence/type.log), [changed dependency](evidence/dependency.log) and [sorryAx](evidence/axiom.log) were rejected. Lean accepted the last disposable file with a warning and the axiom filter rejected it. The source hash lock protects against drift within this workflow. Local file permissions are not a privilege boundary.

The [empirical report](EMPIRICAL_REPRODUCIBILITY.md) traces the counts and inference. Study 3C reproduced +15.42 pp [6.78, 24.06]. Rereading added two hits per arm and changed the interval to [7.41, 23.42]. The flagged adverse scenario gave +12.50 pp. Masking reduced SciGen donor recurrence from 53 to 6 of 240. Exact replacement restored 30/30 when target cells and spans were supplied. Hosted evidence remains incomplete at 259/1260.

## Coverage and open work

The [ledger](CLAIM_REGISTRY.md) and [CSV](CLAIM_TRACEABILITY.csv) contain 26 initially scoped obligations, 846 indexed source fragments and one restored denominator row C873. Of the scoped obligations, nine mathematical components passed their frozen types and both reviews. Among the initial 26 obligations, eighteen rows include reproduced empirical checks, with six overlapping arithmetic checks. Two rows have partial empirical evidence. These counts overlap and must not be summed. The 10 supplemental ledger entries C863–C872 were linked after final review and remain open for ledger-level review.

The [coverage map](evidence/coverage.json) records 873 entries. Of these, 94 are layout or heading entries and 779 are substantive or scoped rows. Repeated and compound assertions remain visible. The nine kernel checks and four unresolved interpretation or implementation obligations C012–C015 account for 13 distinct proof-related tasks. Three source repetitions bring the number of unproved rows to seven. None of the paper's original proof arguments received a complete step-by-step certification.

|Dimension|Counts|
|---|---|
|Empirical evidence|467 reproduced, 292 partially reproduced, 5 not testable, 109 not applicable|
|Review|758 open, 12 blocked, 103 closed including 94 markup entries and nine frozen proofs|
|Blocked interpretation and proof|C012–C015, C491, C554 and C653|
|Blocked history and external evidence|C254, C268, C303, C512 and C695|

The [appendix audit](APPENDIX_AUDIT.md) compares 1,164 numeric entries on the first 162 table rows. Of these, 1,160 agree directly. [Reviewer A](reviews/appendix_A.md) confirmed four 0.01-point double-rounding differences. A later check identified a separate 0.1-point rounding difference in Table 24. The [additional findings](SUPPLEMENTAL_FINDINGS.md) cover this and two wording issues. The original reviewer-approved documents are unchanged.

All 960 primary and supplementary prompt and revision hashes checked in the first reconstruction matched. A further 240 TeX extension prompts matched separately. The original and amended analysis comparison, 31 legacy TeX artifacts, 36 paired verifier cells and 2,092 rating receipts also reproduced within their documented scope. The [citation workbook](evidence/citations/citation_crosscheck.xlsx) records a non-blind check of 94 rendered references with 77 machine-readable public records. No fresh blind citation certification is claimed.

[Reviewer B](reviews/appendix_B.md) independently confirmed that V4 and V5-Log agree on all 9,216 released Study 1 targets. The passage decisions differ on 256 of 4,608 revisions. This additional finite replay narrows the unresolved C012 question to general operational equivalence.

Additional offline checks reproduced the ratings, post-freeze decisions, TabFact overlap, TeX contrasts and hosted sensitivity bounds. The schema gate accepted all 60 false ordinal variants. See [appendix evidence](APPENDIX_AUDIT.md) for the counterexample and limits. These additional checks remain open for independent review.

The [figure checks](evidence/figures.json) matched 15 checkpoint estimates, 30 bootstrap endpoints and six SciGen bars in the supplied vector graphics. The [rerun log](evidence/checkpoint.log) records the latest clean Lean build and evidence checks. The [strict comparison](evidence/study1-tables.log) separately records the failed four-endpoint test.

The [recorded graph](dependencies.dot) has 842 edges and no cycles. A distinct paper-wide denominator, complete dependency graph, total mathematical claim count and verified fraction are unknown. No blanket verification of the appendix, baseline selection, related-work assertions or all statistical methods follows. The unresolved classifier bridge and the four wording issues remain separate from the reproduced metrics.

Two independent same-family AI reviewers completed [round A](reviews/reviewer_A_round1.md), [round B](reviews/reviewer_B_round1.md), [cross-review](reviews/cross_review_round2.md) and [final A](reviews/final_review_A.md) and [final B](reviews/final_review_B.md). Their acceptance concerns the nine locked statements. See [repairs](reviews/repair_history.md) and [rerun instructions](README.md).


