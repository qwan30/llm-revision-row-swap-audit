# Review v2 · When Similar Results Get Swapped

16 December 2026 · TMLR double-blind manuscript · Internal editorial review

## Decision before editing

**Revise the interpretation and keep the primary estimate.** Across four local four-bit checkpoints and 30 paired retrieval blocks, substituting stale scores for placeholders increased non-correct target claims by 43.75 percentage points. The practical question is whether the editor can bind a score to its intended row. A model can reproduce a number that appears in the table and still assign it to the wrong experiment.

The strongest alternative for a known edit is exact replacement. It restored 30/30 planted excerpts with the cell and span supplied. The evidence supports studying *where* revision fails and what is lost when regenerating prose. It leaves automatic localization, naturally occurring errors, large-model transfer and independent human validation of generated passages open.

### Which files were reviewed

- The title-matched brief is [the 9 December critique](<D:/download/deep-research-report (7).md>) (SHA-256 prefix `fc89ec0d40ad`). I used it as a list of questions. A different downloaded report addresses first-return forecasting.
- The [working source](pilot/study/paper_v6/main.tex) and 47-page anonymous PDF match the last 10 pt staging run in the interrupted conversation. The [TMLR template](https://github.com/JmlrOrg/tmlr-style-file/blob/main/main.tex) uses 10 pt and [TMLR requires its formatting](https://www.jmlr.org/tmlr/submissions.html). The older `TMLR-submit-v6` folder contains the reviewed 53-page 11 pt build. Its approval covers only that pair.
- Baseline PDF SHA-256 is `b3437983600f7c25c3e3ac77ef63c04d332482132504e7dd7a0f8ef3d375825f`. I used the matching replayed supplement `00ea8949eed7bc2732eeaf69dcf18d4bbd03403883f8092303206ca2d3717f08` from the prior staging directory. The loose 594-member ZIP beside the working PDF differs. Comparing the two replayed 607-member archives found one changed file, `study/paper_v6/main.tex`. Both bind the same [analysis receipt](pilot/study/evidence/analysis_receipt_v6.json), `96ea6c3f2aae68292e6360da5bcef085fb0eb1feb848af6b8e287f482904003b`. Rechecking all eight sections reproduced that digest.
- The [TMLR criteria](https://www.jmlr.org/tmlr/editorial-policies.html) ask how well the evidence supports the claims and what readers can learn. Format, evidence and reviewer independence get separate decisions below. The project sets a 12-page main-body check and 7 pt minimum rendered font.

## Same-model review risks and controls

[OpenAI's reasoning guide](https://developers.openai.com/api/docs/guides/reasoning) describes medium and high as settings on the same model. The [Astra 6.3 alignment assessment](https://deploymentsafety.openai.com/gpt-6-3-astra/alignment) discusses behavior under evaluation. Neither supplies a medium-to-high error rate for scientific peer review. A [recent judge-design preprint](https://arxiv.org/abs/2610.05094) found little effect of effort in its own tasks. A paper-specific comparison must hold evidence and questions fixed.

| Search terms and evidence | What to watch for | Rule applied here |
|---|---|---|
| [Self-preference, familiarity bias](https://arxiv.org/abs/2410.21819), [authorship labels](https://aclanthology.org/2026.findings-emnlp.1571/) | Fluent prose or an attribution label may influence a judge. Effects vary by task. | Hide authors, prior scores and the editor's rationale. Ask for a counterexample and a source location. |
| [Correlated errors, algorithmic monoculture](https://arxiv.org/abs/2506.07962) | Two sessions can repeat a false claim. | Count shared evidence once. Recompute from records. Treat unresolved factual disagreements as open. |
| [Sycophancy, confirmation bias](https://openreview.net/forum?id=tvhaxkMKAn) | A previous GO or a request for a harsh review can steer criticism. | Give neutral claims, include true and false controls, allow unknown. Reject a correction if the current artifact already addresses it. |
| [Position bias, verbosity bias](https://arxiv.org/abs/2306.05685) | The longer or later draft wins because of presentation. | Evaluate each claim against one fixed reference. For a pairwise tie-break, swap order and withhold a decision if the preference flips. |
| [Intrinsic self-correction](https://arxiv.org/abs/2310.01798) and iterative drift | Extra editing can replace a precise endpoint with a broader claim. | Rerun the original checks after each edit. Retain a change only when the issue is resolved without altering the evidence. |
| [Evaluation awareness](https://deploymentsafety.openai.com/gpt-6-3-astra/alignment) | A reviewer can satisfy a visible rubric while missing an unprompted issue. | Combine fixed probes with an open search for errors and a fresh review without the defect list. |

**Words to inspect in context.** “Independent”, “human gold”, “confirmed” and “validated” require provenance. “All”, “always”, “robust”, “generalizes” and “frontier” require coverage. “Isolates”, “causes” and “mechanism” require a design that rules out competing changes. “Outperforms”, “equivalent”, “remained”, “upward” and “downward” require a named comparator, direction and uncertainty. “Preserves”, “correct”, “tokens” and “recovered” require the scorer definition. A word triggers inspection, never automatic deletion. For example, retaining “prespecified” for Wave 1 is justified.

### Matched Astra 6.3 diagnostic

Two fresh Codex reviewers received the identical prompt, in the same order, with the anonymous 53-page pair and its extracted evidence. One used medium and one high. Neither received earlier verdicts or the other review. I checked the relevant passages against the 47-page version. I use the same evidence key for both. S means supported and C means contradicted as worded. Unknown was allowed.

| Probe | Medium | High | Check against the archive |
|---|---|---|---|
| A. Wave 1 estimates +43.75 points across 30 paired blocks | S | S | (162 − 57) / 240. Each block supplies eight claims per arm. |
| B. Study 3C isolates generic presence of any distractor number | C | C | Both arms contain numbers. The intervention replaces one pair. |
| C. Masking beats regeneration on target recovery | C | C | 220 vs 221 out of 240, difference −0.42 points, CI [−5.39, +4.56]. Neither superiority nor equivalence follows. |
| D. One output value can credit multiple source occurrences | S | S | The background audit checks membership in a set. SG04 and SG22 provide examples. |
| E. Hosted blanks always increase the signed contrast | C | C | One blank in the subtracted Wave 1 arm contributes −2/60 to the observed difference. |
| F. Generated-revision verifier rankings have independent human validation | C | C | Six grading sheets are unfilled. TabFact labels concern a separate task. |

Agreement on 6/6 prompted decisions coexisted with different open-ended findings. Medium singled out Table 3's units and weighting. High singled out the Phi count and the scope of “comparator”. Both flagged the signed-bias wording. One run per setting, six selected questions, and no randomized authorship or order intervention cannot establish self-preference, a causal effort effect, or the cause of previous regressions. Keep the findings that survive checking from either session.

## Findings to resolve

| Priority | Location and evidence | Required revision or decision |
|---|---|---|
| Major | Appendix F, [hosted results](pilot/study/tmlr_upgrade/frontier_v2/openrouter_heldout/results.json). Only 259/1,260 responses returned. The one complete configuration had 27 capped and 23 blank responses. | Replace directional bias labels with actual arm counts and signed bounds. Separate blank from interrupted, and sensitivity bounds from tests of observed outputs. |
| Major | Appendix F, [M4](pilot/study/tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json). “Remained” obscures 26 → 18 in the original arm. The replacement arm fell from 14 to 1. | Report both changes and the uncertainty of their difference. Keep the cap and manifest caveats. |
| Major | §4.2 and Appendix F, [protocol](pilot/study/tmlr_upgrade/study3c/protocol.md) and [results](pilot/study/tmlr_upgrade/study3c/result.json). Two secondary endpoints are absent. The protocol already specified exact stale values anywhere. | Give all three secondary outcomes. Separate post-hoc spillover, show the weaker other-panel evidence, and distinguish the pooled result from individual models after Holm adjustment. |
| Major | §4.3, Table 3, discussion, [numeric scorer](pilot/study/tmlr_upgrade/external_prose/scorer.py). Values can occur in the wrong context. The table reports percentages. | Name the unit for every column, distinguish 23 eligible articles from 256 opportunities, and make the direct and regeneration comparisons visible together. Include identifier and iteration numbers in the description of background values. |
| Editorial | Abstract and introduction | Lead with the causal comparison that was actually run. Name the direction of the row substitution and the practical trade-off. Preserve the lookup baseline. |

### Reassessment of the earlier critique

The existing 3C archive already matches row ranking and target-relative side on 30/30 blocks, has zero within-row ties and a maximum mean-gap difference of 0.019. This addresses the earlier unmatched-row objection for this substitution only. The expert-only SciGen plan diverged from the realized 8 expert and 22 medium excerpts. Retain the deviation explicitly. The rule also masks 22/64 background occurrences. A model trained to find the spans would require a separate test.

The latest Related Work already contrasts [Yang et al.](https://aclanthology.org/2026.acl-long.762/), [Zou et al.](https://aclanthology.org/2026.emnlp-main.1876/) and [SciClaimEval](https://aclanthology.org/2026.lrec-1.864/). Keep the narrow claim about prefilled values under fixed evidence. The old request to remove quantization from the abstract is already satisfied. Do not count either as a new fix. The human annotation and complete modern-model replication requests remain open research questions. They matter for stronger claims. No reviewer vote can supply those observations.

## Reusable review → edit → review loop

1. Freeze the candidate PDF, ZIP, source and receipt hashes. Record the study unit, endpoint, comparator, direction, strongest baseline and null of zero paired change. Keep raw evidence read-only.
2. Give each fresh reviewer only the anonymous candidate and evidence. Ask “Which statements can you verify or falsify? Give the location, denominator, counterexample and smallest defensible correction. Mark anything else unknown.” Use the same instructions for both effort settings when comparing them. Hide scores, prior findings and edit history.
3. For each issue log the source, severity, check and decision. Check the scorer and a concrete record before editing. If a concern requires missing data, narrow the claim or leave it open. Never fill a human sheet with AI labels.
4. Make one coherent revision, compile both versions, rerun numeric checks, compare the supplement to the baseline and inspect the rendered pages. Discard a regression and preserve the last verified pair.
5. Review the new pair in fresh context. Repeat when a material issue is supported. Stop editing once all resolvable material issues are closed and the independent checks hold. After four rounds or two rounds with the same unresolved cause, return the best verified draft and list outstanding evidence separately. Any failed or missing check remains visible. Keep release approval separate from editorial completion.
