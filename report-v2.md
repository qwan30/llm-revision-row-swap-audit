# Review v2 · When Similar Results Get Swapped

16 December 2026 · TMLR double-blind manuscript · Internal editorial review

**Result after revision** · [Anonymous PDF](pilot/study/review-v2/anonymous/revision-study-double-blind.pdf) · [Matching supplement](pilot/study/review-v2/anonymous/reproducibility-double-blind.zip) · [Editable source](pilot/study/review-v2/source/main.tex) · [Overleaf ZIP](pilot/study/review-v2/overleaf-reviewed.zip) · [Change history](pilot/study/review-v2/decision.tsv)

The paired estimate survived review. The main changes concern what the parser detects, which instructions changed across treatments, and what the evidence can establish for individual models. The two effort settings agreed on the six fixed questions and found different problems when asked to review freely. **Use the second session to look for missed evidence. Require a record or counterexample before acting on agreement.** This recommendation concerns the process, and the small comparison does not rank the settings.

## Decision before editing

**Revise the interpretation and keep the primary estimate.** Across four local four-bit checkpoints and 30 paired retrieval blocks, substituting stale scores for placeholders increased non-correct target claims by 43.75 percentage points. The practical question is whether the editor can bind a score to its intended row. A model can reproduce a number that appears in the table and still assign it to the wrong experiment.

The strongest alternative for a known edit is exact replacement. It restored 30/30 planted excerpts with the cell and span supplied. The evidence supports studying *where* revision fails and what is lost when regenerating prose. It leaves automatic localization, naturally occurring errors, large-model transfer and independent human validation of generated passages open.

### Which files were reviewed

- The title-matched brief is [the 9 December critique](<D:/download/deep-research-report (7).md>) (SHA-256 prefix `fc89ec0d40ad`). I used it as a list of questions. A different downloaded report addresses first-return forecasting.
- The [working source](pilot/study/paper_v6/main.tex) and 47-page anonymous PDF match the last 10 pt staging run in the interrupted conversation. The [TMLR template](https://github.com/JmlrOrg/tmlr-style-file/blob/main/main.tex) uses 10 pt and [TMLR requires its formatting](https://www.jmlr.org/tmlr/submissions.html). The older `TMLR-submit-v6` folder contains the reviewed 53-page 11 pt build. Its approval covers only that pair.
- The 47-page [baseline PDF](pilot/study/deliverables_v6/revision-study-double-blind.pdf) has SHA-256 `b3437983600f7c25c3e3ac77ef63c04d332482132504e7dd7a0f8ef3d375825f`. Two supplements accompanied this PDF. Comparing the older and staged 607-member archives first established that only `study/paper_v6/main.tex` changed between those two builds. The newer [local replay](pilot/study/deliverables_v6/cleanroom_replay.json) binds the same PDF to a 594-member ZIP, SHA-256 `21d831d12f7317ec6e99a16d1d89d51a87d33cfaf154cd8c41a55ce87d36ec2c`. I used that 594-member pair as the editing baseline. The [analysis receipt](pilot/study/review-v2/checks/analysis_receipt_v6.json) has SHA-256 `96ea6c3f2aae68292e6360da5bcef085fb0eb1feb848af6b8e287f482904003b`. Rechecking all eight sections reproduced that digest.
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

Two fresh Codex reviewers received the identical prompt, in the same order, with the anonymous 53-page pair and its extracted evidence. One used medium and one high. The review instructions excluded earlier verdicts and the other review. I checked the relevant passages against the 47-page version. I use the same evidence key for both. S means supported and C means contradicted as worded. Unknown was allowed.

| Probe | Medium | High | Check against the archive |
|---|---|---|---|
| A. Wave 1 estimates +43.75 points across 30 paired blocks | S | S | (162 − 57) / 240. Each block supplies eight claims per arm. |
| B. Study 3C isolates generic presence of any distractor number | C | C | Both arms contain numbers. The intervention replaces one pair. |
| C. Masking beats regeneration on target recovery | C | C | 220 vs 221 out of 240, difference −0.42 points, CI [−5.39, +4.56]. Neither superiority nor equivalence follows. |
| D. One output value can credit multiple source occurrences | S | S | The background audit checks membership in a set. SG04 and SG22 provide examples. |
| E. Hosted blanks always increase the signed contrast | C | C | One blank in the subtracted Wave 1 arm contributes −2/60 to the observed difference. |
| F. Generated-revision verifier rankings have independent human validation | C | C | Six grading sheets are unfilled. TabFact labels concern a separate task. |

Agreement on 6/6 prompted decisions coexisted with different open-ended findings. Medium singled out Table 3's units and weighting. High singled out the Phi count and the scope of “comparator”. Both flagged the signed-bias wording. Keep the findings that survive checking from either session.

**Repeat on the final 47-page pair.** Two more fresh Astra 6.3 sessions, one per effort setting, received only the final anonymous files and the prompts in reverse order (F through A). Both returned C, C, S, C, C, S in that order. Neither found a material error in the paper's treatment of the six issues. A contradicted probe here is an intentionally overbroad test statement. It is not a count of errors in the manuscript.

This is one observation per effort setting per version. Draft and question order changed together. The reviewers shared a model and a selected question set. This comparison cannot estimate an effort effect, attribute past regressions to self-preference or isolate order bias. For a separate bias study, hold the draft fixed, assign authorship labels and order at random across repeated sessions, and use a withheld expert key. Track false endorsements and false alarms separately at each effort setting.

## Findings to resolve

| Priority | Location and evidence | Required revision or decision |
|---|---|---|
| Major | Appendix F, [hosted results](pilot/study/tmlr_upgrade/frontier_v2/openrouter_heldout/results.json). Only 259/1,260 responses returned. The one complete configuration had 27 capped and 23 blank responses. | Replace directional bias labels with actual arm counts and signed bounds. Separate blank from interrupted, and sensitivity bounds from tests of observed outputs. |
| Major | Appendix F, [M4](pilot/study/tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json). “Remained” obscures 26 → 18 in the original arm. The replacement arm fell from 14 to 1. | Report both changes and the uncertainty of their difference. Keep the cap and manifest caveats. |
| Major | §4.2 and Appendix F, [protocol](pilot/study/review-v2/checks/protocol.md) and [results](pilot/study/tmlr_upgrade/study3c/result.json). Two secondary endpoints are absent. The protocol already specified exact stale values anywhere. | Give all three secondary outcomes. Separate post-hoc spillover, show the weaker other-panel evidence, and distinguish the pooled result from individual models after Holm adjustment. |
| Major | §4.3, Table 3, discussion, [numeric scorer](pilot/study/tmlr_upgrade/external_prose/scorer.py). Values can occur in the wrong context. The table reports percentages. | Name the unit for every column, distinguish 23 eligible articles from 256 opportunities, and make the direct and regeneration comparisons visible together. Include identifier and iteration numbers in the description of background values. |
| Editorial | Abstract and introduction | Lead with the causal comparison that was actually run. Name the direction of the row substitution and the practical trade-off. Preserve the lookup baseline. |

### Reassessment of the earlier critique

The existing 3C archive matches row ranking and target-relative side on 30/30 blocks. Neither pair in the manipulated row has a tie. The maximum mean-gap difference is 0.019. This addresses the earlier unmatched-row objection for this substitution only. The expert-only SciGen plan diverged from the realized 8 expert and 22 medium excerpts. Retain the deviation explicitly. The rule also masks 22/64 background occurrences. A model trained to find the spans would require a separate test.

The latest Related Work already contrasts [Yang et al.](https://aclanthology.org/2026.acl-long.762/), [Zou et al.](https://aclanthology.org/2026.emnlp-main.1876/) and [SciClaimEval](https://aclanthology.org/2026.lrec-1.864/). Keep the narrow claim about prefilled values under fixed evidence. The old request to remove quantization from the abstract is already satisfied. Do not count either as a new fix. The human annotation and complete modern-model replication requests remain open research questions. They matter for stronger claims. No reviewer vote can supply those observations.

## Reusable review → edit → review loop

1. Freeze the candidate PDF, ZIP, source and receipt hashes. Record the study unit, endpoint, comparator, direction, strongest baseline and null of zero paired change. Keep raw evidence read-only.
2. Give each fresh reviewer only the anonymous candidate and evidence. Ask “Which statements can you verify or falsify? Give the location, denominator, counterexample and smallest defensible correction. Mark anything else unknown.” Use the same instructions for both effort settings when comparing them. Hide scores, prior findings and edit history.
3. For each issue log the source, severity, check and decision. Check the scorer and a concrete record before editing. If a concern requires missing data, narrow the claim or leave it open. Never fill a human sheet with AI labels.
4. Make one coherent revision, compile both versions, rerun numeric checks, compare the supplement to the baseline and inspect the rendered pages. Discard a regression and preserve the last verified pair.
5. Review the new pair in fresh context. Repeat when a material issue is supported. Stop editing once all resolvable material issues are closed and the independent checks hold. If the same issue survives two rounds, test the underlying assumption or checker before another rewrite. After four rounds, return the best verified draft and list outstanding evidence separately. Any failed or missing check remains visible. Keep release approval separate from editorial completion.

## What changed after each review

| Round | Evidence checked | Decision |
|---|---|---|
| 1 | The two effort settings flagged different wording hazards. The Study 3C protocol also listed outcomes missing from the draft. | Added all three secondary outcomes. Replaced “remained” with the Phi counts in both conditions, reported their imprecise interaction and corrected how blank outputs affect signed contrasts. Clarified the percentage columns in Table 3. |
| 2 | A fresh read found discrepancies between what the text implied and what the parser, prompts and request ledger actually establish. | Changed the abstract and §§3–5, distinguished the planned exact-replacement idea from its later implementation, and labeled planned and observed hosted coverage separately. |
| 3 | A fraction in Appendix D was read as a section heading. Recomputing the two cutoffs confirmed the original numerical meaning. | Spelled out the counts. The original page-limit rule passed unchanged. |
| 4 | Another reviewer queried the scope of the no-tie statement. Checking every Study 3C block found 276 tied rows elsewhere. | Restricted the statement to the manipulated pair. A final fresh Codex review found no material discrepancy in the sections it checked. |

### Evidence that changed the interpretation

- **Values and assignments differ.** In Wave 1 the 134 matching donor values include 121 swaps and 13 ambiguous labels. In Study 3C, the G01 Mistral revision describes BM25 at 0.496 improving to 0.590 with RM3. The parser places both values under BM25 and leaves RM3 unresolved. The revised text attributes the 70/240 and 33/240 counts to this parser. [Study 3C scorer](pilot/study/tmlr_upgrade/study3c/scorer.py) and [Mistral records](pilot/study/tmlr_upgrade/study3c/outputs_mistral-7b.json)
- **The 3C measures have different denominators.** With the original row versus the replacement, the correct value alone appeared in 152/240 versus 188/240 target slots. Other-panel mentions occurred in 12/120 versus 6/120 passages. The latter paired interval just excludes zero, yet the exact two-sided sign-flip test gives 0.0703. All four local four-bit estimates for stale assignment were positive. Their individual Holm-adjusted p values range from 0.125 to 0.375. [Per-model results](pilot/study/tmlr_upgrade/frontier_v2/frontier_aggregate_v6.json)
- **The SciGen prompts differ.** The [prompt builder](pilot/study/tmlr_upgrade/external_prose/experiment.py) asks for replacement of outdated scores, filling named placeholders or a new short summary. The 53/240 versus 6/240 donor recurrence comparison therefore describes the two workflows together with their instructions. The 76.56-point background gap weights occurrences. The 73.42-point gap weights 23 articles equally. Neither measures whether every number still refers to the right entity.
- **Hosted evidence is incomplete.** Only one configuration returned 180/180 responses. The complete configuration's Wave 1 contrast was −1.67 points. Allowing missing outcomes on interrupted or blank responses gives [−18.3, +15.0]. All three bounds include both signs. [Hosted scoring rules](pilot/study/tmlr_upgrade/frontier_v2/openrouter_results.py)
- **The appendix threshold check uses 192 passages.** At 0.234 the false-accept count is 13/78. At 0.229 it is 14/78. False rejections remain 21/114. The [earlier checker message](pilot/study/review-v2/checks/round1-release.log) came from the broken-up denominator on page 24. The main discussion ends on page 5.

## Verification record

**Editorial verdict** · The revised claims are supported within the stated scope. The anonymous pair is in [one folder](pilot/study/review-v2/anonymous). The [identified preprint](pilot/study/review-v2/preprint/revision-study-preprint.pdf) and its [source](pilot/study/review-v2/preprint/main.tex) are separate. The original working files and earlier submission pair remain available for comparison. The [source diff](pilot/study/review-v2/manuscript.diff) applies to the baseline supplement's study tree.

| Check | Result and evidence |
|---|---|
| Fresh review | A fresh Codex session reviewed the final hashes below. It rescored both Study 3 waves, Study 3C and SciGen and checked the abstract, §§3–5, Appendix D Table 22 and selected Appendix F claims. It distinguished the 30 untied manipulated pairs from the separate TeX experiment with 25 replacement ties. This was a same-family, provisional review. |
| Evidence and release contents | All 162 bound evidence files matched. The [archive comparison](pilot/study/review-v2/checks/pair-integrity.json) found the same 594 entries. Only `study/paper_v6/main.tex` and `study/paper_v6/upgrade_findings.tex` changed. No new study generations or human labels were added. |
| Replay | A [clean extraction and rebuild](pilot/study/review-v2/checks/cleanroom_replay.json) matched all 14 regenerated analysis and presentation files and reproduced the final PDF and ZIP byte for byte. |
| Anonymous release | [Strict release verification](pilot/study/review-v2/checks/release.log) passed for the final PDF and ZIP with the strict blind manifest and URL checks enabled. The [manifest](pilot/study/review-v2/checks/release_manifest_v6.json) uses paths relative to the extracted study. This check covers the delivered pair. A separate scan of all Git-tracked working files was interrupted and has no verdict. |
| PDF and source | Both versions have 47 pages. All pages were rendered and checked for empty pages, text outside the page and invalid internal page numbers. [Selected pages](pilot/study/review-v2/checks/render.png) were inspected visually. The [standalone source build](pilot/study/review-v2/checks/overleaf.json) matched the anonymous PDF byte for byte with no undefined references or overfull horizontal boxes. The minimum rendered font measured 7.81 pt. |
| Regression checks | [16 tests](pilot/study/review-v2/checks/regression.log) covered rendering, packaging, mechanistic results and analysis synchronization. The [anonymous](pilot/study/review-v2/checks/paper_v6.log) and [preprint](pilot/study/review-v2/checks/paper_v6_preprint.log) checks also rejected altered counts, reversed comparisons and sign errors in memory. |
| References | The unchanged bibliography has 94 adjudicated entries, 86 core matches and 8 qualified matches. The packaging check verifies the digest and key coverage. This round revisited the three close comparators above. It did not repeat full bibliographic field extraction for all entries. |

The anonymous PDF SHA-256 is `36139c1e871762f3577ccaead1cbdde2255e63e6782542bedf189b4d43283025`. The paired ZIP SHA-256 is `6e32ae6306b09d6c1d268d219f7c6a902c67f16d784de830e74f477ea5e6b424`.

**Review boundary** · The user selected Codex and local checks only. The cross-vendor audit in the standard `wf-research` release process was therefore omitted. No prior approval is carried over, no submission was made and no other vendor received the manuscript. Independent human judgments of the generated revisions and complete hosted responses remain unavailable. Do not claim human validation or general transfer from this review.

### Repeating the checks on a later draft

Use [the checker](pilot/study/review-v2/check_claims.py) from an extracted supplement's `study` directory. It verifies this study's fixed receipt and selected numerical claims in a supplied PDF. For a revised PDF with the same evidence, change the last argument. For a new experiment, establish the new evidence and human-readable expectations before changing any checks. A changed section heading can require a manual review of how the checker locates text.

The [standalone source](pilot/study/review-v2/source/main.tex) stores inherited material in `legacy_paper/`. The supplement keeps the replay layout with `../paper/` instead. When preparing a later revision, edit the supplement's `study/paper_v6/main.tex` and `study/paper_v6/upgrade_findings.tex` first. Regenerate the standalone ZIP with the [existing builder](pilot/study/build_overleaf_v6.py) and check both outputs. Use the anonymous pair alone for a blind review. The preprint and this internal report contain identifying details.

From this workspace, the following PowerShell commands reproduce the focused check using a fresh temporary folder. The full replay instructions are in the supplement's README. Rebuild the paired ZIP whenever manuscript sources change.

```powershell
$review = (Resolve-Path 'pilot/study/review-v2').Path
$python = (Resolve-Path 'paper-orchestra/.venv/Scripts/python.exe').Path
$work = Join-Path $env:TEMP ("paper-review-" + [guid]::NewGuid())
Expand-Archive -LiteralPath "$review/anonymous/reproducibility-double-blind.zip" -DestinationPath $work
Push-Location "$work/study"
try {
    & $python "$review/check_claims.py" "$review/anonymous/revision-study-double-blind.pdf"
    if ($LASTEXITCODE) { throw 'Check the evidence and revised PDF before proceeding.' }
} finally {
    Pop-Location
}
```
