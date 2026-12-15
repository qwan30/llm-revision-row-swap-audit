# Scientific validation and submission decision

**Ưu tiên ARR tháng 1/2027 hướng ACL 2027, với Findings là kỳ vọng thực tế.** Bằng chứng vững nhất là tác động của việc để lại số cũ trong bản nháp trên bốn mô hình nhỏ đã thử. Kết quả mới cho thấy số cũ có thể xuất hiện trong một câu hoàn toàn đúng về panel khác. Độ chính xác ngữ nghĩa trên đoạn IR vẫn chưa được người chấm độc lập xác nhận. Tác giả có thể nộp một bài về chẩn đoán lỗi và giới hạn của phép đo sau khi đồng ý với các giới hạn này.

| Work | Before validation | Independently checked or newly executed | Remaining dependency and consequence |
|---|---|---|---|
| Controlled editing | Frozen Studies 1–3 and 3B, model outputs, receipts | Replay of released data and fresh block analysis | Population limited to sampled schemas and four local checkpoints |
| Baselines | Frozen neural and schema decisions | New prompt-only lookup/copy controls, matched evaluation | Comparisons to unrelated published metrics are contextual |
| Annotation | Two AI rating sheets for 144 IR passages | Disagreements and construction controls examined | Zero human returns. Semantic correctness on these edits remains unvalidated |
| External evidence | No human-validated IR reference | New local inference on 48 public human-labeled TabFact tables | A verifier probe in a different task cannot validate editing transfer |
| Manuscript | Frozen double-blind and public packages | Separate revision, both PDFs rebuilt, both release gates passed | Author must approve publication, attributions, forms and service arrangements |
| Scale | Four Q4 editors | 120 hosted prompts prepared; scorer checked using archived local outputs | Owner has not authorized external transfer or expenditure. No frontier result |

## Contribution, literature and novelty

The contribution is a matched test of how an English IR results editor behaves when given a stale numerical draft or a placeholder under the same log. A second test changes two distractor cells at fixed draft and target. The released fixtures allow independent localization of numerical errors. These tests provide a narrower, more defensible contribution than general semantic verification or a psychological account of anchoring.

The search log records 72 candidate searches and receipts for 17 primary PDFs. Alfaqeeh and colleagues observed numerical misattribution in AI-generated papers. Their Table 4 reports 47 wrong-source and six not-found claims, 89% wrong-source among those 53 unsupported claims and 81% after population weighting. Yang and colleagues report 78.2% average DRE detection F1 for a 4B critic. Quantitative anchoring, edit propagation and automatic scientific revision assessment were already studied. The claim to priority is limited to the specific intervention examined in the searched literature. See [literature review](../03_literature_novelty/LITERATURE_REVIEW.md), [primary receipts](../03_literature_novelty/primary_source_receipts.json) and [field-level citation checks](../03_literature_novelty/citation_verification.csv).

## External comparisons and new evaluations

FRUIT's EDIT5 and oracle-control models score 39.6 and 50.2 on UpdateROUGE-L. TabFaith correlates with human judgments at .94 and .88 on two datasets. CAVE moves GPT-4o ToTTo STAF from .649 to .793. MiniCheck-FT5 reports 74.7 macro balanced accuracy on LLM-AggreFact. None measures the probability of stale values reappearing in these matched IR edits. A direct performance ranking across the papers would be misleading. [Source cells and experimental conditions](../04_external_benchmark/published_results.csv)

On the same Study 3B prompts, deterministic lookup reproduced zero stale values out of 60 opportunities in either arm, while verbatim copying reproduced 60/60 in both. Across the four archived editors, present-minus-absent differences ranged from +21.67 to +53.33 points. The results concern numerical recurrence. They do not compare prose quality. [Matched results](../04_external_benchmark/unified_evaluation_results.csv)

Bespoke-MiniCheck-7B received one hash-sampled public test statement for each of 48 distinct TabFact tables. The prespecified transferred threshold .631 yielded 37/48 correct (77.08%, Wilson 95% interval 63.46–86.69%). It rejected all 26 false claims and 11 of 22 true claims. At .5 it accepted two false and rejected eight true statements. No downstream threshold selection was used for the primary estimate. The public labels pertain only to TabFact. [Transfer results](../04_external_benchmark/cross_dataset/tabfact_results.json)

## Statistical and methodological audit

In Wave 1, the frozen scorer found 162/240 non-correct target claims with stale values and 57/240 with placeholders. The paired difference is +43.75 points, t interval across 30 blocks [34.20, 53.30]. Counting ambiguous claims as correct gives +42.50. At passage level the counts are 91/120 and 39/120. The four checkpoints are fixed and the two slots per passage are correlated. The 240 opportunities are not independent replicates. Wave 2 changes wave and seed characteristics together. [Block reanalysis](../05_statistical_audit/robustness_analysis.csv)

In 30 separate TeX blocks, the literal endpoint yielded 136/240 versus 46/240 (+37.50, [27.62, 47.38]). Under a single unblinded post-hoc AI reading requiring explicit association with both target and method, the counts were 90/240 and 43/240 (+19.58, [10.19, 28.97]). Forty-two present-arm occurrences explicitly described a different panel. Twenty-five replacement rows had tied method scores versus zero original rows; the relative order including ties changed in 29/30. The Mistral exploratory target-specific difference even changes sign. A causal interpretation must specify the actual two-cell intervention and the selected endpoint. [Attribution ledger](../05_statistical_audit/study3b_attribution_ledger.csv) · [Methodology](../05_statistical_audit/METHODOLOGY_AUDIT.md)

## Annotation, verifier reliability and generalization

Two separate same-family AI sessions agreed on all 144 factual and strict labels and 131 directional labels (direction κ=.445). For all 13 disagreements one session accepted the relation and the other rejected it. AI adjudication rejected all 13. Every affected passage had already failed the passage-level endpoint. Agreement is therefore compatible with shared blind spots. The historical ledger cannot establish independent human validation. [Annotation evidence](../06_evaluation_validation/AI_ANNOTATION_AUDIT.md)

On the original AI-assisted reference, structural, structural-plus-scoped and structural-plus-Bespoke gates accepted 0/206 flawed passages. The same systems rejected 1, 3 and 5 of 154 reference-valid passages. A one-sided zero-event bound at the independent-passage level is about 1.77%; treating any event in a block as the outcome gives about 11.57% across 30 blocks, for a different estimand. In a new controlled challenge the structural checker accepted all 60 false anaphoric comparisons. These examples establish a failure mode and cannot estimate natural prevalence. [Matched gates](../04_external_benchmark/matched_verifiers.csv) · [Constructed cases](../06_evaluation_validation/independent_metamorphic_probes.csv)

The four editors are 3.8B–8B quantized checkpoints. No evidence here separates scale, architecture or quantization. No hosted model was executed. The offline scorer consumed 120 archived Qwen responses with identical prompt digests and reproduced +51.67 in Wave 1 and +53.33 in Study 3B for that checkpoint. External API spend was $0. [Hosted protocol](../07_generalization/frontier_model_experiment_protocol.md) · [Offline control](../07_generalization/offline_scorer_check.json)

## Review, disagreements and manuscript changes

Both original paper-only internal AI readers recommended Findings, each scoring overall 3/5 with confidence 4/5. Both identified scope issues. The methods reader prioritized attribution and the distinction between nominal and adjusted tests. The NLP reader emphasized limited transfer of the verifier. Neither identified the author. The host supplied a project synopsis, which limits procedural blinding. The adversarial report's strongest rejection arguments were that lookup already solves the numeric task, the verifier shares assumptions with its labels, and literal recurrence can be correct prose. The first two limit the contribution and the third materially changed its interpretation. Extra specialist sessions that exhausted their quota supplied no independent clearance. [Meta-review](../11_meta_review/META_REVIEW.md) · [Adversarial report](../10_adversarial_review/ADVERSARIAL_REVIEW.md)

Seven of twelve registered issues have revisions supported by evidence. Four are disclosed limitations and the final administrative issue belongs to the author. The abstract, appendix, related work, compute statement and nominal-test wording were revised. A fresh local cross-family AI session inspected both the revised PDF extracts and a numerical archive extract. Each of its 48 comments has an editorial disposition. Its fragmentary fault-finding format produces false positives and supplies no independent human endorsement. [Issue registry](../12_issue_registry/issue_registry.csv) · [Manuscript changes](../13_manuscript_revision/MANUSCRIPT_CHANGELOG.md) · [Fresh review](../14_fresh_review/FINAL_REVIEW.md)

## Reproducibility and release

Original hashes remained intact. Both revised PDFs rebuilt byte-for-byte from their source ZIPs. The anonymous reproducibility ZIP completed 31 offline invocations with 95 passing tests and two skips. Three regenerated figure rasters, 35 generated TeX files and seven supplementary outputs matched. Both tracks have eight content pages and 26 pages overall. Only the blind PDF and anonymous supplement belong in the review submission. [Clean release replay](../15_reproducibility/FINAL_REPRODUCIBILITY_REPORT.md)

## Final gates

| Gate | Status | Evidence |
|---|---|---|
| G1 | PASS | Six frozen original hashes still match. Reanalysis from raw outputs reproduced the primary effects. |
| G2 | CONDITIONAL_PASS | Valid for the specified contrasts and block population. Attribution coding is exploratory, and substitution changes score ordering. |
| G3 | CONDITIONAL_PASS | 17 primary-source PDFs retrieved. Paired interventions distinguish the work, but search cannot establish historical priority. |
| G4 | PASS | Eight published result entries, paired controls, matched verifier decisions and a separate public-label transfer. No common leaderboard is claimed. |
| G5 | CONDITIONAL_PASS | Known-truth counterexamples and objective token outcomes verified. IR semantic quality has zero human returns. |
| G6 | CONDITIONAL_PASS | Four local Q4 editors only. A prepared hosted-model protocol has zero hosted results. |
| G7 | PASS | 31 offline invocations, 35 generated TeX matches, three replicated figure rasters, seven exact supplementary matches and two byte-identical PDF rebuilds. |
| G8 | CONDITIONAL_PASS | Anonymous package checks and official requirements verified. Human authorship, COI, service contributor, checklist and submission await the owner. |

## Venue decision and owner actions

**CONDITIONALLY_READY_WITH_DOCUMENTED_LIMITATIONS.** The original question, measure and reader community fit empirical NLP. A bounded Findings paper is a realistic target. Main is more ambitious given one fresh TeX setting, four small models and unvalidated passage semantics. TMLR's evidence and audience requirements still apply to those same claims. There is no calibrated acceptance probability for either venue. The direct recommendation is ARR January toward ACL 2027. ACL automatically considers committed papers for Findings if Main declines them. [ACL 2027 call](https://2027.aclweb.org/calls/main/) · [TMLR criteria](https://jmlr.org/tmlr/acceptance-criteria.html)

Administrative readiness is **pending human action**. The human author must read and approve the PDF, verify authorship/AI disclosures, author profiles, ORCIDs, conflicts and the responsible NLP form, and confirm qualified service or the lottery route. No submission or commitment receipt exists. The prior plan targets an evidence freeze on December 20 and internal submission from December 29 to January 3. Official deadline is January 4, 2027 at 23:59 AoE, January 5 at 18:59 in Vietnam. [Author handoff](../16_submission_readiness/AUTHOR_ACTIONS_REQUIRED.md) · [Checklist](../16_submission_readiness/ARR_SUBMISSION_CHECKLIST.md)

## Release files and SHA-256

- [revision-study-double-blind.pdf](../13_manuscript_revision/study/deliverables/revision-study-double-blind.pdf) — `4f6f1dacf179de1f76aaf932cfa58e993e1f1fb3963fdb793a96f717c75eff75`
- [revision-study.pdf](../13_manuscript_revision/study/deliverables/revision-study.pdf) — `3008d7a112915ce31bba057e917322942b61a82f6b550656e59490072df2cb4c`
- [reproducibility-double-blind.zip](../13_manuscript_revision/study/deliverables/reproducibility-double-blind.zip) — `2a9886af578fb4b732a175453d11a6a2c7f868717b8150206f966683906cfffa`
- [reproducibility.zip](../13_manuscript_revision/study/deliverables/reproducibility.zip) — `e50cb3ca5eef7943afbedeca8c66d2859b47597fb86b761ea821c451788c6d62`
- [overleaf-source-double-blind.zip](../13_manuscript_revision/study/deliverables/overleaf-source-double-blind.zip) — `331d2aa4731297d02875884be30273423e45fe8ae0c960b5b2bcd752efa000ea`
- [overleaf-source.zip](../13_manuscript_revision/study/deliverables/overleaf-source.zip) — `caaadd2100ab7e44d3559b4457b06536ce0824ed65fa53b78e15f787e91f9eec`

### Independent checks following code review

Four shipped extension inputs were initially compared as copies. A separate reconstruction from the extracted ZIP with those inputs removed reproduced all four exactly. The frontier protocol now binds the cases and local scoring code and reports both arm means; it was checked against local archived Qwen outputs. [Extension reconstruction](../15_reproducibility/extension_rebuild.json) · [Scorer control](../07_generalization/offline_scorer_check.json)
