# Experiment audit

Date: 2026-11-21 (Asia/Saigon). Reviewer: fresh native Codex subagent `/root/audit_finish`, separate from the executor. The exact runtime model identifier is not exposed to this reviewer. `review_independence: same-family`; `acceptance_status: provisional`. This is a completed independent-context review, not cross-family or human validation.

## Overall verdict: WARN

The stored evidence supports the manuscript's descriptive counts. No fabricated source ground truth, prediction-based score normalization, phantom result, or numeric mismatch was found. Deterministic reproduction passes. WARN reflects limited error sensitivity, model-based adjudication, and the absence of natural wrong claims for the secondary comparison; it is not evidence of misconduct.

Scope reviewed: `design.md`, both protocol documents, all of `build.py`, `run.py`, `grade.py`, `analyze.py`, `verifier.py`, run indices, locks, result tables, scoring records and selected raw revisions, `paper/main.tex`, generated abstract/results/conclusion, and all seven bibliography entries. Only this report was changed.

## A. Ground-truth provenance — PASS

- Retrieval ground truth comes from pinned BEIR test qrels, not editor outputs. `build.py:22-51` pins revisions and SHA-256 values; `build.py:73-111` validates files and loads judgments. All nine local source files matched their recorded hashes during this audit.
- `build.py:144-149` computes DCG against ideal DCG from dataset relevance judgments. The five missing ArguAna relevant documents remain in ideal gain, consistent with the disclosure at `paper/main.tex:37`. No official BEIR evaluator is invoked; this is a disclosed local implementation, not a claim of official leaderboard parity.
- Panel means are measured results. The independent analysis rechecked every eligible panel against `evidence/query-scores.csv`, block disjointness, sizes, source coverage, gaps and row IDs (`analyze.py:26-53`). Full-test table values match the manifest.
- Claim interpretation uses model review plus deterministic field/value checks. The held-out review covers 68 passages with 35 override/addition records; three sampled block-05 revisions, one per dataset, agree with their source rows and labels. This audit did not independently re-annotate every passage. The manuscript correctly discloses model adjudication and claims no human annotation (`paper/main.tex:68,80,89`).

## B. Metric and statistical unit — PASS

- Primary denominators are two predefined claims per returned revision; omissions and ambiguities cannot shrink them (`protocol.md:9-11`; `analyze.py:130-152`). Each held-out condition has 17 revisions and 34 claims. The paired unit is one query block/draft, not 136 independent claims (`analyze.py:154-174`; `paper/main.tex:70`).
- nDCG normalization uses dataset-derived ideal relevance. Percentage conversion is a fixed scale conversion (`grade.py:34-52`), not normalization by predictions. Verifier rates report accepted/evaluated and wrong/accepted counts (`verifier.py:44-49`).
- All four paired contrasts reproduce as zero. Constant differences suppress the bootstrap rather than producing a misleading zero-width confidence interval. The 2.94-point one-claim resolution is `100/34`; the illustrative 16.2% block bound is `1 - 0.05**(1/17)`. Both are reported with appropriate scope and assumptions (`paper/generated/results.tex:16`).

## C. Result evidence and chronology — PASS

- Re-executed `analyze.py --out <fresh temporary directory>` for both phases. Every regenerated summary, claim CSV, group CSV, cell CSV, example JSON and table was byte-identical to its stored counterpart. Re-executed verifier evaluation; its JSON was identical to the stored evaluation.
- Reproduced 12/12 pilot and 68/68 held-out first-attempt revisions; 24/24 and 136/136 correct predefined claims; zero technical missingness and observed tool calls; 12/12 and 68/68 required target IDs; two and ten supported additions. Run indices record 82 total attempts including two smoke attempts. Evidence: `tables/heldout-cells.csv:2-5`, `evidence/runs/heldout/index.json:3`, and the corresponding pilot files.
- All lock/input, prompt, event, scoring-packet and prose-to-ID hashes checked by `analyze.py:56-151` passed. The held-out lock is dated `2026-11-20T15:10:42.280+00:00`; its first request starts at `15:10:42.375+00:00`. The pilot lock likewise precedes all pilot requests. The held-out lock includes the protocol, analysis and verifier fit (`evidence/heldout-lock.json:2,333,338`). These are internally consistent local records, not independently timestamped public preregistration.
- ArguAna-08 has 42 near and zero far candidates (`evidence/cases.json:5759-5763`). The frozen protocol's tied-target description is erroneous, but `protocol-correction.md:3` preserves the correction transparently and `paper/main.tex:49` states the actual exclusion. The frozen protocol was not edited. No allocation or outcome change is indicated.
- The reported logistic result is 96/136 accepted versus 136/136 for both deterministic rules, with identical development-selected cutoffs and zero wrong claims available (`evidence/verifier-fit.json:75-101`; `evidence/verifier-evaluation.json:6-30`). Thus 70.6% coverage and a 29.4-point coverage loss match the manuscript.

## D. Code paths and verifier comparison — PASS

- The analysis invokes case auditing, raw-attempt parsing, classification, ID checking, addition checking, paired contrasts and table generation (`analyze.py:214-234`). The reported verifier is evaluated through `decisions()` and `summarize()`, using the frozen coefficients; there is no dormant metric substituted for an unexecuted experiment (`verifier.py:111-149`).
- Six development training blocks supply 216 claim-row pairs, 24 positive, and three separate blocks select thresholds (`verifier.py:61-101`). Test outputs enter neither fitting nor threshold choice. Training negatives are constructed number/panel swaps and are disclosed as such. The natural held-out evaluation does not replace absent errors with these constructed negatives.
- Nine existing grading tests passed (`python -m unittest test_grade.py`). Parser overrides remain necessary for some natural sentence structures; deterministic replay validates the stored annotations' consistency, not the correctness of every semantic judgment.

## E. Claim scope and related work — WARN

- Supported: complete observed retention and ID compliance in this one editor/model setting; zero observed paired misattribution contrasts; lower logistic coverage at its frozen operating point. Unsupported by this sample: equivalence of conditions, protection against rare mistakes, verifier superiority, or general robustness. The abstract, Results and Limitations already preserve these distinctions (`paper/generated/abstract.tex:1`; `paper/generated/results.tex:16,22`; `paper/main.tex:77-80`).
- Seventeen blocks share three corpora, retrieval methods and prompts, with one revision per cell. Near/far conditions change alternate-panel identity together with numerical distance. That confounding and the strong original-fact cues are disclosed (`paper/main.tex:51,78-80`).
- The close related-work distinctions are supported by primary sources: [Beyond Fabrication](https://arxiv.org/html/2610.38691v2) uses post-hoc claim-value decoys; [SymGen](https://arxiv.org/abs/2311.09188) generates symbolic source references; [EditPropBench](https://arxiv.org/abs/2605.02083v2) measures factual-edit propagation; [PatchWrite](https://arxiv.org/abs/2608.23001v1) uses bounded edits and evidence gates; [PaperOrchestra](https://arxiv.org/html/2604.05018v1) describes simulated feedback and score-based revision acceptance. [SciTab](https://aclanthology.org/2023.emnlp-main.483/) and [BEIR](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html) also resolve to the cited works. OpenReview's SymGen page presented a browser challenge; the arXiv primary source corroborated its content and authors, but that venue page was not independently inspected.

## F. Evaluation type — WARN

Retrieval measurements are **real_gt** against dataset qrels. The editor study is a controlled, constructed manuscript task grounded in those real measurements, with **model-adjudicated** claim interpretation; it is neither human evaluation nor model-generated reference truth. Verifier training/validation use **constructed proxy examples** from measured values. Verifier testing uses natural generated revisions, but all 136 resolved claims are correct and `informative` is false. Its zero wrong acceptances measure no sensitivity to wrong claims.

## Residual actions and limits

- Retain the explicit no-natural-errors qualifier whenever describing verifier acceptance. The conclusion's phrase “every verifier accepted zero wrong claims” is arithmetically true but would be clearer immediately followed by “no wrong claims were available.”
- Keep the correction document with the frozen protocol in every evidence release. Retain the provisional, same-family status of semantic review; separate model sessions do not establish cross-family independence or inter-annotator reliability.
- No rerun of full corpus retrieval, new editor generation, independent human annotation, or complete PDF/layout inspection was performed in this audit. Source hashes, formulas, saved per-query/panel consistency and deterministic downstream results were checked. The remaining risk is correlated semantic-label error and overgeneralization from a small zero-error study, not a demonstrated mismatch in reported counts.
