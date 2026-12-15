# Reproduce: Stale-Draft Retention and Table-Row Swaps: Controlled Audits and Schema-Bound Verification for Templated LLM Results Revision

This directory contains the complete self-contained source code, cryptographic pre-registration locks and pre-amendment frozen snapshots, prompt-to-output SHA-256 receipts, six-dataset BEIR retrieval measurements (Study 1: 96 blocks, $B=36$ held-out, 1,728 held-out revisions), six-subforum distractor-disjoint `BeIR/cqadupstack` measurements (Study 2: `v4_deconfounded`, 36 blocks, $B=24$ held-out, 1,008 held-out revisions), six-subforum two-wave measurements (Study 3: `v5_prospective`, 42 blocks, $B=30$ held-out, 360 held-out revisions across Wave 1 original pre-inference lock `freeze_v5.json` [SHA-256 `a393b5ed...`, `Placeholder` vs. `In-Table Stale`, $n=240$, with R4 status-edit history in `wave1_amendment_v5.json`] and Wave 2 automated-check extension `freeze_v5_ext.json` [`Out-of-Table Stale`, $n=120$ under stateless greedy decoding]), non-self blind dual-family CoT rubric evaluations with SHA-256 receipts across all 1,046 graded items and 705 item-level ledger adjudications plus 341 retained unanimous judge labels (`author_supervised_dual_llm_adjudicated_gold`, `evidence/gold_v5/`), quarantined prior-inspected `H2` ID ledger (`evidence/gold_v5/dev_inspected_ids.json`), blank blinded human replication templates (`evidence/human_audit_packet/`), unified verifier arena outputs (`V0`, `V4`, `V4_arth`, declarative `V5_schema`, linearized & scoped/decontextualized `MiniCheck-DeBERTa-v3-Large` at commit `2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb`, 12-pair balanced 4-family `LLM-Verifier`, 3-family `PoLL` jury, `LLM-Verifier CoT`, and subprocess-isolated fail-closed `PoT-Verifier` in `evidence/verifiers_v5/`), 8-section statistical audit manifest and cryptographic receipt (`evidence/analysis_audit_r5.json`, `evidence/analysis_receipt_r5.json`), collision-checked publication figure scripts, and two-column `*ACL` LaTeX sources.

The strict-label correction on panel NUBN was an AI-assisted reconciliation of duplicate passages. Individual human sign-off on that correction is undocumented.

## 1. Deterministic Unit Tests, Freeze Checks & Confirmatory Replay (No GPU Required)

All offline unit tests (`python -m unittest discover -s . -p "test_*.py" -v`, discovering 97 tests in the public archive: 95 pass and 2 skipped when the archived v1 scoring packet and raw BEIR corpora are absent, or 97/97 pass when present; requires a writable temporary directory via `TMP`/`TEMP` on restricted Windows sandboxes), Study 1 cryptographic lock checks (`evidence/heldout-v2-lock.json` + `evidence/pre_freeze_snapshots/`), Study 2 `verify_freeze.py` checks (`evidence/v4_deconfounded/freeze_v4.json`, with historical `evidence/v4_deconfounded/frozen_code/arena_external_v4.py` [`sha256: b6723eed...`] archived for verbatim sandbox replay of frozen `study2_analyze_v4.py`), Study 3 Wave 1 verbatim pre-inference lock verification (`evidence/v5_prospective/freeze_v5.json` SHA-256 `a393b5ed...` + `review_v5.json`, with R4 status-edit history and protocol errata in `wave1_amendment_v5.json`), Study 3 Wave 2 automated integrity check (`evidence/v5_prospective/freeze_v5_ext.json` + `review_v5_ext.json`), statistical analyses across Studies 1--3, 8-section statistical audit verification (`verify_analysis.py`), LaTeX macro/table generation (`render_v4.py`), and collision-verified figures (`plot_v4.py`) replay deterministically on CPU from recorded outputs using Python 3.11 or 3.12 (`pip install -r requirements-lock.txt`):

```bash
cd study
export TZ=UTC SOURCE_DATE_EPOCH=1795478400
python -m unittest discover -s . -p "test_*.py" -v
python verify_freeze.py --lineage-only evidence/v4_deconfounded/lineage_v4.tsv
python verify_freeze.py evidence/v4_deconfounded/freeze_v4.json evidence/v4_deconfounded/review_v4.json
python verify_freeze.py evidence/v5_prospective/freeze_v5.json evidence/v5_prospective/review_v5.json
python verify_freeze.py evidence/v5_prospective/freeze_v5_ext.json evidence/v5_prospective/review_v5_ext.json
python analyze_v2.py --out tables_v2 --skip-replay-check
python audit_amendment_impact.py --out evidence/amendment-impact-v2.json
python study1_sensitivity_v4.py --out evidence/study1-sensitivity-v4.json
python reconcile_306_gold_v4.py --out evidence/external-verifier-and-240-audit-v4.json
python study2_analyze_v4.py --out evidence/v4_deconfounded/study2-analysis-v4.json
python study2_cre_reanalysis.py --out evidence/v4_deconfounded/study2-cre-reanalysis.json
python reconcile_96_study2c_gold_v4.py --out evidence/study2c-96-noncircular-gold-v4.json
python study3_analyze.py
python arena_verifiers_v5.py --mode finalize
python sync_analysis_audit.py --audit evidence/analysis_audit_r5.json --receipt evidence/analysis_receipt_r5.json
python verify_analysis.py evidence/analysis_audit_r5.json --require-sections all --receipt-out evidence/analysis_receipt_r5.json
python render_v4.py --out paper/generated_v4
python plot_v4.py --out paper/generated_v4/study1_study2_overview.pdf
```

(Pass `python analyze_v2.py --out tables_v2` without `--skip-replay-check` to run the full 3x deterministic rescore check across all 4,608 Study 1 passages; note that `python study3_analyze.py` preserves the archived Wave 1 base JSON `evidence/v5_prospective/study3_analysis_v5.json` if present while regenerating `study3_analysis_v5_ext.json`—to replay Wave 1 from scratch, run `evidence/v5_prospective/frozen_code/study3_analyze.py` against `cases_v5.json` and `heldout_raw_generations_v5.json`, which reproduces the Wave 1 estimates identically apart from the pre-inference pending-human-audit status metadata documented in `wave1_amendment_v5.json`. Similarly, to replay frozen Study 2 verbatim, overlay `evidence/v4_deconfounded/frozen_code/{study2_analyze_v4.py,study2_scorer_v4.py,arena_external_v4.py}` into a scratch copy of `study/` and run `python study2_analyze_v4.py --out <tmp.json>`. When raw BEIR `.parquet` corpora are placed under `<repo_root>/datasets/beir/<slug>/` two levels above `study/`, the raw-corpus batch-invariance test in `test_ir_baselines.py` executes automatically instead of skipping. Legacy `study/run.py` is retained strictly for shared constant/helper imports and pre-freeze SHA-256 import-closure verification across Studies 1--3 and is not executed directly during Study 1--3 replay. Pre-locked session strings inside `evidence/v4_deconfounded/freeze_v4.json` and `evidence/v5_prospective/freeze_v5.json` are preserved verbatim for cryptographic SHA-256 immutability.)

The revised figures use Matplotlib 3.11.2. Compare their 144 dpi rasterization, text and dimensions on CPU replay. For a byte-level check of the manuscript, compile with the figure PDFs shipped in the Overleaf source.

## 2. Compiling the Two-Column `*ACL` Manuscript (UTC Metadata, Zero Overfull Boxes)

Because `acl.sty` `[review]` uses `\usepackage[switch,mathlines]{lineno}`, run **three** `pdflatex` passes after `bibtex` (**four** `pdflatex` passes total) under `TZ=UTC` and `SOURCE_DATE_EPOCH=1795478400` (`\pdfinfoomitdate=1` and `\pdftrailerid{}` in `main.tex` omit local timezone metadata) so line numbers and cross-references converge cleanly (`0` `lineno` / `Rerun` warnings, `0` Overfull `\hbox`es, Main Body $\le 8$ pages with `Limitations` starting on Page 9):

```bash
cd study/paper
export TZ=UTC SOURCE_DATE_EPOCH=1795478400 FORCE_SOURCE_DATE=1
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## 3. Clean-Room Release Packaging & End-to-End Archive Audit

From `study/`, run `package_release.py` followed by `verify_release.py --strict-blind-manifest` to rebuild `deliverables/revision-study-double-blind.pdf` and `deliverables/reproducibility-double-blind.zip`, emit the automated packaging hash-binding integrity receipt (`final_review_double_blind.json`, `receipt_kind: "automated_packaging_integrity_check"`, `independent_review_claimed: false`), update the combined S1+S2+S3 freeze manifest (`evidence/study1_and_study2_freeze_manifest_v4.json`), bind all 8 statistical audit sections (`evidence/analysis_receipt_r5.json`), and certify double-blind anonymity, rendered font sizes, page limits, third-party notices, and SHA-256 artifact parity:

```bash
cd study
python package_release.py --double-blind-only
python verify_release.py release_manifest_double_blind.json --strict-blind-manifest
```

After packaging, `python package_release.py --review-report review.json` binds a reviewer-authored UTF-8 JSON statement to the existing artifacts for its track. The statement supplies `track` (`double-blind` or `preprint`), `verdict` (`pass`), a nonempty `reviewer_session`, `independent_review_claimed` (true), and the exact `pdf_sha256`, `zip_sha256`, and `analysis_receipt_sha256` from that review. The receipt embeds the statement verbatim. The release checker validates its digest, verdict, session, track, and artifact hashes. Reviewer identity and independence are self-attested.

## 4. Full Retrieval, External NLI, and Local GPU Reproduction

- **Study 1 IR Substrate (`ir_baselines.py` + `difficulty_ladder.py`)**: Downloads and scores the 6 pinned Hugging Face `BeIR/*` snapshots (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `SCIDOCS`, `Quora`; commit SHAs and SHA-256 digests in `ir_baselines.py`).
- **Study 2 & Study 3 `CQADupStack` Substrates (`study2_substrate.py` + `study3_substrate.py`)**: Deterministically scores the 12 pinned `BeIR/cqadupstack` subforums (`physics`, `stats`, `mathematica`, `tex`, `gis`, `programmers` in Study 2 via `study2_substrate.py`; `android`, `english`, `gaming`, `unix`, `webmasters`, `wordpress` in Study 3 via `study3_substrate.py` with seed `20261124` producing `evidence/v5_prospective/cases_v5.json` and `lineage_v5.tsv`; commits `e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c` and `13595a9f221256a9a21e91c8b0fed3563382b6a7`) with `0` cross-split or cross-study query overlap.
- **Local GGUF Inference & Verifier Arena (`run_v2.py`, `study2_runner_v4.py`, `study3_runner.py`, `run_dual_rubric_gold_v5.py`, `arena_verifiers_v5.py`, `minicheck_worker.py`)**: Install pinned GPU/NLI dependencies via `pip install -r requirements-lock.txt -r requirements-gpu-lock.txt`; uses the four SHA-256-pinned `bartowski/*-GGUF` `Q4_K_M` checkpoints served via `llama-server` (`llama.cpp b12602`) plus `lytang/MiniCheck-DeBERTa-v3-Large` pinned explicitly to `revision="2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb"`.

## Replaying the supplementary experiments

In a fresh extraction, run the following from the study directory with the pinned CPU dependencies. These commands use the archived model responses and the two original AI rating sheets. The 144 rated passages are a subsample of the 360 Study 3 passages. The paired table experiment uses fresh query IDs from CQADupStack-TeX. Its effect concerns exact stale-token retention across the four specified checkpoints.

~~~sh
python postfreeze_verifiers/bespoke.py prepare
python postfreeze_verifiers/replay.py
python postfreeze_verifiers/verify.py
python ai_replication/test_reconciliation.py
python ai_replication/replay.py
python study3b/test_capture.py
python verify_freeze.py study3b/freeze.json study3b/review.json
python study3b/experiment.py check
python study3b/experiment.py analyze
~~~

The extension directories contain their decision tables, model and rating provenance, and generated appendix text. The packaging script includes them in the supplement and copies the generated text into the Overleaf project. The larger-model API comparison has no observations in this release.

## Validation supplement

From study/, run python validation/04_external_benchmark/unified.py, python validation/04_external_benchmark/cross_dataset/tabfact_probe.py replay, and python validation/05_statistical_audit/reanalyze.py. The last script combines objective counts with a post-hoc single-AI interpretation ledger. Input JSON for TabFact contains public CC BY 4.0 data from Chen et al. One human-labeled statement was selected per public table. Re-run inference only with the specified weights. The IR study has no independent human labels.
