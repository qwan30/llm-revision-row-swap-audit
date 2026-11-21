# Reproduce the Results revision audit

The parsing and analysis commands work from an extracted copy of this archive. The core tables use the stored outputs and labels and require Python 3.11 or newer with its standard library.

```powershell
python analyze.py --out rebuilt
```

This command checks dataset-block disjointness, recomputes every displayed score from the per-query trace, checks the locked source files and attempt SHA-256 values, verifies the prompt parts, reclassifies stored prose assertions, checks IDs, and writes pilot and held-out cells, claims, groups, examples and contrasts. See `rebuilt/heldout-cells.csv` for the main descriptive table and `rebuilt/heldout-summary.json` for the primary contrasts and missing-run bounds. One row of `heldout-claims.csv` links to its attempt, blind adjudication record and expected result ID.

## Evidence in the archive

- `evidence/cases.json` pins BEIR inputs by URL and SHA-256 and records dataset summaries, query membership, source blocks, panel rows, labels and eligible run pairs. `evidence/query-scores.csv` supplies the exact per-query measurements. Text of original BEIR queries or corpora is omitted. Public benchmark identifiers and derived scores accompany the links and attributions.
- `evidence/pilot-lock.json` and `evidence/heldout-lock.json` bind the settings, source files and randomized order before each batch. The frozen pilot grader is retained in `evidence/versions` because the condition-blind source table acquired query-count metadata after the pilot's first review.
- `evidence/runs` stores every full prompt, attempted invocation, raw response stream, warning output and returned revision. Both preliminary smoke calls are in `evidence/smoke`. `evidence/scoring` contains the ID-stripped input, proposal, independent model judgment, frozen claim labels and the subsequent ID audit. Reviewers processed independent packets without conditions.
- `evidence/verifier-fit.json` contains the training and validation groups, coefficients, scikit-learn configuration and frozen thresholds. `evidence/verifier-evaluation.json` contains the held-out secondary predictions. The analysis does not use verifier predictions to label the editor.
- `design.md`, `protocol.md` and `decisions.tsv` document rules and timing. `protocol-correction.md` corrects the description of one exclusion while preserving the locked protocol. `literature/related-work.md` indexes verified passages. `paper/` contains the reviewed manuscript sources.

## Optional checks and rebuilds

```powershell
python -m unittest test_grade
python verifier.py evaluate --out rebuilt/verifier-evaluation.json
python plot.py --groups rebuilt/heldout-groups.csv --out rebuilt/gaps.pdf
```

`render_tables.py` writes the manuscript's retrieval and verifier tables and copies the core tables from `tables/`. To regenerate those tables, run `python analyze.py` before `python render_tables.py`. For the PDF, change to `paper/` and compile with `pdflatex -interaction=nonstopmode -halt-on-error main.tex`, `bibtex main` and two more pdfLaTeX passes. Use pdfLaTeX and `main.tex` as the main document when importing the source archive into a new Overleaf project.

For independent retrieval recomputation, download each of the nine pinned inputs listed under `datasets[].source` in `evidence/cases.json` into `<data_dir>/<path>`. Run `python build.py --data <data_dir> --out new-retrieval` and compare the two new files with their `evidence/` counterparts. The original SciFact inputs and scores remain untouched. `python verifier.py fit --fit new-fit.json` optionally refits the model using only held-out-free development groups and the installed numerical libraries.

The analysis and verifier evaluation replay recorded artifacts without credentials. Regenerating editor outputs is a separate, stochastic experiment requiring an entitled account, the pinned CLI version, and the saved model identifier. The service does not expose a dated weights hash. Repeating a recorded run of `run.py` in place preserves any existing usable revision.

## Runtime versions

| Stage | Verified environment |
| --- | --- |
| Editor | Codex CLI 0.169.0, gpt-6.2-sol, low reasoning, ChatGPT login |
| CPU retrieval and verifier | Python 3.11.14, NumPy 2.4.6, SciPy 1.17.1, scikit-learn 1.9.1, rank-bm25 0.2.2, PyArrow 26.0.1 |
| Figure | Matplotlib 3.11.2 |
| PDF | pdfTeX 1.40.29 and BibTeX 0.99e, TeX Live 2026 |

Source: [BEIR project](https://github.com/beir-cellar/beir) · [Benchmark paper](https://arxiv.org/abs/2104.08663v4).
