# Reproducing the TMLR manuscript

The archived responses suffice for offline replay. The historical `paper/` source supplies the original tables and figures. The current manuscript is `paper_v6/main.tex`.

The byte-for-byte replay used Windows CPython 3.12.10 with zlib 1.3.1 and TeX Live 2026. Install the following versions in a fresh environment before starting the replay. These pins reproduce the archived floating-point results and generated figure PDF metadata. The historical `requirements-lock.txt` records a different environment.

```sh
python -m pip install numpy==2.3.5 scipy==1.18.1 matplotlib==3.11.1 contourpy==1.3.3 cycler==0.12.1 fonttools==4.63.0 kiwisolver==1.5.0 packaging==26.2 pillow==13.0.0 pyparsing==3.3.2 python-dateutil==2.9.0.post0 six==1.17.0 pyarrow==26.0.1 scikit-learn==1.9.0 joblib==1.5.3 threadpoolctl==3.6.0
```

For a single end-to-end replay, copy the original submission PDF and ZIP into the extracted `study/deliverables_v6/` directory. From `study/`, run `python verify_replay_v6.py` before repackaging manually. The script rebuilds both files in a temporary directory and compares them with the original bytes.

From the extracted `study/` directory, run the following offline commands.

```sh
python tmlr_upgrade/frontier_v2/aggregate_v6.py
python tmlr_upgrade/mechanistic_v6/mechanistic_audit_v6.py
python sync_analysis_v6.py
python render_v6.py
python plot_v6.py
python tmlr_upgrade/frontier_v2/openrouter_results.py
python tmlr_upgrade/external_prose/exact_span_baseline.py --check
```

The first five commands replay the five local configurations and the four post-hoc mechanistic audits (M1--M4). The historical four-model direct-API check in `frontier_aggregate_v6.json` belongs to an earlier protocol. The seven OpenRouter models and their separate 21-test family are recorded in `openrouter_heldout/results.json` under `tmlr_upgrade/frontier_v2/`. `openrouter_results.py` verifies the OpenRouter request and response records, reports coverage for all seven planned models, and computes paired contrasts only for models with all 180 responses. A missing response, a returned blank, and an output ending at the token cap are reported separately. The analysis reports bounds for interrupted and blank outputs. The status in `tmlr_upgrade/frontier_v2/openrouter_heldout/results.json` describes the coverage of this archive. The exact-span check derives the manuscript counts by filling known placeholders from the frozen table cells. The original prose is used for scoring.

In `paper_v6/`, set `TZ=UTC`, `SOURCE_DATE_EPOCH=1796169600`, and `FORCE_SOURCE_DATE=1`. With TeX Live 2026, run `pdflatex main.tex`, `bibtex main`, then `pdflatex main.tex` until labels stabilize. Back in `study/`, run `python package_release_v6.py`, then `python verify_release.py release_manifest_v6.json --strict-blind-manifest --check-urls`. The separate external review binds the final PDF and ZIP digests upon completion.

The anonymous citation decisions for the current manuscript are in `literature/v6/adjudication.json`. Each entry identifies its BibTeX key, the fields checked, and the decision. During packaging, the SHA-256 digest recorded in `reviewed_bib_sha256` must match the archived `paper_v6/references.bib`, and every key must occur exactly once in the review. The earlier manuscript's citation log is in `literature/citation-check.tsv`.

## Source acknowledgments

The SciGen passages and tables are from Moosavi, Rücklé, Roth and Gurevych (2021), released by UKPLab under CC BY-NC-SA 4.0. The supplement includes selected source files and modified drafts. Per-item source attribution, the pinned revision and file digests accompany the data in `tmlr_upgrade/external_prose/`. The TabFact statements and tables derive from Chen et al. (2020), CC BY 4.0, and retain their public human entailment labels. The TMLR template license is in `paper_v6/LICENSE-TMLR-template.txt`. Full attributions, including the file-specific LaTeX notices, appear in `THIRD_PARTY_NOTICES.md`.
