# Reproduce: When Similar Results Get Swapped

This directory contains the complete, double-blind, self-contained code, pre-registration lock, BEIR retrieval measurements, 96-block three-rung case manifest, four-family open-weights LLM revision logs, independent cross-family blind adjudication outputs, 6-verifier arena parameters, statistical replay pipeline, and LaTeX manuscript sources.

## 1. Deterministic Unit Tests & Confirmatory Replay (No GPU Required)

All 66 unit tests (62 offline without raw BEIR corpus downloads), cryptographic pre-registration verification (`24/24` bit-for-bit SHA-256 match across all locked files), statistical contrasts, cluster-robust GLMs, 5-fold out-of-fold blinding audits, 6-verifier arena and end-to-end raw-prose 16-vector red-team evaluations, tables, and figures replay deterministically from the recorded evidence (`tables_v2/` is the canonical harmonized 10,000-resample analysis source (`evidence/runs_v2/*/summary.json` is an intermediate run-time 2,000-resample summary); `verifier-heldout-v2.json` retains `summary_judge_audited_passages` as a backwards-compatible alias of `summary_pure_judge_passages`):

```bash
cd pilot/study
python -m unittest test_contracts.py test_grade.py test_verifier.py test_analyze_stats.py -v
python analyze_v2.py --out tables_v2_replay
python render_tables_v2.py --out paper/generated --tables tables_v2
python plot_v2.py --cases evidence/cases_v2.json --summary tables_v2/sealed_heldout-summary-v2.json --out-dir paper/generated
```

(Use `--out tables_v2_replay` for non-mutating clean-room verification or `--out tables_v2` to regenerate the canonical directory; the complete 80-row manual audit of incremental `V4` passage-gate rejections under pure-judge truth is archived in `evidence/sealed_heldout-v4-incremental-80-audit.csv`. When raw BEIR corpora are downloaded under `<repo_root>/datasets/beir/<slug>/` two levels above `pilot/study/`, also run `python -m unittest test_ir_baselines.py -v` for all 66/66 tests.)

`analyze_v2.py` performs an automatic double clean-room replay check confirming `0` byte differences across every CSV, JSON, and audit artifact in `tables_v2/` and verifies `lock_all_matched = True` against `evidence/heldout-v2-lock.json`.

## 2. Compiling the LaTeX Manuscript

```bash
cd pilot/study/paper
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## 3. Full Retrieval & Real-GPU LLM Reproduction

- **IR Baselines (`ir_baselines.py` + `difficulty_ladder.py`)**: Download the six pinned Hugging Face BEIR snapshots (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `SCIDOCS`, `Quora`, including official `qrels/dev.tsv` for `NFCorpus`, `FiQA`, and `Quora`; exact 40-character commit SHAs and file SHA-256 digests are recorded in `ir_baselines.py` and `evidence/ir_summary_v2.json`) into `datasets/beir/<slug>/` and run `python ir_baselines.py` followed by `python difficulty_ladder.py`.
- **Four-Family Open-Weights LLM Inference (`models_adapter.py` + `run_v2.py`)**: Download the four pinned Q4_K_M GGUF checkpoints (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, `Phi-4-Mini-Instruct`; exact SHA-256 digests pinned in `models_adapter.py`) into `local_llm/models/` and run `llama-server` (`llama.cpp b12602`, greedy decoding `temperature=0.0, top_p=1.0, top_k=1, seed=42, cache_prompt=False`):
  ```bash
  python models_adapter.py --smoke
  python run_v2.py --split train_dev --no-judge --slots 2
  python run_v2.py --split calibration_val --slots 2
  python verifier_v2.py fit --fit evidence/verifier_fit_v2.json
  python run_v2.py --split sealed_heldout --allow-sealed-heldout --slots 2
  ```

## 4. Packaging Clean Double-Blind Deliverables

```bash
python package_release.py
```

Writes zero-PII `deliverables/reproducibility.zip`, `deliverables/overleaf-source.zip`, and `deliverables/revision-study.pdf`.
