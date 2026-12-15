# Reproducibility Archive: Stale-Draft Retention and Table-Row Swaps: Controlled Audits and Schema-Bound Verification for Templated LLM Results Revision

**Built with Llama.** Portions of the cached model generations, verifier outputs, and blind dual-family rubric evaluations in this reproducibility companion archive were generated locally using `Meta-Llama-3.1-8B-Instruct` under the Meta Llama 3.1 Community License (`https://www.llama.com/llama3_1/license/`).

## Overview of the Three Controlled Studies

This reproducibility companion archive contains the complete source code, pre-inference cryptographic freeze manifests, SHA-256 prompt-to-output receipts, evaluation caches, blinded human replication packet, deterministic replay scripts, and `*ACL` LaTeX manuscript sources across three controlled studies spanning four open-weight LLM families (`Qwen2.5-7B-Instruct`, `Llama-3.1-8B-Instruct`, `Mistral-7B-Instruct-v0.3`, and `Phi-4-Mini-Instruct` in `bartowski/*-GGUF` `Q4_K_M` quantization via `llama.cpp b12602`):

1. **Study 1 (`study/evidence/runs_v2/`, `study/tables_v2/`):** Composite escalation stress test across 6 SHA-256-pinned BEIR benchmarks (`SciFact`, `NFCorpus`, `ArguAna`, `FiQA`, `SCIDOCS`, `Quora`; 96 total blocks, $B = 36$ held-out blocks, 1,728 held-out revisions, 4,608 revisions across all splits), evaluating L1--L3 escalation, `10-hex [R-XXXXXXXXXX]` inline row-ID pointers, archived pre-amendment snapshots (`study/evidence/pre_freeze_snapshots/`), and strictly unseen ($n = 281$, $N = 1{,}648$ subpopulation + worst-case Manski bounds over $N = 1{,}728$) vs. prior-inspected held-out `H2` ($n = 80$; complete frame $n = 361$) full-passage verification.
2. **Study 2 (`study/evidence/v4_deconfounded/`):** Pre-locked zero-query-overlap factorial study across 6 `BeIR/cqadupstack` StackExchange subforums (`physics`, `stats`, `mathematica`, `tex`, `gis`, `programmers`; 36 total blocks, $B = 24$ held-out blocks, 1,008 held-out revisions), testing $3 \times 3$ draft state $\times$ nested table configurations (2A), within-block $2 \times 2$ decoy proximity $\times$ sign (2B), and 4-decode 24-row multi-metric verification (2C, $n = 192$).
3. **Study 3 (`study/evidence/v5_prospective/`):** Two-wave study across 6 additional untouched `BeIR/cqadupstack` subforums (`android`, `english`, `gaming`, `unix`, `webmasters`, `wordpress`; 42 total blocks, $B = 30$ held-out blocks, 360 held-out revisions), holding the 16-row retrieval table, target row slot (`row_0`, `row_6`, `row_13`), instructions, feedback, and draft template identical (varying only the two draft score fields) across three arms: **Wave 1** (verbatim original pre-inference lock `freeze_v5.json`, SHA-256 `a393b5ed...`, with separate session pre-inference review `review_v5.json` and post-inference status-string amendment + protocol errata in `wave1_amendment_v5.json`; 240 held-out revisions) ran **Placeholder** vs. **In-Table Stale** (`bg1` distractor present in the 16-row log); **Wave 2** (`freeze_v5_ext.json` + automated runner integrity check `review_v5_ext.json`, not an independent third-party pre-inference review; 120 held-out revisions under deterministic stateless greedy decoding `temperature=0.0, seed=42`) added **Out-of-Table Stale** (synthetic IR scores in $[0.085, 0.815]$ absent from all 16 rows, co-varying table presence with seed values/distances and run wave; including a $B = 12$ strictly in-range seed subgroup analysis) while preserving Wave 1 raw outputs untouched.

## Archive Layout

- `study/*.py`: Retrieval substrate builders (`ir_baselines.py`, `difficulty_ladder.py`, `study2_substrate.py`, `study3_substrate.py`), runners, `schema_gate_v5.py` (`V5_schema`), verifier arena (`arena_verifiers_v5.py`, `minicheck_worker.py`), statistical analyzers (`analyze_v2.py`, `study1_sensitivity_v4.py`, `study2_analyze_v4.py`, `study2_cre_reanalysis.py`, `study3_analyze.py`), LaTeX renderer (`render_v4.py`), collision-free figure generator (`plot_v4.py`), and offline unit tests (`test_*.py`; legacy `study/run.py` is retained strictly for shared constant imports and pre-freeze SHA-256 import closure).
- `study/evidence/gold_v5/` & `study/evidence/human_audit_packet/`: Non-truncated (`max_tokens=512`), SHA-256-receipted non-self blind dual-family CoT rubric evaluations (testing table-score accuracy, target scope, comparative direction, and extra-number accuracy) and direct item-level author table adjudication ledgers across all 1,046 audited passages (`705` author item adjudications: `400` disagreement + `193` missing-target-score + `112` additional unanimous-audit reviews, yielding `274` factual-label changes among unanimous LLM factual votes across all three routes and reconciling strict-scope consistency on identical passages, plus `341` retained unanimous non-self model agreements; `Calib. n = 133`, `Study 1 n = 361`, `Study 2C n = 192`, `Study 3 n = 360`), `dev_inspected_ids.json` quarantine manifest (`80` prior-inspected held-out `H2` rows; `242/281` unseen Study 1 passages share `32` blocks with the inspected set with `0` exact stripped-prose matches), and blank blinded 3-study human replication templates (`S1 = 96`, `S2C = 96`, `S3 = 144` [expanded in Wave 2 from `n = 96` to cover all 3 arms] across 6 blank annotator CSVs, `sampling_manifest_blind.json`, `reconcile_human_gold.py`, `HUMAN_ANNOTATION_RUBRIC.md`).
- `study/evidence/verifiers_v5/`: Unified verifier arena outputs (`V0`, `V4`, `V4_arth`, `V5_schema`, linearized & scoped/decontextualized `MiniCheck-DeBERTa-v3-Large`, uniform 384-token JSON 12-pair non-self `LLM-Verifier`, `PoLL` jury, 768-token `LLM-Verifier (CoT)`, and subprocess-sandboxed 768-token `PoT-Verifier`) with Study 1 calibration ($n = 133$) cutoffs.
- `study/paper/`: `*ACL` LaTeX manuscript (`main.tex`), worked walkthrough figure (`worked_example_fig.tex`), verified bibliography (`references.bib`, 86 entries), and generated macros/tables/plots (`generated_v4/`).

## Quick Deterministic CPU Replay (No GPU Required)

Install pinned CPU dependencies into a Python $\ge 3.10$ virtual environment (`pip install -r study/requirements-lock.txt`; optional GPU `MiniCheck` pins in `study/requirements-gpu-lock.txt`) and run `study/REPRODUCE.md`:

```bash
cd study
python -m unittest discover -s . -p "test_*.py" -v
python verify_freeze.py evidence/v4_deconfounded/freeze_v4.json evidence/v4_deconfounded/review_v4.json
python verify_freeze.py evidence/v5_prospective/freeze_v5.json evidence/v5_prospective/review_v5.json
python verify_freeze.py evidence/v5_prospective/freeze_v5_ext.json evidence/v5_prospective/review_v5_ext.json
python analyze_v2.py --out tables_v2
python audit_amendment_impact.py --out evidence/amendment-impact-v2.json
python study1_sensitivity_v4.py --out evidence/study1-sensitivity-v4.json
python study2_analyze_v4.py --out evidence/v4_deconfounded/study2-analysis-v4.json
python study2_cre_reanalysis.py --out evidence/v4_deconfounded/study2-cre-reanalysis.json
python study3_analyze.py
python render_v4.py --out paper/generated_v4
python plot_v4.py --out paper/generated_v4/study1_study2_overview.pdf
```

See `study/REPRODUCE.md`, `LICENSE`, and `THIRD_PARTY_NOTICES.md` for step-by-step verification and licensing details.
