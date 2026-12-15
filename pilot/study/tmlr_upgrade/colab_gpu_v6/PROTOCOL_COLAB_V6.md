# Paper 1 Colab A100/L4 GPU Upgrade Protocol (`colab_gpu_v6`)

**Status:** Pre-frozen (`wf-research` v3.2 Gates 0–3 compliant, ready for Colab execution)
**Scope:** Unquantized BF16 scale evaluation (`180` frozen prompts x `6` pinned checkpoints) and 4-arm SciGen QLoRA context-editor study (`44` disjoint held-out arXiv papers).

---

## 1. Research Questions, Strongest Non-ML Baseline, and Plausible Nulls

### Track A — BF16 Scale & Quantization Disentanglement (`colab_bf16_scale.py`)
- **Research Question:** Does stale-value retention on the matched 180-prompt benchmark (Wave 1, Study 3C, SciGen) persist under full unquantized `bfloat16` weights across the four local model families (`3.8B`–`8B`) and across parameter scale (`Qwen2.5-7B` -> `14B` -> `32B`)?
- **Plausible Null:** Paired stale-minus-masked/placeholder/absent contrasts shrink to zero under unquantized `bfloat16` or at `14B`/`32B` scale.
- **Estimand & Endpoints:** Identical to `tmlr_upgrade/frontier_v2/frontier_v2.py` (`score_job` and `summarize_single_model`) on all 180 frozen prompts (`frozen_prompts.json`, SHA-256 `0065f162441d16ed99d74cfeccb1ce96da111fcb6a395f48f5aa2c1cc2d05201`), augmented with SciGen collateral background-number retention (`bg_kept_count / bg_total_count`).

### Track B — Context-Aware QLoRA Editing vs. Deterministic Table-Span Masking (`colab_scigen_qlora.py`)
- **Research Question:** Can a lightweight QLoRA context-aware revision adapter (`Qwen/Qwen2.5-7B-Instruct`) trained strictly on disjoint SciGen `train_dev` unmasked `stale_draft -> human_draft` pairs match or exceed deterministic non-target table masking on stale-value removal while preserving legitimate background comparator numbers?
- **Strongest Non-ML Baseline (Gate 2):** `table_span_mask_rule`, implemented via `table_span_mask(case)`. It computes `other_row_decs - target_row_decs` from the input table and replaces every matching numeric occurrence in `stale_draft` with `<VAL_i>` before greedy base-model decoding. Offline audit on the 44 fresh `sealed_heldout` articles confirms `table_span_mask` catches **88/88 (100.0%)** of planted stale donor values while false-masking **48/124 (38.71%)** of legitimate background numbers.
- **Plausible Null:** Zero paired block-level mean difference between `qlora_context_editor` and `direct_stale` (and between `qlora_context_editor` and `table_span_mask_rule`) on `stale_retained`, `clean_both_recovered`, and `bg_kept_pct`.
- **Pre-Registered 4 Evaluation Arms (`sealed_heldout`, `N = 44` fresh articles):**
  1. `direct_stale`: Base model (`Qwen/Qwen2.5-7B-Instruct`, LoRA disabled) on unmasked `stale_draft`.
  2. `table_span_mask_rule`: Deterministic `table_span_mask(case)` draft + base model.
  3. `qlora_context_editor`: `calibration_val`-locked LoRA adapter on unmasked `stale_draft`.
  4. `oracle_mask_then_revise`: Oracle 2-span `masked_draft` (`<VAL_1>`, `<VAL_2>`) + base model.

---

## 2. Dataset Provenance & Strict Disjoint Lineage (Gate 1)

- **Upstream Corpus:** `UKPLab/SciGen`, commit `e4c169d910c076bbe5fd2e90e7c809d8ae2f7227`, license `CC BY-NC-SA 4.0` (Moosavi, Rücklé, Roth, and Gurevych, NeurIPS 2021).
- **Zero-Overlap Exclusion Rule:** `scigen_sft_prepare.py` strictly excludes every normalized `paper_id` and `source_id` present in `tmlr_upgrade/external_prose/cases.json` (`SG00`..`SG31`, 32 blocks).
- **Deterministic Split Allocation (`scigen_sft_cases.json`, 176 unique arXiv papers):**
  - `train_dev`: **112** papers (`SFT000`..`SFT111`) — QLoRA supervised fine-tuning only.
  - `calibration_val`: **20** papers (`SFT112`..`SFT131`) — per-epoch early stopping and best-checkpoint lock.
  - `sealed_heldout`: **44** papers (`SFT132`..`SFT175`; 36/44 contain unmasked background numbers totaling 124 occurrences) — single-pass 4-arm evaluation after checkpoint lock.
- **Frozen Dataset Digests:**
  - `scigen_sft_cases.json`: `f58ae27fe9368b6b604495802a8bd3f4c3418f51cb251a43e4de99552435cbea`
  - `scigen_sft_lineage.tsv`: `8835bee66a21cf52c6221a92246f68eeec260c5b6be7fcaf569ff61e8728a802`
- **Lineage Gate Command:**
  ```bash
  python verify_freeze.py --lineage-only tmlr_upgrade/colab_gpu_v6/scigen_sft_lineage.tsv
  ```

---

## 3. Pinned Open-Weight Checkpoints & QLoRA Configuration (Gate 3)

Every `.from_pretrained(...)` call in `colab_bf16_scale.py` and `colab_scigen_qlora.py` enforces an immutable 40-hex commit `revision=`:

| Model Key | Hugging Face Repo ID | Pinned Revision (40-Hex SHA) | Params | BF16 VRAM | Min GPU Tier | Gated (`HF_TOKEN`) | Est. A100-80 Time | Est. A100-80 CU |
|---|---|---|---:|---:|---|---|---:|---:|
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `cfbefacb99257ffa30c83adab238a50856ac3083` | 3.8B | 8.5 GB | L4 (24 GB) | No | 2.5 min | 0.49 CU |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | 7.2B | 15.5 GB | L4 (24 GB) | No | 3.5 min | 0.69 CU |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | 7.6B | 16.0 GB | L4 (24 GB) | No | 3.5 min | 0.69 CU |
| `llama3.1-8b` | `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a16976918f6564b8830bc894c89659` | 8.0B | 17.0 GB | L4 (24 GB) | Yes | 4.0 min | 0.79 CU |
| `qwen2.5-14b` | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | 14.8B | 30.0 GB | A100-40GB | No | 5.5 min | 1.08 CU |
| `qwen2.5-32b` | `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | 32.8B | 66.0 GB | A100-80GB | No | 10.5 min | 2.07 CU |

### Decoding & QLoRA Hyperparameters
- **Decoding (both tracks):** Greedy (`do_sample=False`), `max_new_tokens=200`, `seed=42`, per-prompt SHA-256 request/response receipts, GPU telemetry via `torch.cuda.get_device_name(0)`.
- **Preflight Controls (Gate 1):** Both scripts run real `positive_control` (exact copy of `human_draft`) and `negative_control` (exact copy of `stale_draft`) checks before held-out inference.
- **QLoRA Adapter (`colab_scigen_qlora.py`):**
  - Base model: `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28`
  - Quantization: 4-bit NF4 (`bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=bfloat16`)
  - LoRA: `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]`
  - Training: `3` epochs, `lr=2e-4`, `grad_accum=8`, completion-only cross-entropy loss (`prompt` tokens masked to `-100`), `seed=42`
  - Selection lock: Best epoch chosen strictly on `calibration_val` (`(clean_both_recovered_pct, bg_kept_pct, -stale_retained_pct, -val_loss)`) before touching `sealed_heldout`.

---

## 4. Compute-Unit (CU) Budget (Out of 2,000 CU)

| Execution Plan | Hardware | Inference + Training | Download/Load Overhead | Est. Wall Clock | Est. Compute Units | Share of 2,000 CU |
|---|---|---:|---:|---:|---:|---:|
| **Single-Session Full Suite (Recommended)** | Colab A100-80GB (~11.8 CU/hr) | 29.5 min (BF16) + 9.0 min (QLoRA) | ~8–10 min | **~47–49 min** | **~9.2–9.6 CU** | **< 0.5%** |
| **Split-Tier Economy Plan** | L4 (~1.9 CU/hr) for <=8B + QLoRA; A100-80GB for 14B/32B | ~54 min (L4) + 16 min (A100) | ~6 min (L4) + ~4 min (A100) | ~60 min L4 + 20 min A100 | **~5.8 CU** | **< 0.3%** |

---

## 5. Local Preflight, Colab Execution & Antigravity CLI Workflow

Run all local commands from the `pilot/study` workspace directory using relative paths only:

1. **Offline Gate 1–3 Verification (CPU, 0 CU):**
   ```bash
   python tmlr_upgrade/colab_gpu_v6/scigen_sft_prepare.py --check
   python verify_freeze.py --lineage-only tmlr_upgrade/colab_gpu_v6/scigen_sft_lineage.tsv
   python tmlr_upgrade/colab_gpu_v6/colab_bf16_scale.py --dry-run
   python tmlr_upgrade/colab_gpu_v6/colab_scigen_qlora.py --dry-run
   python -m unittest test_colab_gpu_v6.py -v
   ```

2. **Package Clean Input Archive for Colab Upload:**
   Create a lightweight archive of `pilot/study` excluding `.git`, `.venv`, `.hf_cache`, `__pycache__`, and `.gguf` weights, then upload it to Google Drive (`/content/drive/MyDrive/paper1_colab_v6/study_colab_input.zip`) or directly into `/content/study_colab_input.zip`.

3. **Run `Colab_Paper1_A100_Runner.ipynb` on Colab A100-80GB (or L4):**
   - Set Colab Runtime -> **A100 GPU (High-RAM)** (or **L4 GPU** for `--models l4`).
   - Add `HF_TOKEN` in Colab **Secrets** (sidebar key icon) if including gated `meta-llama/Llama-3.1-8B-Instruct`; otherwise pass `--skip-gated-without-token`.
   - Execute Cells 1–7 sequentially. Cell 7 writes a SHA-256 manifest and zips all receipted JSON artifacts into `paper1_colab_v6_outputs.zip`.

4. **Return Outputs to Workspace & Audit with Antigravity CLI (`agy`):**
   - Extract `paper1_colab_v6_outputs.zip` into `tmlr_upgrade/colab_gpu_v6/` (preserving immutable raw receipts).
   - Inspect and integrate results via Antigravity CLI (`agy`) from the repository root:
     ```bash
     agy "Verify SHA-256 receipts in tmlr_upgrade/colab_gpu_v6/outputs_bf16 and outputs_qlora, compare against Q4_K_M/Q8_0 baselines, and run verify_release.py."
     ```
   - Never commit `HF_TOKEN`, `.env` files, cached model weights (`.safetensors`/`.gguf`), or host-specific paths into tracked files or double-blind archives.
