# Google AI Ultra H100 (80GB HBM3 + 30 TB Drive) 3-Pillar Research Suite

Pre-frozen, double-blind compliant execution suite engineered for Google AI Ultra (`H100 80GB High-RAM` + `30 TB Google Drive`), with automatic headless fallback when running without interactive Drive mounting.

## 1. Persistent 30 TB Drive Vault (`ultra_drive_vault.py`)

- **Primary Vault (Colab Drive mounted):** `/content/drive/MyDrive/research_paper_ultra_30tb`
- **Headless Fallback (e.g., automated Colab runtime without interactive mount):** `/content/ultra_vault`
- **Structured Layout:**
  - `hf_cache/` — Shared HuggingFace weight cache (`HF_HOME`, `TRANSFORMERS_CACHE`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`) so `32B`/`72B` weights persist without re-downloading.
  - `checkpoints/` — Persisted `calibration_val`-locked LoRA adapters (`p2_lora/`, `p3_critic/`).
  - `mlflow_db/mlflow.db` — Persistent SQLite tracking store (`MLFLOW_TRACKING_URI=sqlite:///<vault>/mlflow_db/mlflow.db`).
  - `outputs/p1_scaling/`, `outputs/p2_lora/`, `outputs/p3_critic/` — Resume-safe per-prompt/per-seed JSON receipts.
  - `bundles/` — Packaged `paper1_ultra_h100_outputs.zip` archives with SHA-256 manifests.

## 2. Three Research Pillars

### Pillar 1 — Frontier Open-Weight Scaling Ladder (`ultra_p1_h100_scaling.py`)
Evaluates 6 ungated (`gated=False`) open-weight models with pinned 40-hex commit SHAs on all `180` frozen prompts (`tmlr_upgrade/frontier_v2/frozen_prompts.json`), greedy decoding (`do_sample=False`, `max_new_tokens=200`, `attn_implementation="sdpa"`), left-padded batched inference (default `batch_size=8` for `<=14B`, `4` for `32B`/`72B`), preflight positive/negative controls, and automated scoring across `Wave 1`, `Study 3C`, and `SciGen` (including collateral background-number preservation):

| Model Key | Repo ID | Pinned 40-Hex Revision | Params | Precision | Default Batch |
|---|---|---|---:|---|---:|
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` | `cfbefacb99257ffa30c83adab238a50856ac3083` | 3.8B | `BF16` | 8 |
| `mistral-7b` | `mistralai/Mistral-7B-Instruct-v0.3` | `c170c708c41dac9275d15a8fff4eca08d52bab71` | 7.2B | `BF16` | 8 |
| `qwen2.5-7b` | `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | 7.6B | `BF16` | 8 |
| `qwen2.5-14b` | `Qwen/Qwen2.5-14B-Instruct` | `cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8` | 14.8B | `BF16` | 8 |
| `qwen2.5-32b` | `Qwen/Qwen2.5-32B-Instruct` | `5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd` | 32.8B | `BF16` | 4 |
| `qwen2.5-72b-nf4` | `Qwen/Qwen2.5-72B-Instruct` | `495f39366efef23836d0cfae4fbe635880d2be31` | 72.7B | `NF4 4-bit` | 4 |

### Pillar 2 — Multi-Seed Pure BF16 LoRA Context Editor (`ultra_p2_multiseed_bf16_lora.py`)
- **Models:** Both `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`) and `Qwen/Qwen2.5-14B-Instruct` (`cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8`).
- **Seeds:** `101`, `202`, `303`.
- **LoRA Config:** Pure `BF16`, `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, all 7 linear modules (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), completion-only cross-entropy loss.
- **Data Lineage Gate:** Runs `verify_freeze.py --lineage-only` and zero-overlap verification against `tmlr_upgrade/external_prose/cases.json` over the disjoint SciGen splits (`112` `train_dev`, `20` `calibration_val`, `44` `sealed_heldout`).
- **4-Arm Held-Out Evaluation:** `direct_stale`, `table_span_mask_rule`, `bf16_lora_editor`, and `oracle_mask_then_revise`, with per-seed paired block tests and across-seed mean/SD/95% CI aggregation.

### Pillar 3 — Disjoint `TabFact` BF16 LoRA Critic (`ultra_p3_tabfact_lora_critic.py`)
- **Model:** `Qwen/Qwen2.5-7B-Instruct` (`a09a35458c702b33eeacc393d103063234e8bc28`), `BF16` LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`), configurable seeds (default `101, 202, 303`).
- **Strict Disjoint Filter:** Blocks every `TabFact` training/validation example matching any of the 200 tables in `tmlr_upgrade/external_verifier/tabfact200_items.json` by raw table ID, normalized stem ID, `csv_sha256`, or normalized table-body hash.
- **Calibration & Zero-Shot Transfer:** Locks probability threshold `tau` strictly on `TabFact` `validation` via Youden's J (`TPR - FPR`), then evaluates zero-shot on:
  1. Human-labeled `TabFact-200` (`200` distinct tables: `111` refuted, `89` entailed).
  2. The `15`-item `RQHU` minimal-pair fixture (`1` clean valid baseline + `14` invalid minimal-pair idioms/denials, including all `12/12` `V5_schema` false acceptances and `2` tracked-predicate controls).

## 3. Offline Preflight & Colab Execution

Run all offline CPU checks from `pilot/study` using relative paths only:

```bash
python colab_ultra_h100/ultra_drive_vault.py --dry-run
python colab_ultra_h100/ultra_p1_h100_scaling.py --dry-run
python colab_ultra_h100/ultra_p2_multiseed_bf16_lora.py --dry-run
python colab_ultra_h100/ultra_p3_tabfact_lora_critic.py --dry-run
python -m unittest colab_ultra_h100/test_ultra_h100.py -v
```

Pass `--study-dir <path>` to any pillar script if running against an external study checkout.

On Google Colab:
1. Open `Colab_Ultra_H100_30TB_Master.ipynb` and select **Runtime -> Change runtime type -> H100 GPU (High-RAM)**.
2. Upload `study_colab_input.zip` to `/content/study_colab_input.zip` or `/content/drive/MyDrive/research_paper_ultra_30tb/study_colab_input.zip`.
3. Execute Steps 1–8 sequentially. Step 8 exports `paper1_ultra_h100_outputs.zip` with `outputs_sha256_manifest.json` to both the 30 TB Drive vault and `/content/paper1_ultra_h100_outputs.zip`.
