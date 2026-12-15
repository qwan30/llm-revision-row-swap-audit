# Phase 3: Cross-Scale & Quantization-Controlled Generalization Protocol (`frontier_v2`)

## Scope & Research Question
Disentangle model scale/architecture from 4-bit quantization (`Q4_K_M`) on stale-value retention across three matched benchmarks (180 sealed held-out prompts per model):
1. **Study 3 Wave 1** (30 blocks x 2 arms: `stale` vs `placeholder` = 60 prompts) — target-slot numeric error and exact stale-seed retention (`study3_scorer.score_passage_v5`).
2. **Study 3C** (30 deconfounded blocks x 2 arms: `present` vs `absent` = 60 prompts) — target-slot stale attribution, exact stale token recurrence, other-panel mentions, and target numeric correctness (`study3c/scorer.py`).
3. **Phase 2 SciGen Free-Form Scientific Prose** (30 distinct arXiv papers x 2 primary arms: `direct_stale` vs `mask_then_revise` = 60 prompts) — target cell recovery, stale donor retention, clean exact recovery, and number-masked ROUGE-L / token F1 (`external_prose/scorer.py`).

## Targets (Owner-Approved Environment Variables)
1. **Local Quantization Control ($0):** `Phi-4-Mini-Instruct` in `Q8_0` (`weights/phi-q8.gguf`, 8-bit quantization, fitting in 6 GB RTX 4050 VRAM) vs archived `Phi-4-Mini-Instruct` `Q4_K_M` under identical decoding (`temp=0, top_k=1, top_p=1, repeat_penalty=1, seed=42, cache_prompt=false`, `max_tokens=160` for Wave 1 & Study 3C, `200` for SciGen).
2. **DeepSeek Hosted API (`DEEPSEEK_API_KEY`):** `deepseek-chat` (and optionally `deepseek-reasoner` if combined cost stays under $3.00 USD).
3. **Google Gemini Hosted API (`GEMINI_API_KEY`):** Vertex AI Express Mode (`AQ.` key prefix) or Gemini Developer API, endpoint and exact returned `modelVersion` snapshot verified via a 1-prompt smoke test before any batch collection.

## Security & Spend Controls
- Zero hardcoded keys, zero `.env` files in repo or archives, zero logged secret headers or query strings.
- Full 180-prompt hosted collection is gated behind explicit `--owner-authorized-full-collection` after reporting Phase 1-2 results, local Q8_0 control results, 1-prompt API smoke-test receipts, and exact token/cost estimates.
