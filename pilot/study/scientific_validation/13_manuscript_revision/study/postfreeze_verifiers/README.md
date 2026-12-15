# Post-freeze verifier comparison

This extension measures factual passage validity on the recorded Results edits from Studies 1–3. It reuses the original author-supervised AI-assisted labels. Both learned checkers see the same scoped document and decontextualized sentences. A passage receives its lowest sentence support score. The hybrid also requires acceptance by the base schema gate with `pre_audit_locked=True`. Code, scores and cutoffs belong to this extension. The R5 study locks retain their original meaning.

## Replay from recorded scores

From the release's study directory run the following commands. The first regenerates the 1,046 arena inputs plus a valid base passage and 14 invalid mutations. The second checks the fixed calibration operating points and regenerates decisions, summary counts, weighted rates and the appendix input. The third checks artifact hashes against the recorded receipt.

~~~sh
python postfreeze_verifiers/bespoke.py prepare
python postfreeze_verifiers/replay.py
python postfreeze_verifiers/verify.py
~~~

`inputs.json` includes each arena ID, evidence document, sentences, full passage, original AI-assisted factual gold, sampling weight, cohort and base schema decision. The 133 calibration passages use the same inverse-probability weights as R5. The weighted unseen S1 analysis uses its 1,648-passage target population. S2C and S3 have unit weights. The 80 prior-inspected S1 examples remain a separate diagnostic cohort. The 14 invalid hand-selected mutations comprise 12 previously accepted failures and two already-rejected controls. A 15th, unmodified true passage measures rejection of the common base text.

`bespoke_scores.jsonl` records the top five first-token log probabilities, response, model and prompt digests, token count and time for each distinct sentence prompt. Identical prompt text maps to the same score. Inference starts with a true and a false color claim as backend controls. The calibration rule maximizes weighted Youden's J over the published grid from 0.010 through 0.990 in steps of 0.001, taking the upper middle of tied optima. The passage cutoff is locked from the 133 calibration items before other cohorts are processed. Each hybrid reuses its semantic component's threshold. A missing score or an incomplete join aborts evaluation.

## Local inference

The Bespoke scorer uses the system, user and InternLM2 chat prompts from the MiniCheck implementation. It sums the full-vocabulary softmax probabilities of case-insensitive `Yes` among the top five first-token candidates without rescaling the five probabilities and takes the minimum across sentences. It runs one deterministic generated token per unique prompt. The 2,048-token runtime context is checked on every response for truncation. There is no chunking on this evaluation. The software build and the loaded model digest are checked at startup. [Scoring implementation](https://github.com/Liyan06/MiniCheck/blob/b58b9fa69acbd1015ec970fa65dd752413a053d2/minicheck/inference.py) · [Chat template](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B/blob/1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8/tokenizer_config.json)

The original Bespoke model by Bespoke Labs is licensed CC BY-NC 4.0. The original Hugging Face revision consulted is `1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8`. Inference here uses the Ollama library's distributed Q4_K_M GGUF blob (4,712,802,816 bytes) with SHA-256 `78b0a71988a541f68f360986abbc7e8213e734b85f3553225993e0391a56dbef`. The original model card and Ollama registry are separate provenance records. Model weights are distributed by their hosts. [Model card and license](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B/tree/1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8) · [Ollama model](https://ollama.com/library/bespoke-minicheck:7b)

Download the indicated blob, verify its digest and start llama.cpp build `b12602-418fe97b5` on localhost. Substitute the Vulkan device corresponding to the RTX 4050 reported by `llama-server --list-devices`. The reference laptop used Vulkan2. Run scoring against the server and then replay. For a fresh inference comparison, make a disposable copy of the study tree. In that copy, move bespoke_scores.jsonl to a separate comparison directory before starting the scorer. The scorer resumes from any rows already in this file. Retain the published copy and its receipt for comparison.

~~~sh
curl -fL -o Bespoke-MiniCheck-7B-Q4_K_M.gguf https://registry.ollama.ai/v2/library/bespoke-minicheck/blobs/sha256:78b0a71988a541f68f360986abbc7e8213e734b85f3553225993e0391a56dbef
llama-server -m Bespoke-MiniCheck-7B-Q4_K_M.gguf --device Vulkan2 -ngl 99 -fa on -b 256 -ub 128 --ctx-size 2048 --parallel 1 --host 127.0.0.1 --port 18167 --no-warmup --no-webui
python postfreeze_verifiers/bespoke.py score
python postfreeze_verifiers/replay.py
~~~

The scoped MiniCheck-DeBERTa cache for the main cohorts is `evidence/verifiers_v5/minicheck_scoped_decontext_v5.json`. Only the 15 challenge passages require new DeBERTa scores. The pinned model revision is `2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb` with original weight SHA-256 `32ced784f4831d5f324a072e43b96d4072cac4bf41042bc42243605ffbbccbdf`. The challenge run uses the published worker in CPU mode. Actual package versions are in the run receipt. [DeBERTa MiniCheck](https://huggingface.co/lytang/MiniCheck-DeBERTa-v3-Large/tree/2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb)

~~~sh
python minicheck_worker.py --input postfreeze_verifiers/scoped_challenge_inputs.json --output postfreeze_verifiers/scoped_challenge_scores.json --device cpu --batch-size 1
~~~
