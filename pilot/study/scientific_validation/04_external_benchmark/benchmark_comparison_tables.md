# External comparative evidence

## A. Published results

| Study | Metric in original task | Source |
|---|---|---|
| FRUIT | EDIT5 UpdateROUGE-L 39.6, oracle-control variant 50.2 | [Table 7](https://aclanthology.org/2022.naacl-main.269.pdf) |
| TabFaith | STAF Pearson r .94 ToTTo / .88 enterprise; GPT-4o ToTTo STAF .649 → .793 after CAVE | [Tables 2–3](https://aclanthology.org/2026.surgellm-1.21.pdf) |

## B. Reproduced or adapted baselines

| Method | Present tokens | Absent tokens | Measurement |
|---|---:|---:|---|
| Prompt-based lookup | 0/60 | 0/60 | New deterministic evaluation |
| Copy supplied draft | 60/60 | 60/60 | New deterministic evaluation |
| Local Bespoke-MiniCheck-7B Q4 | 37/48 correct | — | Fresh inference on held-out TabFact slice |

## C. Matched IR editing

| Fixed model | Present | Absent | Difference, pp |
|---|---:|---:|---:|
| Qwen2.5-7B | 32/60 | 0/60 | +53.33 |
| Llama-3.1-8B | 28/60 | 0/60 | +46.67 |
| Mistral-7B | 43/60 | 30/60 | +21.67 |
| Phi-4-mini | 33/60 | 16/60 | +28.33 |

## D. Cross-dataset verification

| TabFact rule | Correct/48 | False accepts/26 | False rejects/22 |
|---|---:|---:|---:|
| Always entailed | 22 | 26 | 0 |
| Bespoke .631 | 37 | 0 | 11 |
| Bespoke .500 | 38 | 2 | 8 |

## E. Reliability and cost on Study 3

| Method | False accepts/206 | False rejects/154 | Resource |
|---|---:|---:|---|
| Schema | 0 | 1 | CPU rules |
| Scoped MiniCheck | 27 | 2 | Natural-language inference |
| Bespoke | 10 | 4 | Q4 7B |
| Schema + Scoped | 0 | 3 | Both stages |
| Schema + Bespoke | 0 | 5 | Both stages |

All five rows have full item coverage and share AI-assisted labels. Comparable end-to-end latency per item is unavailable. In the separate editing experiment mean per-request capture time was 2.09 s present and 2.24 s absent. Neither CPU replay time nor time for a different model/task is an estimate of verifier latency. Additional paid API cost was zero.

## F. Contribution comparison

| Work | Independent variable or task | Observable outcome |
|---|---|---|
| FRUIT | Update Wikipedia text given new evidence | Reference overlap for edits |
| TabFaith | Detect, align and repair summary claims | Human metric correlation / STAF |
| Owusu & Feldman | Prime quantitative estimation | Shift in estimates |
| Alfaqeeh et al. | Audit numbers in agent-written papers | Evidence provenance |
| This study | Substitute draft values or two displayed distractor cells | Non-correct target slots and literal recurrence in separate experiments |
