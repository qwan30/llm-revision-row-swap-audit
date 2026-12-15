**Overall WARN.** No reproduced defect overturns Study 3’s primary **+43.75 pp** effect.

- **A — Ground truth: WARN.** Numeric targets come from released table rows. Verifier gold is author-adjudicated dual-LLM reference data; unsupported “significantly improved/outperformed” passages remain labeled clean.
- **B — Normalization: PASS, inspected paths.** S3 denominators include all scheduled claims; nDCG uses qrel-derived ideal DCG.
- **C — Results: WARN.** All 240 Wave 1 prompts, output hashes, scores, and primary statistics match. The separately verified Seed-column substitution should distinguish the frozen **+53.75 pp** contrast from the extension’s **+55.83 pp** endpoint.
- **D — Dead code: PASS, primary path.** Frozen runner invokes the analyzer; analyzer invokes the scorer. Auxiliary functions were not exhaustively audited.
- **E — Scope: WARN.** Findings support four fixed Q4 checkpoints editing short IR templates. R5 appropriately qualifies Wave 2 and between-block position comparisons.
- **F — Evaluation type:** dataset-qrel retrieval substrate; controlled templated editing with deterministic table references; AI-assisted author-adjudicated verifier evaluation, **not independent human evaluation**.

Additional minor defect: protocol order seed `20261124` differs from actual `2026112499`; recorded orders match the latter **240/240**, versus **96/240** for the declared seed.

**Scope:** supplied PDF/archive only; offline primary replay and targeted provenance/gold inspection. No inference, network calls, or workspace edits.
