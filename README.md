# Right Number, Wrong Experiment

Run the commands below in PowerShell from the workspace root.

| Task | Command or location |
| --- | --- |
| Search OpenAlex | `./research-tools/bin/papers.exe work list -s "BEIR benchmark" -n 3` |
| Review prior work | Ask the agent to use `paper-search` or `scoop-check`. See the project instructions for the ResearchStudio script path. |
| Inspect PaperQA options | `pqa --help` |
| Run PaperOrchestra | `./paper-orchestra.ps1 --help`. The launcher adds portable TinyTeX to PATH and enables UTF-8 for the child process. |
| Run CPU benchmark code | `./.venv/Scripts/python.exe`. This environment includes rank-bm25, scikit-learn and PyArrow. |

SciFact comes from the BEIR dataset mirrors at revisions `b3b5335604bf5ee3c4447671af975ea25143d4f5` (corpus and queries) and `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029` (test qrels). Local files are in `datasets/beir/scifact`. Use separate development data if training or tuning a model.

The `research-papers` MCP server is registered in Claude Code, Codex and Gemini CLI. Gemini requires trust for this workspace before it enables project tools. PaperOrchestra requires valid provider credentials. PaperQA answering requires configured generation and embedding models.

ResearchStudio, ARIS, PaperQA and papers are the tools selected for the workflow. The other checkouts in `research-tools` provide reference code or benchmarks.
