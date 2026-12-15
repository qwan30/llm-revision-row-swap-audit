# Third-Party Licenses, Dataset Terms of Use, and Model Provenance

This companion reproducibility archive relies on publicly available information-retrieval benchmarks, open-weight language models, third-party GGUF quantizations, a pretrained NLI checkpoint, and open-source LaTeX style files. No raw BEIR or StackExchange document/query texts are redistributed in this archive; only query IDs, SHA-256 checksums, derived scalar retrieval metrics (`nDCG@10`, `MRR@10`, `Recall@100`), short experimental Results paragraphs, and evaluation metadata are included.

**Built with Llama.** Portions of the cached generation, verification, and blind dual-family rubric outputs in this archive were produced locally with `Meta-Llama-3.1-8B-Instruct` (`Q4_K_M`) and are distributed in accordance with the Meta Llama 3.1 Community License Agreement (`https://www.llama.com/llama3_1/license/`).

## 1. Information Retrieval Datasets (6 BEIR Benchmarks + 12 `CQADupStack` Subforums)

### 1.1 Study 1 Benchmarks (`BeIR/*` Pinned Revisions)

| Benchmark | Pinned Corpus Commit / Qrels Commit | Upstream License | Attribution & Redistribution Notes |
|---|---|---|---|
| **SciFact** (Wadden et al., EMNLP 2020) | `b3b5335604bf5ee3c4447671af975ea25143d4f5` / `2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029` | **CC BY 4.0** (upstream dataset; ODC-By 1.0 in AI2 S2ORC) | Attribution required; scalar metrics only. |
| **NFCorpus** (Boteva et al., ECIR 2016) | `b5026a0e96e8a7ac4f95f482a596389289d46269` / `a451b3b26d3ae1358f259c1a3a4dd61fcea35a65` | **Academic / Non-Commercial Terms of Use** (StatNLP Group, Heidelberg University) | Research use under Heidelberg StatNLP Terms (`https://www.cl.uni-heidelberg.de/statnlpgroup/nfcorpus/#terms-of-use`). |
| **ArguAna** (Wachsmuth et al., ACL 2018) | `9bcf8fc0320c4e3860e25b8b85fa205fcdd7078f` / `ae5468c6f1c198109a8af5f0d4dc58bd18b6fea7` | **CC BY 4.0** | Attribution required; scalar metrics only. |
| **FiQA** (Maia et al., WWW 2018) | `979c7a7cb5ccc6ca009792241fa1250b98055dd` / `252958f2d646e22cab6d0c72dd3f0d5de6d0655a` | **Public Academic Challenge Research Release** (WWW'18 Financial Opinion Mining & QA via BEIR) | Non-personal public financial QA benchmark packaged in BEIR (Thakur et al., NeurIPS 2021). |
| **SCIDOCS** (Cohan et al., ACL 2020) | `acebceec772628c6679d76d6cff30ad517d17f4e` / `735ea1048e37b1ebce14c6dc3d33a5edaf66d3dc` | **CC BY 4.0** (`allenai/scidocs` upstream); **CC BY-SA 4.0** (`BeIR/scidocs` redistribution) | Derived scalar artifacts shared compatibly under CC BY-SA 4.0. |
| **Quora** (Iyer et al., 2017) | `54934c6ffc800b0928b057f047315b5d1a1d71d8` / `7906857d63e4b4d41fd16c954c929c3ff3c580d9` | **Quora Public Duplicate-Question Research Terms** (Academic / Non-Commercial via BEIR) | Public academic research release packaged in BEIR; no raw question text redistributed. |

### 1.2 Study 2 & Study 3 `CQADupStack` StackExchange Subforums (`BeIR/cqadupstack`)

All twelve `CQADupStack` subforums (Hoogeveen et al., ADCS 2015) are pinned at Hugging Face `BeIR/cqadupstack` corpus commit `e84b7220ce5a4e6c49aeb568983b0ec5a7584c2c` and qrels commit `13595a9f221256a9a21e91c8b0fed3563382b6a7` under **CC BY-SA 4.0** (StackExchange Network terms; derived scalar artifacts shared compatibly under CC BY-SA 4.0):

| Study | Subforum (`Dataset`) | Corpus Docs / Eval Queries | File SHA-256 Prefixes (`corpus` / `queries` / `qrels_test`) | License |
|---|---|---:|---|---|
| **Study 2** | `physics` (`CQADupStack-Physics`) | 38,316 / 900 | `e130a791d68e` / `064a126912aa` / `3550c476a608` | **CC BY-SA 4.0** |
| **Study 2** | `stats` (`CQADupStack-Stats`) | 42,269 / 652 | `6ab4f4ac6333` / `c7c69b410ee2` / `819b62de1d83` | **CC BY-SA 4.0** |
| **Study 2** | `mathematica` (`CQADupStack-Mathematica`) | 16,705 / 804 | `6442de2833ba` / `78ca3ee7dea6` / `328d123124f9` | **CC BY-SA 4.0** |
| **Study 2** | `tex` (`CQADupStack-TeX`) | 68,184 / 900 | `8a74ec254c98` / `56cd33284d76` / `ec6952e95a54` | **CC BY-SA 4.0** |
| **Study 2** | `gis` (`CQADupStack-GIS`) | 37,637 / 885 | `c7c0dfe16917` / `a0c06872d505` / `45a27e08f237` | **CC BY-SA 4.0** |
| **Study 2** | `programmers` (`CQADupStack-Programmers`) | 32,176 / 876 | `b8eefa212252` / `106ba4777034` / `ed69afa873c6` | **CC BY-SA 4.0** |
| **Study 3** | `android` (`CQADupStack-Android`) | 22,998 / 699 | `bd6a1bcf27e8` / `7953481aa6b6` / `8965c2259e76` | **CC BY-SA 4.0** |
| **Study 3** | `english` (`CQADupStack-English`) | 40,221 / 900 | `1b8a14acc4a2` / `350f89d64998` / `d9377c26abd5` | **CC BY-SA 4.0** |
| **Study 3** | `gaming` (`CQADupStack-Gaming`) | 45,301 / 900 | `ef92a072759e` / `f1b84faced35` / `a39736b2be1c` | **CC BY-SA 4.0** |
| **Study 3** | `unix` (`CQADupStack-Unix`) | 47,382 / 900 | `7bd20096c9ca` / `51032d3c2ed3` / `a7bd24ce081b` | **CC BY-SA 4.0** |
| **Study 3** | `webmasters` (`CQADupStack-Webmasters`) | 17,405 / 506 | `0096d7030a73` / `ec7547160ea9` / `6b56b9ff5ee6` | **CC BY-SA 4.0** |
| **Study 3** | `wordpress` (`CQADupStack-WordPress`) | 48,605 / 541 | `718cc2b05619` / `cb712339a391` / `bfd319c103ea` | **CC BY-SA 4.0** |

## 2. Open-Weight LLM Checkpoints, GGUF Quantizations, and External NLI Verifier

All four `Q4_K_M` GGUF files were quantized and distributed on Hugging Face by **`bartowski`** from the official upstream instruction-tuned checkpoints and verified locally by full-file SHA-256 digest before every run:

| Artifact | Upstream Base Model | GGUF Repository & File (`bartowski/*-GGUF`) | License | Pinned Revision / Full SHA-256 Digest |
|---|---|---|---|---|
| **Qwen2.5-7B-Instruct** | `Qwen/Qwen2.5-7B-Instruct` | `bartowski/Qwen2.5-7B-Instruct-GGUF` (`Qwen2.5-7B-Instruct-Q4_K_M.gguf`) | **Apache-2.0** | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423` |
| **Llama-3.1-8B-Instruct** | `meta-llama/Llama-3.1-8B-Instruct` | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF` (`Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`) | **Meta Llama 3.1 Community License** (`https://www.llama.com/llama3_1/license/`) | `7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c` ("Built with Llama") |
| **Mistral-7B-Instruct-v0.3** | `mistralai/Mistral-7B-Instruct-v0.3` | `bartowski/Mistral-7B-Instruct-v0.3-GGUF` (`Mistral-7B-Instruct-v0.3-Q4_K_M.gguf`) | **Apache-2.0** | `1270d22c0fbb3d092fb725d4d96c457b7b687a5f5a715abe1e818da303e562b6` |
| **Phi-4-Mini-Instruct** | `microsoft/Phi-4-mini-instruct` | `bartowski/microsoft_Phi-4-mini-instruct-GGUF` (`microsoft_Phi-4-mini-instruct-Q4_K_M.gguf`) | **MIT** | `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2` |
| **MiniCheck-DeBERTa-v3-Large** | `lytang/MiniCheck-DeBERTa-v3-Large` | Hugging Face Safetensors (Tang et al., EMNLP 2024) | **MIT** | HF Commit `2f2d01a54fa022a7ffadb76260e1ea8bc88c82bb` |
| **llama.cpp** | `ggml-org/llama.cpp` | `llama-server` local inference binary | **MIT** | Build `b12602` (Vulkan backend) |

## 3. LaTeX Style Files
- Official `*ACL` Style Files (`acl.sty`, `acl_natbib.bst`, Association for Computational Linguistics, `https://github.com/acl-org/acl-style-files`).

## Bespoke-MiniCheck-7B verifier extension

Bespoke Labs distributes the model under CC BY-NC 4.0. The supplementary evaluation used the Ollama Q4_K_M conversion, SHA-256 78b0a71988a541f68f360986abbc7e8213e734b85f3553225993e0391a56dbef. The archive contains derived scores and receipts. Model weights are available from the distributor. [Bespoke Labs model card and license](https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B/tree/1ed7786bcda3fa1dc35f7c4ed9e3f36b785d33b8) · [Ollama distribution](https://ollama.com/library/bespoke-minicheck:7b)

TabFact statements and tables in validation/04_external_benchmark/cross_dataset/tabfact_items.json derive from Wenhu Chen et al., TabFact (ICLR 2020), https://tabfact.github.io/about.html , CC BY 4.0. Selected tables were linearized and paired with one original statement. Source commit 2ab782ba42b5808076ac91fec846473aa5315a79. No model weights are included.

## SciGen scientific tables and prose

Nafise Sadat Moosavi, Andreas Rücklé, Dan Roth and Iryna Gurevych released SciGen (2021) through UKPLab. The archived split files come from commit `e4c169d910c076bbe5fd2e90e7c809d8ae2f7227`. The dataset and the adapted drafts and prompt fixtures are distributed under CC BY-NC-SA 4.0. The study selected passages and used values from other rows or placeholders to modify the drafts. [UKPLab/SciGen](https://github.com/UKPLab/SciGen/tree/e4c169d910c076bbe5fd2e90e7c809d8ae2f7227) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)

From the archive root, `study/tmlr_upgrade/external_prose/cases.json` identifies each selected article by title and arXiv ID and records its source file and item ID. The six source-file checksums are in `study/tmlr_upgrade/external_prose/source.json`.

## TMLR manuscript template

The Transactions on Machine Learning Research template is distributed under Apache License 2.0. The complete upstream license is at `study/paper_v6/LICENSE-TMLR-template.txt` relative to the archive root. Hugo Larochelle and Fabian Pedregosa adapted the LaTeX style from the ICLR and JMLR macros. [JmlrOrg/tmlr-style-file](https://github.com/JmlrOrg/tmlr-style-file)

Two bundled files carry their own notices. The `tmlr.bst` header credits Hal Daumé III and Patrick W. Daly, names J. Fürnkranz as a contributor, and specifies the LaTeX Project Public License version 1 or later. The `fancyhdr.sty` header credits Pieter van Oostrum and specifies the LaTeX Project Public License version 1.3 or later. Both files are in `study/paper_v6/`.
