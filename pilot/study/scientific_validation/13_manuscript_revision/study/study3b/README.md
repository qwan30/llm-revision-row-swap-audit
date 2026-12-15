# Study 3B reproducibility

Read `protocol.md` for the estimand and design. The local kickoff fixed this question before selecting inputs. Files here record the separate post-R5 extension. The original experiment has its own freeze and outputs.

From the archive's `study/study3b` directory, run:

```sh
python experiment.py check
python ../verify_freeze.py --lineage-only lineage.tsv
python ../verify_freeze.py freeze.json review.json
python experiment.py analyze
```

The first two commands check the paired stimuli and lineage. The third requires the method review supplied by a separate session. The last command requires four complete raw output files. It verifies the method review, code bindings, model IDs, prompt hashes and output hashes before calculating one paired difference per block. Replay on the archived outputs uses CPU only. The reported percentages count the two exact stale score tokens per response. See the protocol for interpretation of incidental mentions.

The build used Python 3.12.10, NumPy 2.3.5, SciPy 1.18.1 and PyArrow 26.0.1. `source.json` records corpus/qrel revisions and input digests. To reproduce substrate generation in a disposable copy, install the original study modules and place those three files in the user's `.cache/beir_cqadupstack/tex` directory. Run `python build_cases.py`. This measures the 1,920 selected query IDs and rebuilds all 32 blocks. Folder contents include derived scalar measurements and query IDs. Source dataset attribution and model licenses are listed in the study's THIRD_PARTY_NOTICES.md.

To repeat generation, use a separate copy with completed output files removed, an approved `review.json`, and the original pinned local model weights and Windows Vulkan llama.cpp build. Set `LOCAL_LLM_ROOT` to a directory containing `llama_bin/llama-server.exe` and the original `models` folder. `python experiment.py run` verifies the frozen sources, backend and checkpoints before submitting prompts to a local loopback server. The local method-review and runtime records distinguish this run from the original R5 estimates.
