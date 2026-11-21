from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

from contracts import scan_for_pii_leaks

HERE = Path(__file__).resolve().parent
DELIVERABLES = HERE / "deliverables"
PAPER = HERE / "paper"
OVERLEAF_DIR = DELIVERABLES / "overleaf-project-files"

CODE_FILES = (
    "contracts.py",
    "ir_baselines.py",
    "difficulty_ladder.py",
    "grade.py",
    "models_adapter.py",
    "run.py",
    "run_v2.py",
    "verifier_v2.py",
    "analyze_v2.py",
    "glm_family_check.py",
    "replay_anonymous.py",
    "plot_v2.py",
    "render_tables_v2.py",
    "package_release.py",
    "test_contracts.py",
    "test_ir_baselines.py",
    "test_grade.py",
    "test_verifier.py",
    "protocol_v2.md",
    "decisions.tsv",
)

TEXT_SUFFIXES = {".py", ".md", ".tex", ".bib", ".csv", ".tsv", ".json", ".txt"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def collect_archive_files() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for name in CODE_FILES:
        src = HERE / name
        if src.exists():
            items.append((src, f"study/{name}"))

    for rel in (
        "evidence/cases.json",
        "evidence/cases_v2.json",
        "evidence/query_scores_v2.csv",
        "evidence/heldout-v2-lock.json",
        "evidence/verifier-fit.json",
        "evidence/verifier_fit_v2.json",
        "evidence/verifier_eval_val_v2.json",
        "evidence/verifier_eval_heldout_v2.json",
        "evidence/scoring/pilot/blind-packet.json",
        "evidence/scoring/pilot/id-labels.json",
        "evidence/scoring/pilot/prose-labels.json",
        "evidence/scoring/heldout/blind-packet.json",
        "evidence/scoring/heldout/id-labels.json",
        "evidence/scoring/heldout/prose-labels.json",
        "literature/related-work.md",
        "literature/citation-check.tsv",
    ):
        src = HERE / rel
        if src.exists():
            items.append((src, f"study/{rel}"))

    for folder_rel in ("evidence/runs_v2", "evidence/scoring_v2", "tables_v2", "paper"):
        root = HERE / folder_rel
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel_str = p.relative_to(HERE).as_posix()
            if "/.build/" in f"/{rel_str}" or p.suffix in {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".pyc"}:
                continue
            if p.name.startswith("raw_"):
                continue
            items.append((p, f"study/{rel_str}"))
    return items


def anonymize_for_double_blind(arcname: str, raw: bytes) -> bytes:
    if arcname == "study/contracts.py":
        text = raw.decode("utf-8")
        anon_block = (
            "PII_PATTERNS = (\n"
            '    re.compile(r"[A-Za-z]:\\\\+Users\\\\+[^\\\\\\s]+", re.I),\n'
            '    re.compile(r"[A-Za-z]:/Users/[^/\\s]+", re.I),\n'
            '    re.compile(r"Redacted\\s+Author\\s+Name", re.I),\n'
            '    re.compile(r"Redacted\\s+Author\\s+ASCII", re.I),\n'
            ")"
        )
        text = re.sub(r"PII_PATTERNS\s*=\s*\(.*?\n\)", lambda _: anon_block, text, count=1, flags=re.S)
        return text.encode("utf-8")
    if arcname == "study/test_contracts.py":
        text = raw.decode("utf-8")
        text = re.sub(
            r'sample = r"warning:[^\n]+"',
            lambda _: r'sample = r"warning: C:\Users\REDACTED\.codex\config.toml and Redacted Author Name"',
            text,
            count=1,
        )
        return text.encode("utf-8")
    return raw


def build_reproducibility_zip(out_zip: Path) -> dict:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    items = collect_archive_files()
    pii_violations = []
    manifest_entries = []

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for src, arcname in sorted(items, key=lambda pair: pair[1]):
            raw = anonymize_for_double_blind(arcname, src.read_bytes())
            if src.suffix.lower() in TEXT_SUFFIXES:
                text = raw.decode("utf-8", errors="replace")
                hits = scan_for_pii_leaks(text)
                if hits:
                    pii_violations.append({"file": arcname, "hits": hits})
            info = zipfile.ZipInfo(arcname, date_time=(2026, 11, 21, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, raw)
            manifest_entries.append({"archive_path": arcname, "bytes": len(raw), "sha256": sha256_bytes(raw)})

        readme = (
            "# Reproducibility Archive: When Similar Results Get Swapped (v2)\n\n"
            "This anonymous double-blind archive contains the complete code, SHA-256 pre-registration lock, "
            "six-dataset BEIR retrieval measurements, 96-block three-rung case manifest, "
            "four-family real open-weights LLM revision logs, independent cross-family blind "
            "adjudication records, 5-verifier arena parameters, statistical analysis scripts, "
            "generated tables, figures, and LaTeX manuscript sources.\n\n"
            "## Double-Blind Anonymization Note\n"
            "All 19 experimental, data, model, grader, verifier, and analysis files in "
            "`study/evidence/heldout-v2-lock.json` match their pre-heldout SHA-256 digests bit-for-bit. "
            "Only `study/contracts.py` and `study/test_contracts.py` have their local host-username and "
            "author-name PII denylist literals replaced with generic user-path patterns so the review "
            "archive contains zero identifying strings (21/21 lock match holds in the unredacted workspace).\n\n"
            "## Deterministic Analysis Replay (No GPU Required)\n"
            "```bash\n"
            "python -m unittest study/test_contracts.py study/test_verifier.py\n"
            "python study/replay_anonymous.py --out study/tables_v2_replay\n"
            "python study/glm_family_check.py\n"
            "python study/render_tables_v2.py --out study/paper/generated\n"
            "python study/plot_v2.py --cases study/evidence/cases_v2.json "
            "--summary study/evidence/runs_v2/sealed_heldout/summary.json --out-dir study/paper/generated\n"
            "```\n\n"
            "## Full LLM Inference Reproduction\n"
            "Download the four pinned Q4_K_M GGUF checkpoints listed in `study/models_adapter.py` "
            "(verified by SHA-256 digest) and run `llama-server` (llama.cpp b12602).\n"
        ).encode("utf-8")
        info = zipfile.ZipInfo("README.md", date_time=(2026, 11, 21, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, readme)

    if pii_violations:
        raise ValueError(f"PII leak detected in reproducibility archive: {pii_violations}")

    return {
        "zip_path": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": sha256_bytes(out_zip.read_bytes()),
        "file_count": len(manifest_entries) + 1,
        "pii_violations": pii_violations,
    }


def build_overleaf_bundle(overleaf_dir: Path, overleaf_zip: Path) -> dict:
    if overleaf_dir.exists():
        shutil.rmtree(overleaf_dir)
    overleaf_dir.mkdir(parents=True, exist_ok=True)
    gen_dest = overleaf_dir / "generated"
    gen_dest.mkdir(parents=True, exist_ok=True)

    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    if scan_for_pii_leaks(main_tex):
        raise ValueError("PII leak detected in paper/main.tex")
    (overleaf_dir / "revision-study.tex").write_text(main_tex, encoding="utf-8", newline="\n")

    refs_bib = (PAPER / "references.bib").read_text(encoding="utf-8")
    if scan_for_pii_leaks(refs_bib):
        raise ValueError("PII leak detected in paper/references.bib")
    (overleaf_dir / "references.bib").write_text(refs_bib, encoding="utf-8", newline="\n")

    for src in sorted((PAPER / "generated").glob("*")):
        if src.is_file():
            shutil.copyfile(src, gen_dest / src.name)
            if src.suffix == ".pdf":
                shutil.copyfile(src, overleaf_dir / src.name)
                if src.name == "gaps.pdf":
                    shutil.copyfile(src, overleaf_dir / "revision-study-gaps.pdf")

    with zipfile.ZipFile(overleaf_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(overleaf_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(overleaf_dir).as_posix()
            raw = p.read_bytes()
            if p.suffix.lower() in TEXT_SUFFIXES and scan_for_pii_leaks(raw.decode("utf-8", errors="replace")):
                raise ValueError(f"PII leak detected in Overleaf file {rel}")
            info = zipfile.ZipInfo(rel, date_time=(2026, 11, 21, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, raw)

    return {
        "overleaf_dir": str(overleaf_dir),
        "overleaf_zip": str(overleaf_zip),
        "overleaf_zip_bytes": overleaf_zip.stat().st_size,
        "overleaf_zip_sha256": sha256_bytes(overleaf_zip.read_bytes()),
        "pii_violations": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", type=Path, default=PAPER / "main.pdf")
    parser.add_argument("--download-pdf", type=Path, default=Path(r"D:\download\research.pdf"))
    args = parser.parse_args()

    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    if args.pdf.exists():
        shutil.copyfile(args.pdf, DELIVERABLES / "revision-study.pdf")
        shutil.copyfile(args.pdf, DELIVERABLES / "when-similar-results-get-swapped.pdf")
        if args.download_pdf is not None:
            backup = args.download_pdf.with_name("research_v1_baseline.pdf")
            if args.download_pdf.exists() and not backup.exists():
                shutil.copyfile(args.download_pdf, backup)
            shutil.copyfile(args.pdf, args.download_pdf)

    repro_info = build_reproducibility_zip(DELIVERABLES / "reproducibility.zip")
    overleaf_info = build_overleaf_bundle(OVERLEAF_DIR, DELIVERABLES / "overleaf-source.zip")
    print(json.dumps({"reproducibility": repro_info, "overleaf": overleaf_info}, indent=2))


if __name__ == "__main__":
    main()
