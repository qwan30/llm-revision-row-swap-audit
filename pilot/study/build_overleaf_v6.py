"""Build a standalone, double-blind Overleaf source ZIP for the v6 TMLR manuscript."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import deque
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from package_release import DEFAULT_FORBIDDEN_IDENTITY_SHA256, load_author_identity, resolve_tex_binary
from package_release_v6 import BLOCKED, SECRET
from verify_release import (
    extract_identity_candidate_hashes,
    hash_identity_terms,
    inspect_pdf_bytes,
    scan_text_for_host_pii,
)

DEFAULT_PAPER_V6 = HERE / "paper_v6"
DEFAULT_LEGACY_PAPER = HERE / "paper"
DEFAULT_OUTPUT_ZIP = HERE / "deliverables_v6" / "overleaf-v6-double-blind.zip"

LEGACY_REF_RE = re.compile(r"\.\./paper/([^\s}%\"']+)")
LEGACY_PREFIX = "../paper/"
TARGET_PREFIX = "legacy_paper/"
TEX_EXTENSIONS = (".tex", ".pdf", ".png", ".jpg", ".jpeg", ".eps")
ROOT_SOURCE_SUFFIXES = frozenset({".tex", ".bib", ".sty", ".bst", ".txt", ".cls", ".cfg", ".def"})
GENERATED_ALLOWED_SUFFIXES = frozenset({".tex", ".pdf", ".png", ".jpg", ".jpeg", ".eps"})
TEXT_CHECK_SUFFIXES = frozenset({
    ".tex", ".bib", ".sty", ".bst", ".txt", ".cls", ".cfg", ".def", ".md", ".py", ".json", ".csv", ".tsv",
})
REQUIRED_ROOT_FILES = ("main.tex", "references.bib", "tmlr.sty", "tmlr.bst")
IGNORED_USERNAMES = frozenset({"root", "user", "admin", "runner", "ubuntu", "system"})
ZIP_TIMESTAMP = (2026, 12, 2, 0, 0, 0)
SOURCE_DATE_EPOCH = "1796169600"


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def strip_tex_comments(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def extract_legacy_refs(tex_text: str) -> list[str]:
    cleaned = strip_tex_comments(tex_text)
    seen: set[str] = set()
    ordered: list[str] = []
    for match in LEGACY_REF_RE.finditer(cleaned):
        raw_rel = match.group(1).strip()
        if raw_rel and raw_rel not in seen:
            seen.add(raw_rel)
            ordered.append(raw_rel)
    return ordered


def resolve_legacy_file(rel: str, legacy_root: Path) -> tuple[Path, str]:
    posix = PurePosixPath(rel)
    if posix.is_absolute() or "\\" in rel or ":" in rel or ".." in posix.parts:
        raise ValueError(f"Unsafe legacy paper reference: {rel}")
    legacy_resolved = legacy_root.resolve()
    candidates = [rel]
    if not posix.suffix:
        candidates.extend(f"{rel}{ext}" for ext in TEX_EXTENSIONS)
    for cand in candidates:
        disk_path = (legacy_resolved / cand).resolve()
        if not disk_path.is_relative_to(legacy_resolved):
            raise ValueError(f"Legacy paper reference escapes directory: {rel}")
        if disk_path.is_file():
            rel_posix = disk_path.relative_to(legacy_resolved).as_posix()
            return disk_path, rel_posix
    raise FileNotFoundError(f"Missing legacy paper dependency referenced as ../paper/{rel}")


def rewrite_legacy_paths(tex_text: str) -> str:
    return tex_text.replace(LEGACY_PREFIX, TARGET_PREFIX)


def default_host_usernames() -> list[str]:
    names: list[str] = []
    for key in ("USERNAME", "USER"):
        val = (os.environ.get(key) or "").strip()
        if val and len(val) >= 3 and val.lower() not in IGNORED_USERNAMES and val not in names:
            names.append(val)
    return names


def default_forbidden_hashes() -> set[str]:
    merged = set(DEFAULT_FORBIDDEN_IDENTITY_SHA256)
    ident, has_local = load_author_identity()
    if has_local:
        merged.update(hash_identity_terms(ident.get("forbidden_identity_terms", [])))
    return merged


def validate_member_payload(
    arcname: str,
    raw: bytes,
    *,
    usernames: list[str],
    forbidden_hashes: set[str],
) -> None:
    posix = PurePosixPath(arcname)
    if (
        posix.is_absolute()
        or "\\" in arcname
        or ":" in arcname
        or ".." in posix.parts
        or any(part.startswith(".") or part.lower() in BLOCKED for part in posix.parts)
        or posix.suffix.lower() in {".gguf", ".pyc", ".safetensors", ".key", ".pem"}
    ):
        raise ValueError(f"Unsafe Overleaf archive member: {arcname}")
    if SECRET.search(raw):
        raise ValueError(f"Secret pattern detected in Overleaf archive member: {arcname}")

    suffix = posix.suffix.lower()
    upper_name = posix.name.upper()
    if suffix == ".pdf":
        text = inspect_pdf_bytes(raw)["text"]
    elif suffix in TEXT_CHECK_SUFFIXES or upper_name.startswith(("LICENSE", "README", "NOTICE", "COPYING")):
        text = raw.decode("utf-8", errors="replace")
    else:
        return

    pii_hits = scan_text_for_host_pii(text, usernames)
    if pii_hits:
        raise ValueError(f"Host PII detected in {arcname}: {pii_hits[:3]}")
    matched_hashes = sorted(forbidden_hashes & extract_identity_candidate_hashes(text))
    if matched_hashes:
        raise ValueError(f"Double-blind identity hash detected in {arcname}: sha256:{matched_hashes[0][:12]}")
    if suffix == ".tex" and LEGACY_PREFIX in text:
        raise ValueError(f"Unrewritten {LEGACY_PREFIX} reference remained in {arcname}")


def collect_overleaf_members(
    paper_v6_dir: Path = DEFAULT_PAPER_V6,
    legacy_paper_dir: Path = DEFAULT_LEGACY_PAPER,
) -> dict[str, bytes]:
    paper_root = paper_v6_dir.resolve()
    legacy_root = legacy_paper_dir.resolve()
    if not paper_root.is_dir():
        raise FileNotFoundError(f"paper_v6 directory not found: {paper_root}")
    for req in REQUIRED_ROOT_FILES:
        if not (paper_root / req).is_file():
            raise FileNotFoundError(f"Required Overleaf root source missing: {req}")

    members: dict[str, bytes] = {}
    tex_queue: deque[tuple[str, str]] = deque()

    for path in sorted(paper_root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(paper_root)
        if any(part.startswith(".") or part.lower() in BLOCKED for part in rel.parts):
            continue
        rel_posix = rel.as_posix()
        suffix = path.suffix.lower()
        in_generated = len(rel.parts) >= 2 and rel.parts[0] == "generated_v6"
        if in_generated:
            if suffix not in GENERATED_ALLOWED_SUFFIXES:
                continue
        else:
            if suffix not in ROOT_SOURCE_SUFFIXES:
                continue
        raw = path.read_bytes()
        if suffix == ".tex":
            original_text = raw.decode("utf-8")
            tex_queue.append((rel_posix, original_text))
            raw = rewrite_legacy_paths(original_text).encode("utf-8")
        members[rel_posix] = raw

    visited_legacy: set[str] = set()
    while tex_queue:
        _, tex_text = tex_queue.popleft()
        for ref in extract_legacy_refs(tex_text):
            disk_path, legacy_rel = resolve_legacy_file(ref, legacy_root)
            if legacy_rel in visited_legacy:
                continue
            visited_legacy.add(legacy_rel)
            arcname = f"{TARGET_PREFIX}{legacy_rel}"
            raw = disk_path.read_bytes()
            if disk_path.suffix.lower() == ".tex":
                nested_text = raw.decode("utf-8")
                tex_queue.append((arcname, nested_text))
                raw = rewrite_legacy_paths(nested_text).encode("utf-8")
            members[arcname] = raw

    return members


def build_overleaf_zip(
    output_zip: Path = DEFAULT_OUTPUT_ZIP,
    *,
    paper_v6_dir: Path = DEFAULT_PAPER_V6,
    legacy_paper_dir: Path = DEFAULT_LEGACY_PAPER,
    extra_usernames: list[str] | None = None,
    extra_forbidden_hashes: set[str] | None = None,
) -> dict:
    usernames = list(dict.fromkeys([*default_host_usernames(), *(extra_usernames or [])]))
    forbidden_hashes = default_forbidden_hashes() | set(extra_forbidden_hashes or ())
    members = collect_overleaf_members(paper_v6_dir=paper_v6_dir, legacy_paper_dir=legacy_paper_dir)

    output_path = output_zip.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output_path.parent) as staging:
        tmp_zip = Path(staging) / output_path.name
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as bundle:
            for arcname in sorted(members):
                raw = members[arcname]
                validate_member_payload(
                    arcname,
                    raw,
                    usernames=usernames,
                    forbidden_hashes=forbidden_hashes,
                )
                info = zipfile.ZipInfo(arcname, date_time=ZIP_TIMESTAMP)
                bundle.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        tmp_zip.replace(output_path)

    legacy_members = sorted(name for name in members if name.startswith(TARGET_PREFIX))
    return {
        "zip_path": str(output_path),
        "zip_bytes": output_path.stat().st_size,
        "zip_sha256": sha256_file(output_path),
        "file_count": len(members),
        "legacy_file_count": len(legacy_members),
    }


def _find_latex_errors(log_text: str) -> list[str]:
    errors: list[str] = []
    for line in log_text.splitlines():
        if (
            line.startswith("! ")
            or "LaTeX Error:" in line
            or "Fatal error occurred" in line
            or "Emergency stop" in line
        ):
            errors.append(line.strip())
    return errors


def _find_undefined_warnings(log_text: str) -> list[str]:
    warnings: list[str] = []
    for line in log_text.splitlines():
        if (
            "LaTeX Warning: Reference" in line
            or "LaTeX Warning: Citation" in line
            or "There were undefined references" in line
            or "Rerun to get" in line
        ):
            warnings.append(line.strip())
    return warnings


def verify_compile_zip(
    zip_path: Path,
    *,
    pdflatex_bin: str | None = None,
    bibtex_bin: str | None = None,
    extra_usernames: list[str] | None = None,
    extra_forbidden_hashes: set[str] | None = None,
) -> dict:
    pdflatex = pdflatex_bin or resolve_tex_binary("pdflatex")
    bibtex = bibtex_bin or resolve_tex_binary("bibtex")
    if not shutil.which(pdflatex) and not Path(pdflatex).is_file():
        raise RuntimeError(f"pdflatex binary not found: {pdflatex}")
    if not shutil.which(bibtex) and not Path(bibtex).is_file():
        raise RuntimeError(f"bibtex binary not found: {bibtex}")

    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(
        TZ="UTC",
        SOURCE_DATE_EPOCH=SOURCE_DATE_EPOCH,
        FORCE_SOURCE_DATE="1",
        PYTHONUTF8="1",
    )

    usernames = list(dict.fromkeys([*default_host_usernames(), *(extra_usernames or [])]))
    forbidden_hashes = default_forbidden_hashes() | set(extra_forbidden_hashes or ())

    with tempfile.TemporaryDirectory(prefix="overleaf-v6-compile-") as tmp:
        workspace = Path(tmp).resolve() / "project"
        workspace.mkdir()
        with zipfile.ZipFile(zip_path, "r") as bundle:
            for item in bundle.infolist():
                dest = (workspace / item.filename).resolve()
                if not dest.is_relative_to(workspace):
                    raise ValueError(f"Archive member escapes extraction directory: {item.filename}")
            bundle.extractall(workspace)

        compile_cmd = [pdflatex, "-interaction=batchmode", "-halt-on-error", "main.tex"]
        steps = [compile_cmd, [bibtex, "main"], compile_cmd, compile_cmd, compile_cmd]
        for idx, cmd in enumerate(steps, 1):
            proc = subprocess.run(
                cmd,
                cwd=str(workspace),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            if proc.returncode != 0:
                log_path = workspace / "main.log"
                log_tail = ""
                if log_path.is_file():
                    log_tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
                raise RuntimeError(
                    f"Compile step {idx} failed ({' '.join(cmd)}, rc={proc.returncode}):\n{proc.stdout}\n{log_tail}"
                )

        log_text = (workspace / "main.log").read_text(encoding="utf-8", errors="replace")
        latex_errors = _find_latex_errors(log_text)
        if latex_errors:
            raise RuntimeError(f"LaTeX errors detected in main.log: {latex_errors[:5]}")
        undef_warnings = _find_undefined_warnings(log_text)
        if undef_warnings:
            raise RuntimeError(f"Undefined references/citations in main.log: {undef_warnings[:5]}")

        pdf_path = workspace / "main.pdf"
        if not pdf_path.is_file():
            raise RuntimeError("Compiled main.pdf missing after pdflatex passes")
        pdf_raw = pdf_path.read_bytes()
        if not pdf_raw.startswith(b"%PDF-"):
            raise RuntimeError("Compiled main.pdf lacks %PDF- header")
        pdf_info = inspect_pdf_bytes(pdf_raw)
        if pdf_info["pages"] <= 0:
            raise RuntimeError("Compiled main.pdf contains 0 pages")
        pdf_pii = scan_text_for_host_pii(pdf_info["text"], usernames)
        if pdf_pii:
            raise ValueError(f"Host PII detected in compiled main.pdf: {pdf_pii[:3]}")
        matched_hashes = sorted(forbidden_hashes & extract_identity_candidate_hashes(pdf_info["text"]))
        if matched_hashes:
            raise ValueError(f"Double-blind identity hash detected in compiled main.pdf: sha256:{matched_hashes[0][:12]}")

        overfull_count = sum(1 for ln in log_text.splitlines() if "Overfull \\hbox" in ln)
        return {
            "compiled": True,
            "latex_errors": 0,
            "undefined_warnings": 0,
            "overfull_hbox_count": overfull_count,
            "pages": pdf_info["pages"],
            "min_rendered_font_pt": pdf_info["min_rendered_font_pt"],
            "pdf_bytes": len(pdf_raw),
            "pdf_sha256": sha256_bytes(pdf_raw),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_ZIP)
    parser.add_argument("--paper-dir", type=Path, default=DEFAULT_PAPER_V6)
    parser.add_argument("--legacy-paper-dir", type=Path, default=DEFAULT_LEGACY_PAPER)
    parser.add_argument("--verify-compile", action="store_true")
    parser.add_argument("--pdflatex", type=str, default=None)
    parser.add_argument("--bibtex", type=str, default=None)
    args = parser.parse_args()

    summary = build_overleaf_zip(
        output_zip=args.output,
        paper_v6_dir=args.paper_dir,
        legacy_paper_dir=args.legacy_paper_dir,
    )
    if args.verify_compile:
        summary["compile_check"] = verify_compile_zip(
            Path(summary["zip_path"]),
            pdflatex_bin=args.pdflatex,
            bibtex_bin=args.bibtex,
        )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
