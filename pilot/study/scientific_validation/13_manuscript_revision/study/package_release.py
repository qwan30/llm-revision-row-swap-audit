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
from pathlib import Path

from contracts import scan_for_pii_leaks
import sync_analysis_audit
from verify_release import validate_review_receipt

HERE = Path(__file__).resolve().parent
DELIVERABLES = HERE / "deliverables"
PAPER = HERE / "paper"
EVIDENCE = HERE / "evidence"

DEFAULT_FORBIDDEN_IDENTITY_SHA256 = (
    "914a4395a769e446e13c0a3cb989282cf630b9dcf7df8a2dab2fe8a0e4708164",
    "86f1739b02f445ce3c5f34cd8df6a69c08c5c10b7b5b83697a402881d40aa359",
    "9fd947f6d617dd43350c0d43da37c86542b07ebbc22f8ad85a6775818de2220a",
    "ec7833c4694db5a1d454dd39f324d77b089e89117e4d19033c27d698f0245bcb",
    "7b0aaacd69a8b83a07fe186dbef1c704a3ca72e72eb8a03b0389eae32ed45c3f",
)

FORBIDDEN_SCAR_RE = re.compile(r"\bcandidate[-_ ]b\b|\bneeds_humans\b", re.I)
FORBIDDEN_CANDIDATE_ONLY_RE = re.compile(r"\bcandidate[-_ ]b\b", re.I)
IMMUTABLE_WAVE1_FREEZE_MEMBERS = frozenset({
    "study/evidence/v5_prospective/freeze_v5.json",
    "study/evidence/v5_prospective/review_v5.json",
    "study/evidence/v5_prospective/study3_protocol.md",
    "study/evidence/v5_prospective/human_gold_sampling_manifest_v5.json",
    "study/evidence/v5_prospective/frozen_code/study3_analyze.py",
    "study/evidence/v5_prospective/wave1_amendment_v5.json",
})

CODE_FILES = (
    "contracts.py",
    "ir_baselines.py",
    "difficulty_ladder.py",
    "grade.py",
    "models_adapter.py",
    "run.py",
    "run_v2.py",
    "verifier_v2.py",
    "schema_gate_v5.py",
    "analyze_v2.py",
    "plot_v2.py",
    "render_tables_v2.py",
    "verify_freeze.py",
    "verify_analysis.py",
    "verify_release.py",
    "audit_amendment_impact.py",
    "study1_sensitivity_v4.py",
    "minicheck_worker.py",
    "arena_verifiers_v5.py",
    "run_dual_rubric_gold_v5.py",
    "reconcile_306_gold_v4.py",
    "reconcile_96_study2c_gold_v4.py",
    "study2_substrate.py",
    "study2_scorer_v4.py",
    "study2_runner_v4.py",
    "study2_analyze_v4.py",
    "study2_cre_reanalysis.py",
    "study3_substrate.py",
    "study3_scorer.py",
    "study3_runner.py",
    "study3_analyze.py",
    "sync_analysis_audit.py",
    "render_v4.py",
    "plot_v4.py",
    "package_release.py",
    "test_contracts.py",
    "test_ir_baselines.py",
    "test_grade.py",
    "test_verifier.py",
    "test_schema_gate_v5.py",
    "test_analyze_stats.py",
    "test_study2_v4.py",
    "test_study3.py",
    "protocol_v2.md",
    "README.md",
    "REPRODUCE.md",
    "THIRD_PARTY_NOTICES.md",
    "requirements-lock.txt",
    "requirements-gpu-lock.txt",
)

SINGLE_EVIDENCE_FILES = (
    "evidence/cases.json",
    "evidence/cases_v2.json",
    "evidence/val120_full_passage_gold.json",
    "evidence/query_scores_v2.csv",
    "evidence/dev_scores_v2.csv",
    "evidence/ir_summary_v2.json",
    "evidence/heldout-v2-lock.json",
    "evidence/study1_and_study2_freeze_manifest_v4.json",
    "evidence/lineage_v2.tsv",
    "evidence/amendment-impact-v2.json",
    "evidence/study1-sensitivity-v4.json",
    "evidence/verifier_fit_v2.json",
    "evidence/verifier_eval_val_v2.json",
    "evidence/verifier_eval_heldout_v2.json",
    "evidence/sealed_heldout-v4-incremental-80-audit.csv",
    "evidence/sealed_heldout-240-full-passage-audit.csv",
    "evidence/sealed_heldout-361-complete-frame-audit.csv",
    "evidence/external-verifier-and-240-audit-v4.json",
    "evidence/auditor_a_306_blind_labels.json",
    "evidence/auditor_b_306_blind_labels.json",
    "evidence/auditor_a_55_qwen_l3_supp.json",
    "evidence/auditor_b_55_qwen_l3_supp.json",
    "evidence/minicheck_qwen55_supp.json",
    "evidence/llm_verifier_val_and_qwen55_supp.json",
    "evidence/auditor_a_96_2c_blind_labels.json",
    "evidence/auditor_b_96_2c_blind_labels.json",
    "evidence/auditor_a_96_2c_s202_s303_supp.json",
    "evidence/auditor_b_96_2c_s202_s303_supp.json",
    "evidence/study2c-96-noncircular-audit.csv",
    "evidence/study2c-192-all-seeds-audit.csv",
    "evidence/study2c-96-noncircular-gold-v4.json",
    "evidence/minicheck_val120_linearized.json",
    "evidence/minicheck_held240_linearized.json",
    "evidence/minicheck_held240_rawpipe.json",
    "evidence/audit240_multi_family_cache.json",
    "evidence/analysis_audit_r5.json",
    "evidence/analysis_receipt_r5.json",
    "literature/related-work.md",
    "literature/citation-check.tsv",
)

ARCHIVE_FOLDERS = (
    "validation",
    "ai_replication",
    "postfreeze_verifiers",
    "study3b",
    "evidence/pre_freeze_snapshots",
    "evidence/receipts_v2",
    "evidence/runs_v2",
    "evidence/scoring_v2",
    "evidence/v4_deconfounded",
    "evidence/v5_prospective",
    "evidence/gold_v5",
    "evidence/human_audit_packet",
    "evidence/verifiers_v5",
    "tables_v2",
)

REQUIRED_ANALYSIS_SECTIONS = [
    "sampling",
    "scorer_invariance",
    "operating_points",
    "pareto_claims",
    "contrasts",
    "treatment_checks",
    "gold_audits",
    "scope_claims",
]

TEXT_SUFFIXES = {".py", ".md", ".tex", ".bib", ".csv", ".tsv", ".json", ".jsonl", ".txt", ".sty", ".bst"}

DOUBLE_BLIND_TRACK_TEX = """\\usepackage[review]{acl}
\\newcommand{\\PaperPdfAuthor}{Anonymous}
\\newcommand{\\PaperAuthorBlock}{Anonymous ACL submission}
\\newcommand{\\CodeReleaseNote}{The anonymous companion reproducibility archive (\\nolinkurl{reproducibility-double-blind.zip}) accompanying this submission}
"""


def resolve_tex_binary(name: str) -> str:
    found = shutil.which(name)
    if found:
        return found
    exe_name = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
    env_dir = os.environ.get("TINYTEX_BIN_DIR")
    if env_dir and (Path(env_dir) / exe_name).is_file():
        return str(Path(env_dir) / exe_name)
    for depth_root in (HERE.parent, *(HERE.parents[:3])):
        local_tinytex = depth_root / "paper-orchestra/.venv/TinyTeX/bin/windows" / exe_name
        if local_tinytex.is_file():
            return str(local_tinytex)
    return name


def hash_identity_terms(terms: list[str]) -> list[str]:
    seen: set[str] = set()
    digests: list[str] = []
    for raw in terms:
        norm = " ".join(raw.strip().lower().split())
        if not norm:
            continue
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()
        if digest not in seen:
            seen.add(digest)
            digests.append(digest)
    return digests


def load_author_identity() -> tuple[dict, bool]:
    cfg_path = HERE / "author_identity.local.json"
    if cfg_path.is_file():
        return json.loads(cfg_path.read_text(encoding="utf-8")), True
    return {
        "author_name": "Study Authors",
        "affiliation": "",
        "email": "",
        "github_url": "",
        "forbidden_identity_terms": [],
    }, False


def make_preprint_track_tex(ident: dict) -> str:
    name = ident["author_name"]
    aff = ident["affiliation"]
    email = ident["email"]
    url = ident["github_url"]
    return (
        "\\usepackage[preprint]{acl}\n"
        f"\\newcommand{{\\PaperPdfAuthor}}{{{name}}}\n"
        f"\\newcommand{{\\PaperAuthorBlock}}{{{name}\\\\{{\\normalfont {aff}}}\\\\{{\\normalfont\\texttt{{{email}}} \\quad|\\quad \\url{{{url}}}}}}}\n"
        f"\\newcommand{{\\CodeReleaseNote}}{{The companion reproducibility archive (\\texttt{{reproducibility.zip}}, available at \\url{{{url}}})}}\n"
    )


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_combined_freeze_manifest() -> Path:
    lock1 = json.loads((EVIDENCE / "heldout-v2-lock.json").read_text(encoding="utf-8"))
    frozen_map = dict(lock1["hashes"])
    orig_map = dict(lock1["original_pre_inference_hashes"])

    for sub_dir, freeze_name in (
        ("v4_deconfounded", "freeze_v4.json"),
        ("v5_prospective", "freeze_v5.json"),
        ("v5_prospective", "freeze_v5_ext.json"),
    ):
        f_path = EVIDENCE / sub_dir / freeze_name
        if f_path.is_file():
            f_rel = f"evidence/{sub_dir}/{freeze_name}"
            f_sha = sha256_file(f_path)
            frozen_map[f_rel] = f_sha
            orig_map[f_rel] = f_sha
            f_obj = json.loads(f_path.read_text(encoding="utf-8"))
            for k, digest in f_obj.get("frozen_files", {}).items():
                rel = f"evidence/{sub_dir}/{k}"
                frozen_map[rel] = digest
                orig_map[rel] = digest

    combined = {
        "version": "v5.1-combined-study1-study2-study3-release-freeze",
        "study1_lock_file": "evidence/heldout-v2-lock.json",
        "study2_freeze_file": "evidence/v4_deconfounded/freeze_v4.json",
        "study3_freeze_file": "evidence/v5_prospective/freeze_v5.json",
        "study3_ext_freeze_file": "evidence/v5_prospective/freeze_v5_ext.json",
        "pre_freeze_snapshots_dir": "evidence/pre_freeze_snapshots",
        "frozen_files": frozen_map,
        "original_frozen_files": orig_map,
        "amendments": [
            {
                "file": e["file"],
                "inference_status": "confirmatory_deterministic_bugfix",
                "original_pre_inference_sha256": e["original_pre_inference_sha256"],
                "amended_sha256": e["amended_sha256"],
            }
            for e in lock1["post_inference_audit_amendments"]["amended_files"]
        ],
    }
    out_path = EVIDENCE / "study1_and_study2_freeze_manifest_v4.json"
    out_path.write_text(json.dumps(combined, indent=2) + "\n", encoding="utf-8", newline="\n")
    return out_path


def compile_paper_variant(track_tex: str, out_pdf: Path, pdflatex_bin: str, bibtex_bin: str) -> None:
    utc_env = {
        **os.environ,
        "TZ": "UTC",
        "SOURCE_DATE_EPOCH": "1795478400",
        "FORCE_SOURCE_DATE": "1",
    }
    with tempfile.TemporaryDirectory(prefix="acl-paper-build-") as tmp:
        ws = Path(tmp)
        for item in sorted(PAPER.rglob("*")):
            if not item.is_file():
                continue
            rel = item.relative_to(PAPER)
            rel_posix = rel.as_posix()
            if rel_posix.startswith(".build/") or "/.build/" in rel_posix or rel_posix.startswith("generated/"):
                continue
            if rel.suffix in {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".pdf"} and rel.parts[0] != "generated_v4":
                continue
            dest = ws / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, dest)
        (ws / "track_config.tex").write_text(track_tex, encoding="utf-8", newline="\n")

        main_src = (ws / "main.tex").read_text(encoding="utf-8")
        if "\\pdfinfoomitdate" not in main_src:
            main_src = "\\pdfinfoomitdate=1\n\\pdftrailerid{}\n" + main_src
            (ws / "main.tex").write_text(main_src, encoding="utf-8", newline="\n")

        subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(ws), env=utc_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        subprocess.run([bibtex_bin, "main"], cwd=str(ws), env=utc_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        for _ in range(3):
            subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(ws), env=utc_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

        for _ in range(2):
            log_txt = (ws / "main.log").read_text(encoding="utf-8", errors="replace")
            if "Line number reference failed" in log_txt or "Rerun to get" in log_txt:
                subprocess.run([pdflatex_bin, "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=str(ws), env=utc_env, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            else:
                break

        final_log = (ws / "main.log").read_text(encoding="utf-8", errors="replace")
        if "Line number reference failed" in final_log or "Rerun to get" in final_log:
            raise RuntimeError(f"Unconverged LaTeX references/lineno in {out_pdf.name}")
        if "Overfull \\hbox" in final_log:
            overfulls = [ln for ln in final_log.splitlines() if "Overfull \\hbox" in ln]
            raise RuntimeError(f"Overfull \\hbox detected in {out_pdf.name}: {overfulls[:5]}")
        if "LaTeX Warning: Reference" in final_log or "LaTeX Warning: Citation" in final_log:
            undefs = [ln for ln in final_log.splitlines() if "LaTeX Warning: Reference" in ln or "LaTeX Warning: Citation" in ln]
            raise RuntimeError(f"Undefined LaTeX reference/citation in {out_pdf.name}: {undefs[:5]}")

        pdf_raw = (ws / "main.pdf").read_bytes()
        if re.search(rb"/CreationDate\s*\([^)]*\+07", pdf_raw) or re.search(rb"/ModDate\s*\([^)]*\+07", pdf_raw):
            raise RuntimeError(f"Non-UTC +07 PDF timestamp detected in {out_pdf.name}")

        out_pdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ws / "main.pdf", out_pdf)


def license_bytes_for_track(is_double_blind: bool, ident: dict) -> bytes:
    base = (HERE / "LICENSE").read_text(encoding="utf-8")
    holder = "Study Authors" if is_double_blind else ident["author_name"]
    updated = base.replace("Copyright (c) 2026 Study Authors", f"Copyright (c) 2026 {holder}")
    return updated.encode("utf-8")


def readme_bytes_for_track(is_double_blind: bool, ident: dict) -> bytes:
    base_readme = (HERE / "README.md").read_text(encoding="utf-8")
    if is_double_blind:
        return base_readme.encode("utf-8")
    adapted = base_readme.replace("double-blind companion archive", "companion archive")
    author_line = f"\n**Authors:** {ident['author_name']} ({ident['affiliation']}; {ident['github_url']})\n"
    lines = adapted.splitlines()
    if lines:
        adapted = lines[0] + "\n" + author_line + "\n".join(lines[1:]) + "\n"
    return adapted.encode("utf-8")


def collect_common_study_items() -> list[tuple[Path, str]]:
    items: list[tuple[Path, str]] = []
    for name in CODE_FILES:
        src = HERE / name
        if src.is_file():
            items.append((src, f"study/{name}"))
    for rel in SINGLE_EVIDENCE_FILES:
        src = HERE / rel
        if src.is_file():
            items.append((src, f"study/{rel}"))
    for folder_rel in ARCHIVE_FOLDERS:
        root = HERE / folder_rel
        if not root.exists():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel_str = p.relative_to(HERE).as_posix()
            if "__pycache__" in rel_str or p.suffix == ".pyc":
                continue
            if p.name.startswith("partial_") and p.suffix == ".jsonl":
                continue
            if folder_rel == "evidence/human_audit_packet" and p.name == "sampling_manifest.json":
                continue
            if folder_rel in {"evidence/runs_v2", "evidence/scoring_v2"} and (
                p.name.startswith("raw_") or p.name.startswith("judge_") or "_probe_" in rel_str
            ):
                continue
            items.append((p, f"study/{rel_str}"))

    for p in sorted(PAPER.rglob("*")):
        if not p.is_file():
            continue
        rel_p = p.relative_to(PAPER).as_posix()
        if rel_p.startswith(".build/") or "/.build/" in rel_p or rel_p.startswith("generated/"):
            continue
        if rel_p == "track_config.tex":
            continue
        if p.suffix in {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".pyc"}:
            continue
        if p.suffix == ".pdf" and not rel_p.startswith("generated_v4/"):
            continue
        items.append((p, f"study/paper/{rel_p}"))
    return items


def build_repro_zip(out_zip: Path, is_double_blind: bool, ident: dict) -> dict:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    items = collect_common_study_items()
    track_tex = (DOUBLE_BLIND_TRACK_TEX if is_double_blind else make_preprint_track_tex(ident)).encode("utf-8")
    lic_bytes = license_bytes_for_track(is_double_blind, ident)
    notices_bytes = (HERE / "THIRD_PARTY_NOTICES.md").read_bytes()
    readme_bytes = readme_bytes_for_track(is_double_blind, ident)

    seen_arc: set[str] = set()
    pii_violations = []
    scar_violations = []

    def _write_member(zf: zipfile.ZipFile, arcname: str, raw: bytes, check_text: bool = True) -> None:
        if arcname in seen_arc:
            return
        seen_arc.add(arcname)
        if check_text:
            txt = raw.decode("utf-8", errors="replace")
            hits = scan_for_pii_leaks(txt)
            if hits:
                pii_violations.append({"file": arcname, "hits": hits})
            if Path(arcname).name not in {"package_release.py", "verify_release.py", "test_study3.py"}:
                scar_rx = FORBIDDEN_CANDIDATE_ONLY_RE if arcname in IMMUTABLE_WAVE1_FREEZE_MEMBERS else FORBIDDEN_SCAR_RE
                shits = sorted({m.group(0) for m in scar_rx.finditer(txt)})
                if shits:
                    scar_violations.append({"file": arcname, "hits": shits})
        info = zipfile.ZipInfo(arcname, date_time=(2026, 11, 24, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(info, raw)

    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        _write_member(zf, "README.md", readme_bytes, True)
        _write_member(zf, "LICENSE", lic_bytes, True)
        _write_member(zf, "THIRD_PARTY_NOTICES.md", notices_bytes, True)
        _write_member(zf, "study/LICENSE", lic_bytes, True)
        _write_member(zf, "study/paper/track_config.tex", track_tex, True)

        for src, arcname in sorted(items, key=lambda pair: pair[1]):
            raw = src.read_bytes()
            is_txt = src.suffix.lower() in TEXT_SUFFIXES or src.name.upper() in {"LICENSE", "README"}
            _write_member(zf, arcname, raw, is_txt)

    if pii_violations:
        raise ValueError(f"PII leak detected in {out_zip.name}: {pii_violations}")
    if scar_violations:
        raise ValueError(f"Forbidden scar string (candidate-B / NEEDS_HUMANS) in {out_zip.name}: {scar_violations}")
    return {
        "zip_path": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": sha256_file(out_zip),
        "file_count": len(seen_arc),
    }


def build_overleaf_zip(out_zip: Path, is_double_blind: bool, ident: dict) -> dict:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    track_tex = (DOUBLE_BLIND_TRACK_TEX if is_double_blind else make_preprint_track_tex(ident)).encode("utf-8")
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        def _put(arc: str, raw: bytes, is_txt: bool) -> None:
            if is_txt and scan_for_pii_leaks(raw.decode("utf-8", errors="replace")):
                raise ValueError(f"PII leak in Overleaf file {arc}")
            info = zipfile.ZipInfo(arc, date_time=(2026, 11, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, raw)

        _put("track_config.tex", track_tex, True)
        for p in sorted(PAPER.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(PAPER).as_posix()
            if rel.startswith(".build/") or "/.build/" in rel or rel.startswith("generated/"):
                continue
            if rel == "track_config.tex":
                continue
            if p.suffix in {".aux", ".bbl", ".blg", ".log", ".out", ".toc", ".pyc"}:
                continue
            if p.suffix == ".pdf" and not rel.startswith("generated_v4/"):
                continue
            _put(rel, p.read_bytes(), p.suffix.lower() in TEXT_SUFFIXES)

    return {
        "overleaf_zip": str(out_zip),
        "overleaf_zip_bytes": out_zip.stat().st_size,
        "overleaf_zip_sha256": sha256_file(out_zip),
    }


def write_release_manifests(
    ident: dict,
    has_local_ident: bool,
    max_total_pages: int = 26,
    review_report: Path | None = None,
    reviewer_session: str | None = None,
) -> None:
    uname = os.environ.get("USERNAME") or os.environ.get("USER") or ""
    host_list = [uname] if uname else []
    computed_hashes = hash_identity_terms([*ident.get("forbidden_identity_terms", []), *host_list])
    merged_hashes: list[str] = []
    for h in (*DEFAULT_FORBIDDEN_IDENTITY_SHA256, *computed_hashes):
        if len(h) == 64 and h not in merged_hashes:
            merged_hashes.append(h)

    notices_req = [
        "CC BY 4.0",
        "CC BY-SA 4.0",
        "NFCorpus",
        "Llama 3.1 Community License",
        "Apache-2.0",
        "MiniCheck",
        "Bespoke-MiniCheck-7B",
        "CC BY-NC 4.0",
        "bartowski",
    ]
    receipt_sha = sha256_file(EVIDENCE / "analysis_receipt_r5.json")
    db_pdf_sha = sha256_file(DELIVERABLES / "revision-study-double-blind.pdf")
    db_zip_sha = sha256_file(DELIVERABLES / "reproducibility-double-blind.zip")

    preprint_ready = has_local_ident and all(
        (DELIVERABLES / name).is_file() for name in ("revision-study.pdf", "reproducibility.zip")
    )
    digests = {"double-blind": (db_pdf_sha, db_zip_sha)}
    if preprint_ready:
        digests["preprint"] = (sha256_file(DELIVERABLES / "revision-study.pdf"),
                              sha256_file(DELIVERABLES / "reproducibility.zip"))
    receipts = {}
    for track, (pdf_sha, zip_sha) in digests.items():
        receipts[track] = {
            "verdict": "pass",
            "receipt_kind": "automated_packaging_integrity_check",
            "independent_review_claimed": False,
            "reviewer_session": "automated-package-release-integrity-check",
            "note": (
                "Generated by package_release.py to bind PDF, ZIP, and analysis receipt SHA-256 hashes; "
                "independent peer or clean-room review reports are archived externally and not self-certified by packaging."
            ),
            "pdf_sha256": pdf_sha,
            "zip_sha256": zip_sha,
            "analysis_receipt_sha256": receipt_sha,
            "checked_sections": REQUIRED_ANALYSIS_SECTIONS,
        }

    if review_report is not None:
        raw = review_report.read_bytes()
        report = json.loads(raw.decode("utf-8"))
        track = report.get("track") if isinstance(report, dict) else None
        if not isinstance(track, str) or track not in receipts:
            raise ValueError("external review must name a track in this release")
        receipt = receipts[track]
        receipt.pop("note")
        receipt["analysis_receipt_checked_sections"] = receipt.pop("checked_sections")
        if "checked_sections" in report:
            receipt["checked_sections"] = report["checked_sections"]
        receipt.update(
            receipt_kind="bound_external_review_report", independent_review_claimed=True,
            reviewer_session=reviewer_session or report.get("reviewer_session"),
            external_review_report_name=review_report.name,
            external_review_report_text=raw.decode("utf-8"),
            external_review_report_sha256=hashlib.sha256(raw).hexdigest(),
        )
        validate_review_receipt(receipt, track)
        receipt_path = HERE / ("final_review_double_blind.json" if track == "double-blind" else "final_review_preprint.json")
        with tempfile.NamedTemporaryFile(dir=HERE, delete=False) as pending:
            temp_path = Path(pending.name)
            pending.write((json.dumps(receipt, indent=2) + "\n").encode("utf-8"))
        try:
            temp_path.replace(receipt_path)
        finally:
            temp_path.unlink(missing_ok=True)
        return
    elif reviewer_session:
        raise ValueError("--reviewer-session requires --review-report")

    rev_db = receipts["double-blind"]
    (HERE / "final_review_double_blind.json").write_text(
        json.dumps(rev_db, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    db_manifest = {
        "track": "double-blind",
        "pdf_path": "deliverables/revision-study-double-blind.pdf",
        "reproducibility_zip": "deliverables/reproducibility-double-blind.zip",
        "freeze_file_in_zip": "study/evidence/study1_and_study2_freeze_manifest_v4.json",
        "min_font_pt": 7.0,
        "max_main_body_pages": 8,
        "max_total_pages": max_total_pages,
        "require_license": True,
        "required_notices": notices_req,
        "forbidden_identity_sha256": merged_hashes,
        "analysis_receipt": "evidence/analysis_receipt_r5.json",
        "required_analysis_sections": REQUIRED_ANALYSIS_SECTIONS,
        "require_bound_analysis_artifacts": True,
        "final_review": "final_review_double_blind.json",
    }
    (HERE / "release_manifest_double_blind.json").write_text(
        json.dumps(db_manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    if preprint_ready:
        rev_pr = receipts["preprint"]
        (HERE / "final_review_preprint.json").write_text(
            json.dumps(rev_pr, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        rel_urls = [
            "https://aclanthology.org/2026.acl-long.762/",
            "https://proceedings.colm.cc/paper_files/paper/2026/hash/6546d4ab1e224ea9625c7c42ad25d6c8-Abstract-Conference.html",
            "https://proceedings.colm.cc/paper_files/paper/2026/hash/cbc80272426028bd561f3889af65c704-Abstract-Conference.html",
        ]
        if ident.get("github_url"):
            rel_urls.insert(0, ident["github_url"])
        pr_manifest = {
            "track": "preprint",
            "pdf_path": "deliverables/revision-study.pdf",
            "reproducibility_zip": "deliverables/reproducibility.zip",
            "freeze_file_in_zip": "study/evidence/study1_and_study2_freeze_manifest_v4.json",
            "min_font_pt": 7.0,
            "max_main_body_pages": 8,
            "max_total_pages": max_total_pages,
            "require_license": True,
            "required_notices": notices_req,
            "analysis_receipt": "evidence/analysis_receipt_r5.json",
            "required_analysis_sections": REQUIRED_ANALYSIS_SECTIONS,
            "require_bound_analysis_artifacts": True,
            "release_urls": rel_urls,
            "final_review": "final_review_preprint.json",
        }
        (HERE / "release_manifest_preprint.json").write_text(
            json.dumps(pr_manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
        )


def prepare_extension_summaries() -> None:
    """Recompute extension results on CPU before including their tables in either track."""
    for args in (
        ("postfreeze_verifiers/replay.py",),
        ("postfreeze_verifiers/verify.py",),
        ("ai_replication/replay.py",),
        ("study3b/experiment.py", "analyze"),
    ):
        subprocess.run([sys.executable, *args], cwd=HERE, check=True)
    shutil.copyfile(HERE / "ai_replication/summary.tex", PAPER / "generated_v4/ai-assessment.tex")
    shutil.copyfile(HERE / "postfreeze_verifiers/summary.tex", PAPER / "generated_v4/verifier-extension.tex")
    shutil.copyfile(HERE / "study3b/summary.tex", PAPER / "generated_v4/membership-extension.tex")
    membership = json.loads((HERE / "study3b/result.json").read_text(encoding="utf-8"))
    low, high = membership["ci95_pp"]
    estimates = (
        f"\\newcommand{{\\MembershipDiff}}{{{membership['difference_pp']:+.2f}}}\n"
        f"\\newcommand{{\\MembershipCI}}{{[{low:+.2f}, {high:+.2f}]}}\n"
    )
    (PAPER / "generated_v4/membership-estimate.tex").write_text(estimates, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdflatex", type=str, default=resolve_tex_binary("pdflatex"))
    parser.add_argument("--bibtex", type=str, default=resolve_tex_binary("bibtex"))
    parser.add_argument("--max-total-pages", type=int, default=26)
    parser.add_argument("--double-blind-only", action="store_true")
    parser.add_argument("--review-report", type=Path, default=None)
    parser.add_argument("--reviewer-session", type=str, default=None)
    args = parser.parse_args()
    if args.review_report:
        write_release_manifests({}, not args.double_blind_only, review_report=args.review_report,
                                reviewer_session=args.reviewer_session)
        print("Bound reviewer statement to the existing release.")
        return
    if args.reviewer_session:
        parser.error("--reviewer-session requires --review-report")

    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    write_combined_freeze_manifest()
    sync_analysis_audit.sync_audit(EVIDENCE / "analysis_audit_r5.json", EVIDENCE / "analysis_receipt_r5.json")

    ident, has_local_ident = load_author_identity()
    build_preprint = has_local_ident and not args.double_blind_only

    (PAPER / "track_config.tex").write_text(DOUBLE_BLIND_TRACK_TEX, encoding="utf-8", newline="\n")
    prepare_extension_summaries()
    compile_paper_variant(DOUBLE_BLIND_TRACK_TEX, DELIVERABLES / "revision-study-double-blind.pdf", args.pdflatex, args.bibtex)
    shutil.copyfile(DELIVERABLES / "revision-study-double-blind.pdf", PAPER / "main.pdf")

    repro_db = build_repro_zip(DELIVERABLES / "reproducibility-double-blind.zip", is_double_blind=True, ident=ident)
    ov_db = build_overleaf_zip(DELIVERABLES / "overleaf-source-double-blind.zip", is_double_blind=True, ident=ident)

    out_summary: dict = {
        "double_blind_pdf_sha256": sha256_file(DELIVERABLES / "revision-study-double-blind.pdf"),
        "reproducibility_double_blind": repro_db,
        "overleaf_double_blind": ov_db,
    }

    if build_preprint:
        preprint_tex = make_preprint_track_tex(ident)
        compile_paper_variant(preprint_tex, DELIVERABLES / "revision-study.pdf", args.pdflatex, args.bibtex)
        shutil.copyfile(DELIVERABLES / "revision-study.pdf", DELIVERABLES / "when-similar-results-get-swapped.pdf")
        repro_pr = build_repro_zip(DELIVERABLES / "reproducibility.zip", is_double_blind=False, ident=ident)
        ov_pr = build_overleaf_zip(DELIVERABLES / "overleaf-source.zip", is_double_blind=False, ident=ident)
        out_summary["preprint_pdf_sha256"] = sha256_file(DELIVERABLES / "revision-study.pdf")
        out_summary["reproducibility_preprint"] = repro_pr
        out_summary["overleaf_preprint"] = ov_pr

    write_release_manifests(
        ident=ident,
        has_local_ident=build_preprint,
        max_total_pages=args.max_total_pages,
    )
    print(json.dumps(out_summary, indent=2))


if __name__ == "__main__":
    main()
