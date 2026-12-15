from __future__ import annotations

import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_overleaf_v6 as builder
from package_release import DEFAULT_FORBIDDEN_IDENTITY_SHA256
from verify_release import (
    extract_identity_candidate_hashes,
    hash_identity_terms,
    inspect_pdf_bytes,
    scan_text_for_host_pii,
)


def _write_minimal_fixture(base: Path) -> tuple[Path, Path]:
    paper_v6 = base / "paper_v6"
    legacy = base / "paper"
    (paper_v6 / "generated_v6").mkdir(parents=True)
    (legacy / "nested").mkdir(parents=True)

    (paper_v6 / "main.tex").write_text(
        "\\documentclass{article}\n"
        "\\begin{document}\n"
        "\\input{../paper/outer}\n"
        "\\input{generated_v6/part}\n"
        "\\end{document}\n",
        encoding="utf-8",
    )
    (paper_v6 / "references.bib").write_text("@article{k, title={T}, author={A}, year={2026}}\n", encoding="utf-8")
    (paper_v6 / "tmlr.sty").write_text("\\ProvidesPackage{tmlr}\n", encoding="utf-8")
    (paper_v6 / "tmlr.bst").write_text("% bst\n", encoding="utf-8")
    (paper_v6 / "generated_v6" / "part.tex").write_text("Hello.\n", encoding="utf-8")
    (legacy / "outer.tex").write_text("Outer \\input{../paper/nested/inner}\n", encoding="utf-8")
    (legacy / "nested" / "inner.tex").write_text("Inner text.\n", encoding="utf-8")
    return paper_v6, legacy


class BuildOverleafV6Tests(unittest.TestCase):
    def test_packages_v6_rewrites_legacy_paths_without_mutating_disk(self) -> None:
        main_tex_path = HERE / "paper_v6" / "main.tex"
        before_sha = builder.sha256_file(main_tex_path)
        before_text = main_tex_path.read_text(encoding="utf-8")
        self.assertIn("../paper/", before_text)

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / "overleaf-test.zip"
            summary = builder.build_overleaf_zip(output_zip=out_zip)
            self.assertEqual(builder.sha256_file(main_tex_path), before_sha)
            self.assertGreater(summary["legacy_file_count"], 0)

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                for required in (
                    "main.tex",
                    "upgrade_findings.tex",
                    "references.bib",
                    "tmlr.sty",
                    "tmlr.bst",
                    "fancyhdr.sty",
                    "LICENSE-TMLR-template.txt",
                    "generated_v6/macros.tex",
                    "generated_v6/checkpoint-figure.pdf",
                    "legacy_paper/worked_example_fig.tex",
                    "scigen_exact_span.tex",
                    "legacy_paper/generated_v4/macros.tex",
                    "legacy_paper/generated_v4/study1_study2_overview.pdf",
                ):
                    self.assertIn(required, names, f"Missing expected archive member: {required}")

                self.assertIn(rb"\section{Related Work}", zf.read("main.tex"))
                self.assertNotIn("legacy_paper/sec_related_work_draft.tex", names)
                for forbidden in ("main.aux", "main.bbl", "main.blg", "main.log", "main.out", "main.pdf"):
                    self.assertNotIn(forbidden, names)

                for member in sorted(names):
                    if member.endswith(".tex"):
                        txt = zf.read(member).decode("utf-8")
                        self.assertNotIn("../paper/", txt, f"Unrewritten ../paper/ remained in {member}")

    def test_recursive_legacy_tex_dependency_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paper_v6, legacy = _write_minimal_fixture(base)
            out_zip = base / "out.zip"
            builder.build_overleaf_zip(output_zip=out_zip, paper_v6_dir=paper_v6, legacy_paper_dir=legacy)

            with zipfile.ZipFile(out_zip, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("legacy_paper/outer.tex", names)
                self.assertIn("legacy_paper/nested/inner.tex", names)
                self.assertIn("legacy_paper/outer", zf.read("main.tex").decode("utf-8"))
                self.assertIn("legacy_paper/nested/inner", zf.read("legacy_paper/outer.tex").decode("utf-8"))
                for name in names:
                    if name.endswith(".tex"):
                        self.assertNotIn("../paper/", zf.read(name).decode("utf-8"))

    def test_zero_host_pii_and_forbidden_identity_hashes_in_archive(self) -> None:
        usernames = builder.default_host_usernames()
        forbidden = set(DEFAULT_FORBIDDEN_IDENTITY_SHA256)

        for script_path in (HERE / "build_overleaf_v6.py", Path(__file__).resolve()):
            src = script_path.read_text(encoding="utf-8")
            self.assertEqual(scan_text_for_host_pii(src, usernames), [])
            self.assertEqual(forbidden & extract_identity_candidate_hashes(src), set())

        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / "hygiene.zip"
            builder.build_overleaf_zip(output_zip=out_zip)
            with zipfile.ZipFile(out_zip, "r") as zf:
                for member in zf.namelist():
                    raw = zf.read(member)
                    if member.endswith(".pdf"):
                        txt = inspect_pdf_bytes(raw)["text"]
                    else:
                        txt = raw.decode("utf-8", errors="replace")
                    self.assertEqual(scan_text_for_host_pii(txt, usernames), [], f"Host PII in {member}")
                    self.assertEqual(
                        forbidden & extract_identity_candidate_hashes(txt),
                        set(),
                        f"Forbidden identity hash in {member}",
                    )

    def test_hygiene_gates_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            paper_v6, legacy = _write_minimal_fixture(base)
            out_zip = base / "fail_closed.zip"

            host_path_leak = "C:" + chr(92) + "Users" + chr(92) + "alice" + chr(92) + "paper"
            (paper_v6 / "generated_v6" / "part.tex").write_text(f"Path {host_path_leak}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                builder.build_overleaf_zip(output_zip=out_zip, paper_v6_dir=paper_v6, legacy_paper_dir=legacy)
            self.assertFalse(out_zip.exists())

            fake_secret = "sk-or-" + "v1-" + ("a" * 64)
            (paper_v6 / "generated_v6" / "part.tex").write_text(f"Key {fake_secret}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                builder.build_overleaf_zip(output_zip=out_zip, paper_v6_dir=paper_v6, legacy_paper_dir=legacy)
            self.assertFalse(out_zip.exists())

            (paper_v6 / "generated_v6" / "part.tex").write_text("Written by Synthetic Secret Author.\n", encoding="utf-8")
            extra_hashes = set(hash_identity_terms(["Synthetic Secret Author"]))
            with self.assertRaises(ValueError):
                builder.build_overleaf_zip(
                    output_zip=out_zip,
                    paper_v6_dir=paper_v6,
                    legacy_paper_dir=legacy,
                    extra_forbidden_hashes=extra_hashes,
                )
            self.assertFalse(out_zip.exists())

            (paper_v6 / "generated_v6" / "part.tex").write_text("\\input{../paper/does_not_exist}\n", encoding="utf-8")
            with self.assertRaises(FileNotFoundError):
                builder.build_overleaf_zip(output_zip=out_zip, paper_v6_dir=paper_v6, legacy_paper_dir=legacy)
            self.assertFalse(out_zip.exists())

    def test_isolated_verify_compile_builds_clean_main_pdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_zip = Path(tmp) / "overleaf-compile.zip"
            builder.build_overleaf_zip(output_zip=out_zip)
            report = builder.verify_compile_zip(out_zip)
            self.assertTrue(report["compiled"])
            self.assertEqual(report["latex_errors"], 0)
            self.assertEqual(report["undefined_warnings"], 0)
            self.assertGreater(report["pages"], 0)
            self.assertGreater(report["pdf_bytes"], 10000)


if __name__ == "__main__":
    unittest.main()
