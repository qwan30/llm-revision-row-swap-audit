"""Replay the released ZIP offline and compare every v6 product with the original bytes."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    release = Path(__file__).resolve().parent / "deliverables_v6"
    pdf = release / "revision-study-double-blind.pdf"
    archive = release / "reproducibility-double-blind.zip"
    env = {k:v for k,v in os.environ.items() if not k.endswith("_API_KEY")}
    env.update(TZ="UTC", SOURCE_DATE_EPOCH="1796169600", FORCE_SOURCE_DATE="1", PYTHONUTF8="1")
    latex, bibtex = shutil.which("pdflatex"), shutil.which("bibtex")
    if not latex or not bibtex:
        raise RuntimeError("Put pdfLaTeX and BibTeX on PATH for the PDF replay")
    with tempfile.TemporaryDirectory() as directory:
        dest = Path(directory).resolve()
        study = dest / "study"
        paper = study / "paper_v6"
        with zipfile.ZipFile(archive) as bundle:
            for item in bundle.infolist():
                if not (dest/item.filename).resolve().is_relative_to(dest):
                    raise ValueError("Archive member escapes extraction directory")
            bundle.extractall(dest)
            targets = ["study/evidence/analysis_receipt_v6.json", "study/evidence/analysis_audit_v6.json",
                       "study/tmlr_upgrade/frontier_v2/frontier_aggregate_v6.json",
                       "study/tmlr_upgrade/mechanistic_v6/mechanistic_results_v6.json",
                       "study/tmlr_upgrade/frontier_v2/openrouter_heldout/results.json",
                       "study/paper_v6/scigen_exact_span.tex"]
            targets += [n for n in bundle.namelist() if n.startswith("study/paper_v6/generated_v6/")]
            expected = {n:hashlib.sha256(bundle.read(n)).hexdigest() for n in targets}
        for script in ("tmlr_upgrade/frontier_v2/aggregate_v6.py",
                       "tmlr_upgrade/mechanistic_v6/mechanistic_audit_v6.py",
                       "sync_analysis_v6.py", "render_v6.py",
                       "plot_v6.py", "tmlr_upgrade/frontier_v2/openrouter_results.py"):
            subprocess.run([sys.executable, script], cwd=study, env=env, check=True)
        subprocess.run(
            [sys.executable, "tmlr_upgrade/external_prose/exact_span_baseline.py"],
            cwd=study, env=env, check=True,
        )
        compile_pdf = [latex,"-interaction=batchmode","-halt-on-error","main.tex"]
        for command in (compile_pdf, [bibtex,"main"], compile_pdf, compile_pdf, compile_pdf):
            subprocess.run(command,cwd=paper,env=env,check=True)
        subprocess.run([sys.executable,"package_release_v6.py"], cwd=study,env=env,check=True)
        matches = {n:digest(dest/n)==value for n,value in expected.items()}
        result = {"zip_sha256":digest(archive),"pdf_sha256":digest(pdf),"matches_original_members":matches,
                  "pdf_byte_identical":digest(paper/"main.pdf")==digest(pdf),
                  "zip_byte_identical":digest(study/"deliverables_v6"/archive.name)==digest(archive)}
        result["passed"] = all(matches.values()) and result["pdf_byte_identical"] and result["zip_byte_identical"]
    (release/"cleanroom_replay.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8",newline="\n")
    if not result["passed"]:
        raise ValueError("Clean-room replay differs; see cleanroom_replay.json")
    print("PASS clean-room replay")


if __name__ == "__main__":
    main()
