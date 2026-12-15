"""Package a deterministic TMLR supplement from the archived data and manuscript sources."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path, PurePosixPath

from package_release import collect_common_study_items, DEFAULT_FORBIDDEN_IDENTITY_SHA256, REQUIRED_ANALYSIS_SECTIONS


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "deliverables_v6"
TEXT_DATA = {".json", ".jsonl", ".tsv", ".csv", ".py", ".md", ".txt"}
SECRET = re.compile(rb"(?:sk-or-v1-[0-9a-f]{64}|sk-proj-[\w-]{40,}|AIza[0-9A-Za-z_-]{35}|-----BEGIN (?:RSA |EC )?PRIVATE KEY-----)")
BLOCKED = {"__pycache__", ".pytest_cache", ".git", ".hf_cache", ".venv", "weights"}


def check_member(name, raw):
    path = PurePosixPath(name)
    if (path.is_absolute() or "\\" in name or ":" in name or ".." in path.parts or
            any(p.lower().startswith(".env") or p.lower() in BLOCKED for p in path.parts) or
            path.suffix.lower() in {".gguf", ".pyc", ".safetensors", ".key", ".pem"} or SECRET.search(raw)):
        raise ValueError(f"Unsafe archive member: {name}")


def read(path):
    return json.loads(path.read_bytes())


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def check_citation_adjudication(bundle):
    bib = bundle.read("study/paper_v6/references.bib")
    review = json.loads(bundle.read("study/literature/v6/adjudication.json"))
    if review["reviewed_bib_sha256"] != digest(bib):
        raise ValueError("Citation adjudication SHA-256 differs from the archived bibliography")
    keys = re.findall(r"^\s*@(?!comment\b|string\b|preamble\b)[a-z]+\s*[{(]\s*([^\s,{}()]+)\s*,",
                      bib.decode("utf8"), flags=re.MULTILINE | re.IGNORECASE)
    reviewed = [entry["key"] for entry in review["entries"]]
    if not keys or len(keys) != len(set(keys)) or sorted(keys) != sorted(reviewed):
        raise ValueError("Citation adjudication must cover each archived bibliography key exactly once")


def members():
    selected = {name: path for path, name in collect_common_study_items()
                if not any(part.startswith(".") for part in PurePosixPath(name).parts)}
    selected.update({"README.md": ROOT/"REPRODUCE_v6.md", "LICENSE": ROOT/"LICENSE",
                     "THIRD_PARTY_NOTICES.md": ROOT/"THIRD_PARTY_NOTICES.md",
                     "study/LICENSE": ROOT/"LICENSE", "study/paper/track_config.tex": ROOT/"paper/track_config.tex"})
    paths = {ROOT / p for p in ("sync_analysis_v6.py", "render_v6.py", "plot_v6.py", "package_release_v6.py", "verify_replay_v6.py",
                                "REPRODUCE_v6.md", "literature/v6/adjudication.json",
                                "scientific_validation/05_statistical_audit/study3b_attribution_ledger.csv",
                                "evidence/analysis_receipt_v6.json",
                                "evidence/analysis_audit_v6.json")}
    paths.update(ROOT.glob("test_*v6.py"))
    for rel, sha in read(ROOT/"evidence/analysis_receipt_v6.json")["artifact_sha256s"].items():
        path = ROOT / rel
        if digest(path.read_bytes()) != sha:
            raise ValueError(f"Invalid bound local evidence: {rel}")
        paths.add(path)
    frontier = ROOT / "tmlr_upgrade/frontier_v2/openrouter_heldout/results.json"
    for rel, sha in read(frontier)["input_sha256"].items():
        path = ROOT / rel
        if digest(path.read_bytes()) != sha:
            raise ValueError(f"Invalid bound hosted evidence: {rel}")
        paths.add(path)
    for path in (ROOT/"tmlr_upgrade").rglob("*"):
        if (path.is_file() and path.suffix in TEXT_DATA and
                not any(p.startswith(".") or p in BLOCKED for p in path.relative_to(ROOT).parts)):
            paths.add(path)
    for path in (ROOT/"paper_v6").rglob("*"):
        if path.is_file() and (path.suffix in {".tex",".bst",".sty",".txt",".bib"} or
                                path.parent.name=="generated_v6" and path.suffix==".pdf"):
            paths.add(path)
    for path in paths:
        selected["study/"+path.relative_to(ROOT).as_posix()] = path
    return selected


def package(review=None):
    subprocess.run([sys.executable, str(ROOT/"tmlr_upgrade/mechanistic_v6/mechanistic_audit_v6.py"), "--check"],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, str(ROOT/"tmlr_upgrade/frontier_v2/openrouter_results.py"), "--check"],
                   cwd=ROOT, check=True)
    pdf = (ROOT/"paper_v6/main.pdf").read_bytes()
    OUT.mkdir(exist_ok=True)
    product = OUT/"reproducibility-double-blind.zip"
    with tempfile.TemporaryDirectory(dir=OUT) as staging:
        temporary = Path(staging) / product.name
        with zipfile.ZipFile(temporary,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
            for name,path in sorted(members().items()):
                raw = path.read_bytes()
                check_member(name,raw)
                info = zipfile.ZipInfo(name,(2026,12,2,0,0,0))
                z.writestr(info,raw,compress_type=zipfile.ZIP_DEFLATED,compresslevel=6)
            check_citation_adjudication(z)
        temporary.replace(product)
    published = OUT/"revision-study-double-blind.pdf"
    published.write_bytes(pdf)
    manifest = {"track":"double-blind","pdf_path":"deliverables_v6/"+published.name,
                "reproducibility_zip":"deliverables_v6/"+product.name,
                "min_font_pt":7.0,"max_main_body_pages":12,
                "analysis_receipt":"evidence/analysis_receipt_v6.json","strict_analysis_receipt":True,
                "required_analysis_sections":REQUIRED_ANALYSIS_SECTIONS,"require_bound_analysis_artifacts":True,
                "require_license":True, "required_notices":["SciGen","CC BY-NC-SA 4.0","TabFact","CC BY 4.0",
                                                            "JmlrOrg/tmlr-style-file","LICENSE-TMLR-template.txt"],
                "freeze_file_in_zip":"study/evidence/study1_and_study2_freeze_manifest_v4.json",
                "release_urls":["https://github.com/UKPLab/SciGen", "https://openreview.net/forum?id=rkeJRhNYDH",
                                "https://aclanthology.org/2024.emnlp-main.499/"],
                "forbidden_identity_sha256":list(DEFAULT_FORBIDDEN_IDENTITY_SHA256)}
    if review:
        manifest["final_review"] = review
    path = ROOT/"release_manifest_v6.json"
    path.write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf8",newline="\n")
    print(published.name,digest(pdf),product.name,digest(product.read_bytes()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review",help="Existing independent review receipt, relative to study/")
    package(parser.parse_args().review)
