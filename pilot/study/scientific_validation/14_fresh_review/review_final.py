"""Run an isolated local Qwen review against frozen page text and embedded source evidence."""
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

import pymupdf

HERE=Path(__file__).resolve().parent
STUDY=HERE.parents[1]
sys.path.insert(0,str(STUDY/"study3b"))
import local_inference as local


def run():
    root=STUDY.parents[1]/"local_llm"
    model=root/"models/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
    with model.open("rb") as h:
        digest=hashlib.file_digest(h,"sha256").hexdigest()
    if digest!="65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423":
        raise ValueError("Weights differ")
    d=HERE.parent/"13_manuscript_revision/study/deliverables"
    pdf=d/"revision-study-double-blind.pdf"
    bundle=d/"reproducibility-double-blind.zip"
    pdf_hash=local.sha(pdf.read_bytes())
    with pymupdf.open(pdf) as doc:
        chunks=[]
        for page in doc:
            # Read columns from the left to right, omitting marginal line numbers.
            lines=[s.strip() for s in page.get_text().splitlines() if not re.fullmatch(r"\s*\d{1,4}\s*",s)]
            txt="\n".join(lines)
            for start in range(0,len(txt),2900):
                chunks.append((f"p{page.number+1}/{start}",txt[start:start+2900]))
    with zipfile.ZipFile(bundle) as z:
        def content(p):
            return z.read("study/"+p).decode()
        raw=content("validation/04_external_benchmark/cross_dataset/tabfact_results.json")
        endpoints=content("validation/05_statistical_audit/robustness_analysis.csv").splitlines()
        chunks.append(("artifact-cross-check",raw+"\n"+"\n".join(x for x in endpoints if x.startswith(("S3B,exact,","S3B,target_method,","S3-W1,error,")))+"\n"+content("validation/04_external_benchmark/matched_verifiers.csv")+"\nAbstract:\n"+chunks[0][1][:1400]))
    with local.server(root/"llama_bin/llama-server.exe",model,"validation-reader") as conn:
        base,token,alias=conn
        with (HERE/"fresh_review.jsonl").open("w",encoding="utf8") as h:
            for key,excerpt in chunks:
                prompt=("You are an independent skeptical internal scientific reviewer. Read the following extract of a final paper or archive evidence. State one specific checkable error or interpretive limitation with the exact relevant number if present. If insufficient evidence say so. Never assume a violation from omitted context. Do not invent numbers. Answer in 35 words or fewer.\n"+excerpt)
                payload={"model":alias,"messages":[{"role":"user","content":prompt}],"temperature":0,"seed":42,"max_tokens":90,"cache_prompt":False}
                r=local.read_url(base+"/v1/chat/completions",token,payload)
                assert r["model"]==alias and r["usage"]["prompt_tokens"]+r["usage"]["completion_tokens"]<=2048
                h.write(json.dumps(dict(key=key,prompt=prompt,reply=r["choices"][0],usage=r["usage"],pdf=pdf_hash,zip=local.sha(bundle.read_bytes()),model_sha256=digest))+"\n")
                h.flush()


if __name__=="__main__":
    run()
