"""Prepare fixed hosted-model inputs, collect after authorization, and analyze locally."""
import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from urllib.request import Request, urlopen

from scipy import stats

HERE=Path(__file__).resolve().parent
STUDY=next(p for p in HERE.parents if (p/"study3b/experiment.py").is_file())
sys.path[:0]=[str(STUDY/"study3b"),str(STUDY)]
import experiment
import study3_runner
import study3_scorer

MODELS={"openai":"gpt-5.4-2026-03-05","anthropic":"claude-sonnet-4-6"}
INPUT=HERE/"frozen_prompts.json"
LOCK=HERE/"frontier_freeze.json"


def read(path):
    return json.loads(path.read_bytes())


def sha(data):
    return hashlib.sha256(data).hexdigest()


def analysis_inputs():
    # Include local helper modules as well as the two case files supplying expected labels.
    files = sorted({*STUDY.glob("*.py"), *(STUDY / "study3b").glob("*.py"),
                    STUDY / "evidence/v5_prospective/cases_v5.json", STUDY / "study3b/cases.json"})
    return {p.relative_to(STUDY).as_posix(): sha(p.read_bytes()) for p in files}


def cases():
    wave=read(STUDY/"evidence/v5_prospective/cases_v5.json")["blocks"]
    tex=read(STUDY/"study3b/cases.json")
    return ({b["group"]:b for b in wave if b["split_role"]=="sealed_heldout"},
            {b["block"]:b for b in tex if b["split"]=="sealed_heldout"})


def prepare():
    wave,tex=cases()
    rng=random.Random(20261201)
    jobs=[]
    for study,caseset,arms,make in [("wave1",wave,["stale","placeholder"],study3_runner.build_study3_prompt),
                                    ("study3b",tex,["present","absent"],experiment.make_prompt)]:
        groups=sorted(caseset)
        rng.shuffle(groups)
        for block in groups:
            order=arms[:]
            rng.shuffle(order)
            for arm in order:
                prompt=make(caseset[block],arm)
                jobs.append(dict(id=f"{study}/{block}/{arm}",prompt=prompt,sha256=sha(prompt.encode())))
    if len(jobs)!=120 or len({r["id"] for r in jobs})!=120:
        raise ValueError("Invalid experiment population")
    data=json.dumps(jobs,ensure_ascii=False,indent=2).encode()
    lock=dict(analysis_inputs=analysis_inputs(),prompts_sha256=sha(data),models=MODELS,script_sha256=sha(Path(__file__).read_bytes()),
              protocol_sha256=sha((HERE/"frontier_model_experiment_protocol.md").read_bytes()))
    if LOCK.exists() and read(LOCK)!=lock:
        raise ValueError("Frozen experiment changed; record an amendment in a separate copy")
    INPUT.write_bytes(data)
    LOCK.write_text(json.dumps(lock,indent=2),encoding="utf8")
    print(len(jobs),"prompts,",sum(len(r["prompt"].encode()) for r in jobs),"UTF-8 bytes per model")


def collect(provider,authorized):
    if not authorized:
        raise SystemExit("Owner authorization for this provider, data transfer and spend is required.")
    model=MODELS[provider]
    jobs=read(INPUT)
    dest=HERE/(provider+"_responses")
    dest.mkdir(exist_ok=True)
    for job in jobs:
        path=dest/(job["id"].replace("/","_")+".json")
        if path.exists():
            checked(job,path,model)
            continue
        msg=[{"role":"user","content":job["prompt"]}]
        if provider=="openai":
            url="https://api.openai.com/v1/chat/completions"
            headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"]}
            payload=dict(model=model,messages=msg,max_completion_tokens=160,reasoning_effort="none",temperature=0,store=False)
        else:
            url="https://api.anthropic.com/v1/messages"
            headers={"x-api-key":os.environ["ANTHROPIC_API_KEY"],"anthropic-version":"2023-06-01"}
            payload=dict(model=model,messages=msg,max_tokens=160,temperature=0)
        req=Request(url,data=json.dumps(payload).encode(),headers={**headers,"Content-Type":"application/json"})
        with urlopen(req,timeout=180) as response:
            raw=json.load(response)
        text=(raw["choices"][0]["message"]["content"] if provider=="openai" else
              "".join(c["text"] for c in raw["content"] if c["type"]=="text"))
        record=dict(id=job["id"],prompt_sha256=job["sha256"],model=raw["model"],revision=text,
                    output_sha256=sha(text.encode()),raw=raw)
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record,ensure_ascii=False),encoding="utf8")
        checked(job,tmp,model)
        tmp.replace(path)


def checked(job,path,model):
    r=read(path)
    if (r["id"],r["prompt_sha256"],r["model"],r["output_sha256"])!=(
            job["id"],sha(job["prompt"].encode()),model,sha(r["revision"].encode())):
        raise ValueError("Response identity or digest differs")
    return r["revision"]


def analyze(provider):
    wave,tex=cases()
    counts=defaultdict(dict)
    for job in read(INPUT):
        path=HERE/(provider+"_responses")/(job["id"].replace("/","_")+".json")
        text=checked(job,path,MODELS[provider])
        study,block,arm=job["id"].split("/")
        if study=="study3b":
            k=experiment.score(tex[block],text)
        else:
            b=wave[block]
            sc=study3_scorer.score_passage_v5(text,b["targets"],b["shown_rows_16"],b["stale_seed_scores"])
            k=sum(c["label"]!="correct" for c in sc["target_claims"])
        counts[study,block][arm]=k
    for study,a,b in [("wave1","stale","placeholder"),("study3b","present","absent")]:
        deltas=[50*(v[a]-v[b]) for (s,_),v in counts.items() if s==study]
        mean=sum(deltas)/len(deltas)
        half=stats.t.ppf(.975,29)*stats.sem(deltas)
        pairs = [values for (name, _), values in counts.items() if name == study]
        arm_means = {arm: 50 * sum(values[arm] for values in pairs) / len(pairs) for arm in (a, b)}
        print(json.dumps(dict(provider=provider,study=study,blocks=len(pairs),arm_percent=arm_means,
                              difference_pp=mean,ci95_pp=[mean-half,mean+half])))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=["prepare","collect","analyze"])
    cli.add_argument("--provider",choices=MODELS)
    cli.add_argument("--owner-authorized",action="store_true")
    args=cli.parse_args()
    if args.action=="prepare":
        prepare()
    else:
        if not args.provider:
            cli.error("Choose a provider")
        lock=read(LOCK)
        if (analysis_inputs()!=lock["analysis_inputs"] or sha(INPUT.read_bytes())!=lock["prompts_sha256"] or lock["models"]!=MODELS or
                sha(Path(__file__).read_bytes())!=lock["script_sha256"] or
                sha((HERE/"frontier_model_experiment_protocol.md").read_bytes())!=lock["protocol_sha256"]):
            raise ValueError("Inputs or configuration changed")
        if args.action=="collect":
            collect(args.provider,args.owner_authorized)
        else:
            analyze(args.provider)
