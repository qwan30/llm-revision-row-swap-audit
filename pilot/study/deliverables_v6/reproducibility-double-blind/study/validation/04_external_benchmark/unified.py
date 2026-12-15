"""Recompute matched editing and verification comparisons offline from released inputs."""
import csv
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

from scipy.stats import t

HERE = Path(__file__).resolve().parent
STUDY = next(p for p in HERE.parents if (p/"study3b/experiment.py").is_file())
sys.path.insert(0,str(STUDY/"study3b"))
import experiment as trial


def read(path):
    return json.loads(path.read_bytes())


def deterministic(prompt):
    draft = prompt.split("\nResults draft\n")[1].split("\n\n")[0]
    alias = re.search(r"test panel ([0-9A-F]{6}) ",draft).group(1)
    table = prompt.split("BM25 + RM3 nDCG@10\n")[1]
    matches = [line.split(" | ") for line in table.splitlines() if line.startswith(alias + " | ")]
    if len(matches)!=1 or len(matches[0])!=5 or matches[0][1:3]!=["test","3"]:
        raise ValueError("Ambiguous displayed row")
    replacements = iter(matches[0][-2:])
    revised, n = re.subn(r"(?<!\w)[01]\.\d{3}(?!\d)", lambda m:next(replacements), draft)
    if n != 2:
        raise ValueError("Unexpected draft")
    return {"lookup":revised,"copy":draft}


def csv_out(name,rows):
    with (HERE/name).open("w",encoding="utf8",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def editing():
    root=STUDY/"study3b"
    cases=read(root/"cases.json")[2:]
    outputs={p.stem.removeprefix("outputs_"):{r["job_key"]:r for r in read(p)}
             for p in sorted(root.glob("outputs_*.json"))}
    if len(cases)!=30 or len(outputs)!=4:
        raise ValueError("Incomplete study")
    rows=[]
    for case in cases:
        for arm in ("present","absent"):
            prompt=trial.make_prompt(case,arm)
            key=case["block"]+"/"+arm
            sha=hashlib.sha256(prompt.encode()).hexdigest()
            methods=deterministic(prompt)
            for name, records in outputs.items():
                rec=records[key]
                if rec["prompt_sha256"]!=sha or trial.digest(root/"freeze.json")!=rec["run_binding"]:
                    raise ValueError(key)
                methods[name]=rec["revision"]
            for name, revision in methods.items():
                rows.append(dict(block=case["block"],arm=arm,method=name,prompt_sha256=sha,
                                 output=revision,recurrence=trial.score(case,revision)))
    csv_out("matched_edits.csv",rows)
    results=[]
    for name in methods:
        scores={(r["block"],r["arm"]):r["recurrence"] for r in rows if r["method"]==name}
        p,a=([scores[c["block"],arm] for c in cases] for arm in ("present","absent"))
        diffs=[50*(x-y) for x,y in zip(p,a)]
        delta=statistics.mean(diffs)
        half=t.ppf(.975,29)*statistics.stdev(diffs)/len(diffs)**.5
        results.append(dict(method=name,present=sum(p),absent=sum(a),opportunities_per_arm=60,
                            delta_pp=delta,ci_low=delta-half,ci_high=delta+half))
    csv_out("unified_evaluation_results.csv",results)


def verification():
    root=STUDY/"postfreeze_verifiers"
    decisions=read(root/"decisions.json")
    items=[i for i in read(root/"inputs.json") if i["cohort"]=="S3"]
    if len(items)!=360 or len(set(i["id"] for i in items))!=360:
        raise ValueError("Invalid S3 population")
    rows=[]
    for name in ("schema","scoped","bespoke","schema_scoped","schema_bespoke"):
        pairs=[(i["gold"],decisions[i["id"]][name]) for i in items]
        rows.append(dict(method=name,flawed=sum(not g for g,p in pairs),false_accept=sum(not g and p for g,p in pairs),
                         clean=sum(g for g,p in pairs),false_reject=sum(g and not p for g,p in pairs)))
    csv_out("matched_verifiers.csv",rows)


if __name__=="__main__":
    editing()
    verification()
