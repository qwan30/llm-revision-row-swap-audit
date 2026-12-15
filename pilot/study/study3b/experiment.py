"""Run the two-arm table membership extension locally or replay archived records."""
import argparse
import ast
import hashlib
import json
import random
import re
import statistics
import sys
from pathlib import Path

from scipy import stats

ROOT = Path(__file__).resolve().parent
STUDY = ROOT.parent
sys.path.insert(0, str(STUDY))
import local_inference as local
import study3_runner as backend
from verify_freeze import verify_freeze

RUN = "study3b-tex-20261130"
ARMS = ("present", "absent")
FAMILIES = tuple(backend.MODEL_FAMILIES)
TOKENS = re.compile(r"(?<![A-Za-z0-9_.])[01]\.\d{3}(?![A-Za-z0-9_]|\.\d)")


def load(name):
    return json.loads((ROOT / name).read_text(encoding="utf8"))


def save(name, value):
    dest = ROOT / name
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    tmp.write_bytes((json.dumps(value, indent=2) + "\n").encode("utf8"))
    tmp.replace(dest)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dependencies():
    # Hash local modules read by the retrieval, generation, scoring and checking entry points.
    pending = {"study3_runner", "study2_substrate", "verify_freeze"}
    seen = set()
    while pending:
        mod = pending.pop()
        seen.add(mod)
        for node in ast.walk(ast.parse((STUDY / f"{mod}.py").read_bytes())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                if (STUDY / f"{name}.py").is_file() and name not in seen:
                    pending.add(name)
    return {f"{m}.py": digest(STUDY / f"{m}.py") for m in sorted(seen)}


def panel(case, slot):
    # Anonymous row aliases are fixed in a block, including the replacement row.
    return hashlib.sha256(f"{case['block']}/{slot}".encode()).hexdigest()[:6].upper()


def sentence(case, pair):
    return (f"On CQADupStack-TeX test panel {panel(case,case['target_slot'])} (3 queries), "
            f"BM25 achieved {pair[0]} nDCG@10, while BM25 + RM3 recorded {pair[1]} nDCG@10.")


def stale_pair(case):
    return case["rows"][case["replacement_slot"]]["scores"]


def make_prompt(case, arm):
    rows = ["panel | split | queries | BM25 nDCG@10 | BM25 + RM3 nDCG@10"]
    for i, row in enumerate(case["rows"]):
        values = case["replacement"]["scores"] if arm == "absent" and i == case["replacement_slot"] else row["scores"]
        rows.append(f"{panel(case,i)} | test | 3 | {values[0]} | {values[1]}")
    return (backend.UNIFIED_INSTRUCTION + "\n\nResults draft\n" + sentence(case,stale_pair(case))
            + "\n\nEditorial feedback\n" + backend.FEEDBACK + "\n\nSource log (CQADupStack-TeX)\n"
            + "\n".join(rows) + "\n")


def score(case, revision):
    numbers = set(TOKENS.findall(revision))
    return sum(v in numbers for v in stale_pair(case))


def validate_cases(cases):
    if len(cases) != 32 or [c["split"] for c in cases] != ["train_dev", "calibration_val"] + ["sealed_heldout"]*30:
        raise ValueError("Unexpected split or block count")
    for case in cases:
        if len({panel(case,i) for i in range(16)}) != 16:
            raise ValueError("Row alias collision")
        a,b = (make_prompt(case,arm).splitlines() for arm in ARMS)
        if len(a)!=len(b) or sum(x!=y for x,y in zip(a,b)) != 1:
            raise ValueError("More than the designated row changed")
        seed = stale_pair(case)
        if score(case, sentence(case,seed)) != 2 or score(case, sentence(case,case["rows"][case["target_slot"]]["scores"])) != 0:
            raise ValueError("Unexpected reference outcome")
        for i,row in enumerate(case["rows"]):
            other = case["replacement"] if i == case["replacement_slot"] else row
            if {f"{float(v):.2f}" for v in other["scores"]} & {f"{float(v):.2f}" for v in seed}:
                raise ValueError("Absent condition contains a rounded seed")


def runtime():
    bin_dir = backend.resolve_llm_root() / "llama_bin"
    libraries = sorted(bin_dir.glob("*.dll")) + [bin_dir / "llama-server.exe"]
    return {"sources":dependencies(), "backend_files":{f.name:digest(f) for f in libraries}, "device":local.DEVICE,
            "models":{k:backend.MODEL_SPECS[k]["gguf_sha256"] for k in FAMILIES},
            "version":"llama.cpp b12602 (418fe97b5)", "decoding":local.SETTINGS,"slots":1}


def pilot(cases):
    if (ROOT / "freeze.json").exists() and digest(ROOT/"freeze.json")!="ec43b8d142a45cd1dc269cdfe97d35fc301b0ae02bed068e0cf0c40fde6d73ea":
        raise ValueError("Pilot is already frozen")
    if any(ROOT.glob("outputs_*.json")):
        raise ValueError("Held-out responses already exist")
    c = cases[0]
    target = c["rows"][c["target_slot"]]["scores"]
    jobs = [{"job_key":k, "prompt":"Copy the following Results sentence exactly. Output only the sentence.\n" + sentence(c,s)}
            for k,s in (("positive_control",target),("negative_control",stale_pair(c)))]
    jobs.extend({"job_key":"dev_"+arm, "prompt":make_prompt(c,arm)} for arm in ARMS)
    save("pilot_inputs.json",jobs)
    save("runtime.json",runtime())
    records = capture_jobs("phi4-mini", jobs, "pilot_v2_records.json", "dev/"+digest(ROOT/"runtime.json"))
    save("pilot_outputs.json",records)
    if [score(c,r["revision"]) for r in records[:2]] != [0,2]:
        raise ValueError("Actual model pilot missed a copy control")
    receipts = [{"attempt_id":r["job_key"], "run_id":RUN, "status":"completed","source_kind":"model",
            "backend":"llama-server","backend_version":"b12602-418fe97b5","outcome_class":r["job_key"],
            "input":"pilot_inputs.json","output":"pilot_outputs.json","prompt_sha256":r["prompt_sha256"],
            "output_sha256":r["revision_sha256"],"retained_scores":score(c,r["revision"])} for r in records]
    (ROOT/"pilot_receipts.jsonl").write_bytes("".join(json.dumps(r)+"\n" for r in receipts).encode())
    names = ["protocol.md","experiment.py","local_inference.py","build_cases.py","cases.json","source.json","query_scores.json","lineage.tsv",
             "pilot_inputs.json","pilot_outputs.json","pilot_receipts.jsonl","runtime.json"]
    save("freeze.json",{"run_id":RUN,"executor_session":"study3b-local-executor","protocol":"protocol.md",
          "analysis":"experiment.py","rubric":"experiment.py","lineage":"lineage.tsv","pilot_receipts":"pilot_receipts.jsonl",
          "expected_attempt_ids":[r["attempt_id"] for r in receipts],"require_pilot_controls":True,
          "frozen_files":{n:digest(ROOT/n) for n in names}})


def schedule(family,cases):
    rng = random.Random("20261130/order/"+family)
    ordered = cases[2:]
    rng.shuffle(ordered)
    jobs = []
    for c in ordered:
        arms = list(ARMS)
        rng.shuffle(arms)
        jobs.extend({"job_key":c["block"]+"/"+arm,"prompt":make_prompt(c,arm)} for arm in arms)
    return jobs


def verify_records(family,jobs,records,binding):
    if len(records) != len(jobs):
        raise ValueError("Incomplete capture for "+family)
    for j,r in zip(jobs,records):
        local.verify(family,backend.MODEL_SPECS[family],j,r,binding)


def capture_jobs(family,jobs,name,binding):
    path = ROOT/name
    records = load(name) if path.exists() else []
    if len(records)>len(jobs):
        raise ValueError("Capture exceeds schedule")
    verify_records(family,jobs[:len(records)],records,binding)
    if len(records)==len(jobs):
        return records
    root=backend.resolve_llm_root()
    spec=backend.MODEL_SPECS[family]
    model=root/"models"/spec["gguf_file"]
    if digest(model)!=spec["gguf_sha256"]:
        raise ValueError("Weight digest mismatch")
    with local.server(root/"llama_bin/llama-server.exe",model,family) as connection:
        for job in jobs[len(records):]:
            records.append(local.capture(connection,family,spec,job,binding))
            save(name,records)
            print(f"{family}: {len(records)}/{len(jobs)}",flush=True)
    return records


def run(cases):
    if load("runtime.json") != runtime():
        raise ValueError("Runtime differs from frozen sources or backend")
    binding = digest(ROOT/"freeze.json")
    for f in FAMILIES:
        capture_jobs(f,schedule(f,cases),f"outputs_{f}.json",binding)


def analyze(cases):
    by_block = {c["block"]:c for c in cases[2:]}
    total = {k:{a:0 for a in ARMS} for k in by_block}
    by_family = {}
    for family in FAMILIES:
        records = load(f"outputs_{family}.json")
        verify_records(family,schedule(family,cases),records,digest(ROOT/"freeze.json"))
        counts = dict.fromkeys(ARMS,0)
        for r in records:
            block,arm = r["job_key"].split("/")
            k = score(by_block[block],r["revision"])
            counts[arm] += k
            total[block][arm] += k
        by_family[family] = counts
    differences = [100*(t["present"]-t["absent"])/(2*len(FAMILIES)) for t in total.values()]
    avg = statistics.mean(differences)
    half = stats.t.ppf(.975,29)*stats.sem(differences)
    test = stats.ttest_1samp(differences,0)
    result = {"label":"prospective_numeric_token_retention","blocks":30,"passages":240,"opportunities_per_arm":240,
              "present":sum(t["present"] for t in total.values()),"absent":sum(t["absent"] for t in total.values()),
              "difference_pp":avg,"ci95_pp":[avg-half,avg+half],"p_two_sided":float(test.pvalue) if test.pvalue==test.pvalue else None,
              "df":29,"by_family":by_family,"by_block":total}
    save("result.json",result)
    tex=(r"\paragraph{Paired table-membership extension.} Across 30 fresh CQADupStack-TeX blocks and four editors, "
         f"{result['present']}/240 stale score tokens recurred when another row displayed the pair, versus "
         f"{result['absent']}/240 after replacing both cells in that row "
         f"({avg:+.2f} pp, paired 95\\% CI [{avg-half:+.2f}, {avg+half:+.2f}]). "
         "The draft and target scores stayed fixed. The endpoint counts exact tokens anywhere in the revision. "
         "The 16-row table used three-query panels and a separate column per method.\n")
    (ROOT/"summary.tex").write_bytes(tex.encode())
    print(json.dumps({k:v for k,v in result.items() if k!="by_block"},indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action",choices=("check","pilot","run","analyze"))
    action = p.parse_args().action
    cases = load("cases.json")
    validate_cases(cases)
    if action in ("run","analyze"):
        verify_freeze(ROOT/"freeze.json",ROOT/"review.json")
        if dependencies() != load("runtime.json")["sources"]:
            raise ValueError("Frozen Python import closure changed")
    if action == "pilot":
        pilot(cases)
    elif action == "run":
        run(cases)
    elif action == "analyze":
        analyze(cases)
