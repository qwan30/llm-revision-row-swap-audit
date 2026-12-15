"""Read captured generations, frozen protocols and labels; only write audit products."""
import csv
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
E = ROOT / "evidence"
W = E / "v5_prospective"
B = ROOT / "study3b"
sys.path[:0] = [str(ROOT), str(B)]
import schema_gate_v5
import study3_runner
import study3_scorer
import experiment
import local_inference

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def digest(data):
    return hashlib.sha256(data).hexdigest()

def write(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")

def table(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def freeze_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def exact_flip(counts):
    # Integer scores allow exact enumeration of the signed sum via convolution.
    distribution = {0: 1}
    for x in counts:
        d = Counter()
        for k, n in distribution.items():
            d[k+x] += n
            d[k-x] += n
        distribution = d
    return sum(n for v,n in distribution.items() if abs(v) >= abs(sum(counts))) / 2**len(counts)

robust = []
def contrast(rows, first, second, outcome, dataset, denominator=2):
    """One record per block, arm and fixed editor. Outcome is a count per passage."""
    grid = {(r["block"],r["model"],r["arm"]):r[outcome] for r in rows}
    models = sorted({r["model"] for r in rows})
    blocks = sorted({r["block"] for r in rows})
    data = np.array([[grid[b,m,first]-grid[b,m,second] for m in models] for b in blocks])
    changes = data.mean(axis=1)*100/denominator
    avg = float(changes.mean())
    ci = stats.t.interval(.95,len(blocks)-1, loc=avg, scale=stats.sem(changes)) if np.std(changes) else (avg, avg)
    rng = np.random.default_rng(20261201)
    boot = np.quantile(rng.choice(changes,(50000,len(blocks))).mean(axis=1), [.025,.975])
    per_model = {m:float(data[:,i].mean()*100/denominator) for i,m in enumerate(models)}
    lomo = {m:float(np.delete(data,i,axis=1).mean()*100/denominator) for i,m in enumerate(models)}
    lobo = (len(blocks)*avg-changes)/(len(blocks)-1)
    counts = {a:sum(grid[b,m,a] for b in blocks for m in models) for a in (first,second)}
    info = dict(arms=[first,second],counts=counts,opportunities_per_arm=len(grid)//len({r["arm"] for r in rows})*denominator,
        difference_pp=avg,paired_t95_pp=list(ci),block_bootstrap95_pp=list(boot),
        block_t_p=float(stats.ttest_1samp(changes,0).pvalue) if np.std(changes) else None,
        exact_block_signflip_p=exact_flip(data.sum(axis=1).tolist()),
        per_model_pp=per_model,leave_one_model_out_pp=lomo,leave_one_block_out_minmax_pp=[float(min(lobo)),float(max(lobo))],
        block_differences_pp=dict(zip(blocks,changes.tolist())))
    robust.append(dict(study=dataset,endpoint=outcome,contrast=f"{first} minus {second}",events_first=counts[first],events_second=counts[second],
        n_per_arm=info["opportunities_per_arm"],blocks=len(blocks),effect_pp=avg,t95_lower=ci[0],t95_upper=ci[1],
        bootstrap_lower=boot[0],bootstrap_upper=boot[1],exact_block_flip_p=info["exact_block_signflip_p"],
        lobo_min=min(lobo),lobo_max=max(lobo),lomo_min=min(lomo.values()),lomo_max=max(lomo.values())))
    return info

def lineage(path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))

def unique_units(rows):
    return {r["source_group_id"] for r in rows}

def audit_wave():
    original = freeze_module("original_s3_scorer", W/"frozen_code/study3_scorer.py")
    cases = {c["group"]:c for c in read(W/"cases_v5_ext.json")["blocks"] if c["split_role"]=="sealed_heldout"}
    gold = read(E/"gold_v5/study3_reconciled_gold_v5.json")["gold_by_job_key"]
    rows, verifier = [], []
    labels = defaultdict(Counter)
    files = ["heldout_raw_generations_v5.json","heldout_oot_generations_v5.json"]
    capture = {k:v for f in files for k,v in read(W/f).items()}
    receipts = {r["attempt_id"]:r for f in ["heldout_receipts_v5.jsonl","heldout_oot_receipts_v5.jsonl"]
                for line in (W/f).read_text().splitlines() if (r:=json.loads(line))}
    assert set(capture)==set(gold)==set(receipts) and len(capture)==360
    for key, rec in capture.items():
        _, b, a, m = key.split("::")
        c = cases[b]
        prose = rec["revision"]
        prompt = study3_runner.build_study3_prompt(c,a)
        assert digest(prompt.encode())==rec["prompt_sha256"]==receipts[key]["prompt_sha256"]
        assert digest(prose.encode())==rec["revision_sha256"]==receipts[key]["revision_sha256"]
        assert rec["temperature"]==0 and rec["seed"]==42 and rec["attempts"]==1
        assert study3_runner.MODEL_SPECS[m]["gguf_sha256"]==rec["model_sha256"]
        seed = c["out_of_table_stale_scores"] if a=="out_of_table_stale" else c["stale_seed_scores"]
        scored = study3_scorer.score_passage_v5(prose,c["targets"],c["shown_rows_16"],seed)
        claims = scored["target_claims"]
        assert len(claims)==2
        if a!="out_of_table_stale":
            fixed = original.score_passage_v5(prose,c["targets"],c["shown_rows_16"],seed)["target_claims"]
            for older,current in zip(fixed,claims):
                assert all(older[k]==current[k] for k in ("label","reported_score","exact_stale_seed_retention"))
        lab = [x["label"] for x in claims]
        labels[a].update(lab)
        known = [x for x in claims if x["reported_score"] is not None and re.fullmatch(r"[01]\.\d{3}",str(x["reported_score"]))]
        wrong = sum(x["reported_score"]!=x["expected_score"] for x in known)
        rows.append(dict(block=b,arm=a,model=m,error=sum(x!="correct" for x in lab),any_passage=int(any(x!="correct" for x in lab)),
            ambiguity_as_correct=sum(x not in ("correct","ambiguous") for x in lab),
            wrong_literal=wrong,seed=sum(x["exact_stale_seed_retention"] for x in claims),
            scope_ambiguity=sum(x=="ambiguous" for x in lab),order=rec.get("call_order_in_pair"),empty=not prose.strip()))
        decision = schema_gate_v5.evaluate_passage_v5(schema_gate_v5.strip_ids(prose),schema_gate_v5.TableSchema.from_rows(c["shown_rows_16"],c["targets"]),pre_audit_locked=True)["v5_accept"]
        verifier.append(dict(key=key,block=b,valid=gold[key]["gold_passage_valid"],accept=decision))
    w1 = [r for r in rows if r["arm"]!="out_of_table_stale"]
    results = {k:contrast(w1,"stale","placeholder",k,"S3-W1",1 if k=="any_passage" else 2)
               for k in ("error","any_passage","ambiguity_as_correct","wrong_literal","seed")}
    results["wave2"] = [contrast(rows,x,y,"error","S3-wave2") for x,y in [("out_of_table_stale","placeholder"),("stale","out_of_table_stale")]]
    block_effect = results["error"]["block_differences_pp"]
    domains = sorted({c["subforum"] for c in cases.values()})
    dom = {d:mean(v for b,v in block_effect.items() if cases[b]["subforum"]==d) for d in domains}
    l = lineage(W/"lineage_v5.tsv")
    assert len(l)==len(unique_units(l))
    verifier_counts = Counter((bool(v["valid"]),bool(v["accept"])) for v in verifier)
    pos_blocks = {v["block"] for v in verifier if not v["valid"]}
    results.update(label_counts=labels, model_generations=len(rows),empty_generations=sum(r["empty"] for r in rows),
        arm_order_first=Counter(r["arm"] for r in w1 if r["order"]==0),domain_difference_pp=dom,
        exact_domain_flip_p=exact_flip([round(v*40/100) for v in dom.values()]),
        lineage=dict(records=len(l),unique_qualified_queries=len(unique_units(l)),blocks=len(set(r["block_id"] for r in l))),
        verifier=dict(flawed=sum(not v["valid"] for v in verifier),clean=sum(v["valid"] for v in verifier),
            false_accept=verifier_counts[False,True],false_reject=verifier_counts[True,False],blocks_with_flawed=len(pos_blocks),
            false_rejected_ids=[v["key"] for v in verifier if v["valid"] and not v["accept"]]),
        files={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in [W/f for f in files]+[W/"cases_v5_ext.json",W/"frozen_code/study3_scorer.py",E/"gold_v5/study3_reconciled_gold_v5.json"]})
    write("study3_reanalysis.json",results)
    return results

# Case-level semantic decisions follow direct reading of all exact-positive revisions
# with the row aliases and the two scores visible. This is a single unblinded AI read.
OTHER_PANEL = {
    "llama3.1-8b":set("T28 T15 T23 T05 T21 T11 T14 T27".split()),
    "mistral-7b":set("T29 T09 T23 T26 T05 T27 T18".split()),
    "qwen2.5-7b":set("T18 T17 T14 T08 T15 T21".split())}

def scope_code(block,arm,model):
    if arm=="present" and block in OTHER_PANEL.get(model, set()):
        return "other_named_panel"
    if model=="mistral-7b" and (block=="T11" or (block=="T25" and arm=="present")):
        return "missing_or_unknown_panel"
    if model=="mistral-7b" and block=="T29" and arm=="absent":
        return "opposite_method_target_panel"
    return "corresponding_method_target_panel"

STRICT = re.compile(r"(?<![A-Za-z0-9_.])([01]\.[0-9]{3})(?![A-Za-z0-9_]|\.[0-9])")
NUMBER = re.compile(r"(?<![\w.])[-+]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][-+]?[0-9]+)?(?![\w]|\.\d)")

def membership():
    allcases = read(B/"cases.json")
    cases = {c["block"]:c for c in allcases if c["split"]=="sealed_heldout"}
    runtime = read(B/"runtime.json")
    freeze = digest((B/"freeze.json").read_bytes())
    assert all(digest((B/f).read_bytes())==s for f,s in read(B/"freeze.json")["frozen_files"].items())
    sources=read(B/"query_scores.json")
    l = lineage(B/"lineage.tsv")
    prior = lineage(E/"v4_deconfounded/lineage_v4.tsv")
    assert len(l)==len(unique_units(l))==1920 and not unique_units(l)&unique_units(prior)
    assert {x.removeprefix("tex:") for x in unique_units(l)}==set(sources)
    construction, gaps, signs = Counter(), defaultdict(list), Counter()
    for c in allcases:
        for row in c["rows"]+[c["replacement"]]:
            assert [f"{mean(sources[q][m] for q in row['ids']):.3f}" for m in ("BM25","BM25 + RM3")]==row["scores"]
        if c["block"] not in cases:
            continue
        p,a=(experiment.make_prompt(c,arm).splitlines() for arm in ("present","absent"))
        changes=[(x.split(" | "),y.split(" | ")) for x,y in zip(p,a) if x!=y]
        assert len(p)==len(a) and len(changes)==1 and changes[0][0][:3]==changes[0][1][:3]
        t,s,v=(list(map(Decimal,row["scores"])) for row in (c["rows"][c["target_slot"]],c["rows"][c["replacement_slot"]],c["replacement"]))
        assert all(re.fullmatch(r"\d\.\d{3}",n) for row in [c["replacement"]]+c["rows"] for n in row["scores"])
        available = {Decimal(n) for i,row in enumerate(c["rows"]) if i!=c["replacement_slot"] for n in row["scores"]}|set(v)
        assert not available&set(s) and c["replacement_slot"]!=c["target_slot"] and len(c["rows"])==16
        construction["two_changed_cells"]+=sum(x!=y for x,y in zip(s,v))==2
        sign=lambda x: int(x>0)-int(x<0)
        signs["replacement_row_direction_changed"]+=sign(s[1]-s[0])!=sign(v[1]-v[0])
        signs["replacement_row_tie"]+=v[1]==v[0]
        signs["stale_row_tie"]+=s[1]==s[0]
        for x,y,z in zip(t,s,v):
            gaps["stale_to_target"].append(float(abs(y-x)))
            gaps["replacement_to_target"].append(float(abs(z-x)))
            signs["cell_side_changed_vs_target"]+=sign(y-x)!=sign(z-x)
    rows, ledger, times, classes=[],[],{},defaultdict(Counter)
    for path in sorted(B.glob("outputs_*.json")):
        records=read(path)
        family=records[0]["model_family"]
        jobs=experiment.schedule(family,allcases)
        assert len(jobs)==len(records)==60 and len({r["response"]["id"] for r in records})==60
        deltas=[]
        for i,(r,j) in enumerate(zip(records,jobs)):
            b,arm=r["job_key"].split("/")
            c=cases[b]
            local_inference.verify(family,study3_runner.MODEL_SPECS[family],j,r,freeze)
            assert runtime["decoding"]==r["decoding"] and r["attempts"]==1
            assert r["response"]["system_fingerprint"]=="b12602-418fe97b5"
            if i%2:
                assert records[i-1]["job_key"].split("/")[0]==b
                deltas.append(r["response"]["created"]-records[i-1]["response"]["created"])
            seed=c["rows"][c["replacement_slot"]]["scores"]
            prose=r["revision"]
            found=set(STRICT.findall(prose))
            nums=[Decimal(x.group()) for x in NUMBER.finditer(prose)]
            exact=[x for x in seed if x in found]
            status=scope_code(b,arm,family)
            classes[arm][status]+=len(exact)
            digits=[n for n in nums if n>=0 and n<=1]
            q2=lambda n:n.quantize(Decimal(".01"),rounding=ROUND_HALF_UP)
            q3=lambda n:n.quantize(Decimal(".001"),rounding=ROUND_HALF_UP)
            rows.append(dict(block=b,arm=arm,model=family,exact=len(exact),target_method=len(exact) if status=="corresponding_method_target_panel" else 0,
                include_unclear=len(exact) if status in ("corresponding_method_target_panel","missing_or_unknown_panel") else 0,
                substring=sum(x in prose for x in seed),numeric_exact=sum(Decimal(x) in digits for x in seed),
                rounded3=sum(Decimal(x) in {q3(n) for n in digits} for x in seed),
                rounded2=sum(q2(Decimal(x)) in {q2(n) for n in digits} for x in seed),order=i%2,
                elapsed_ms=r["response"]["timings"]["prompt_ms"]+r["response"]["timings"]["predicted_ms"],
                empty=not prose.strip(),multiple_scores=len(STRICT.findall(prose))>2))
            if exact:
                ledger.append(dict(block=b,arm=arm,model=family,revision_sha256=r["revision_sha256"],target_alias=experiment.panel(c,c["target_slot"]),
                    distractor_alias=experiment.panel(c,c["replacement_slot"]),seed_BM25=seed[0],seed_RM3=seed[1],retained=" ".join(exact),interpretation=status,revision=prose))
        ts=[r["response"]["created"] for r in records]
        assert sorted(ts)==ts
        iso=lambda t:datetime.fromtimestamp(t,timezone.utc).isoformat()
        times[family]=dict(first_utc=iso(ts[0]),last_utc=iso(ts[-1]),within_pair_gap_seconds=[min(deltas),median(deltas),max(deltas)],
            present_first=sum(r["job_key"].endswith("/present") for r in records[::2]))
    table("study3b_attribution_ledger.csv",ledger)
    subset_reports={k:contrast(rows,"present","absent",k,"S3B") for k in ["exact","target_method","include_unclear","numeric_exact","rounded3","rounded2","substring"]}
    order_effects={}
    grid={(r["block"],r["model"],r["arm"]):r for r in rows}
    for order in [0,1]:
        entries=[(r,grid[r["block"],r["model"],"absent"]) for r in rows if r["arm"]=="present" and r["order"]==order]
        order_effects[str(order)]=dict(pairs=len(entries),difference_pp=mean(50*(x["exact"]-y["exact"]) for x,y in entries))
    controls={s:dict(exact=STRICT.findall(s),decimal=[str(Decimal(n.group())) for n in NUMBER.finditer(s)]) for s in
              ["0.565","10.565","0.5650",".565","5.65e-1","0.565.","A0.565","0.5652","0.57","0.565 and 0.565"]}
    subset_reports.update(receipts=len(rows),empty=sum(r["empty"] for r in rows),scope_positive_passages=len(ledger),scope_class_counts=classes,
        more_than_two_exact_precision_occurrences=sum(r["multiple_scores"] for r in rows),numeric_controls=controls,
        timing_utc=times,order_sensitivity=order_effects,mean_capture_ms_by_arm={a:mean(r["elapsed_ms"] for r in rows if r["arm"]==a) for a in ["present","absent"]},
        stimulus_checks=construction,design_variation=signs,mean_abs_gap={k:mean(v) for k,v in gaps.items()},
        heldout_slots=Counter(c["target_slot"] for c in cases.values()),lineage=dict(all_assigned=len(l),prior_study2_tex=len([r for r in prior if r["source_group_id"].startswith("tex:")]),overlap=0,source_query_scores=len(sources)),
        hashes={str(p.relative_to(ROOT)):digest(p.read_bytes()) for p in [B/"cases.json",B/"freeze.json",B/"lineage.tsv",B/"runtime.json",*sorted(B.glob("outputs_*.json"))]})
    write("study3b_reanalysis.json",subset_reports)
    return subset_reports

if __name__=="__main__":
    a=audit_wave()
    b=membership()
    table("robustness_analysis.csv",robust)
    for study,key in [(a,"error"),(b,"exact"),(b,"target_method")]:
        print(key,study[key]["counts"],study[key]["difference_pp"],study[key]["paired_t95_pp"])
