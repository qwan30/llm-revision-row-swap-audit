"""Reviewer B's independent arithmetic on the published v7 ZIP. Supply its extracted study/ directory."""
import argparse
import csv
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

from scipy.stats import t

def read(path):
    return json.loads(path.read_bytes())

def tab(path, delim):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=delim))

def counts_and_interval(first, second, slots):
    assert set(first) == set(second)
    diff = [first[k] - second[k] for k in sorted(first)]
    pp = [100*x/slots for x in diff]
    estimate = statistics.mean(pp)
    half = t.ppf(0.975, len(pp)-1) * statistics.stdev(pp) / math.sqrt(len(pp))
    freq = {0: 1}
    for x in diff:
        new = Counter()
        for total, n in freq.items():
            new[total + x] += n
            new[total - x] += n
        freq = new
    extreme = sum(n for total, n in freq.items() if abs(total) >= abs(sum(diff)))
    return {"blocks":len(diff), "counts":[sum(first.values()),sum(second.values())],
            "denominator_per_arm":len(diff)*slots, "pp":estimate, "interval":[estimate-half,estimate+half],
            "exact_two_sided_signflip":str(Fraction(extreme,2**len(diff)))}

def audit(study):
    sys.path.insert(0,str(study))
    import study3_scorer
    import schema_gate_v5
    out = {}
    wave_dir = study/"evidence/v5_prospective"
    blocks = {b["group"]:b for b in read(wave_dir/"cases_v5_ext.json")["blocks"]}
    errors = defaultdict(Counter)
    labels = defaultdict(Counter)
    donor = Counter()
    n_pass = Counter()
    for name in ("heldout_raw_generations_v5.json","heldout_oot_generations_v5.json"):
        for k,row in read(wave_dir/name).items():
            _,group,arm,_ = k.split("::")
            b = blocks[group]
            raw = row["revision"]
            assert hashlib.sha256(raw.encode()).hexdigest() == row["revision_sha256"]
            frozen = study3_scorer.score_passage_v5(raw, b["targets"], b["shown_rows_16"], b["stale_seed_scores"])
            fails = 0
            for c in frozen["target_claims"]:
                labels[arm][c["label"]] += 1
                fails += int(c["label"] != "correct")
                donor[arm] += int(c.get("reported_score") == b["stale_seed_scores"][c["method"]])
            errors[arm][group] += fails
            n_pass[arm] += int(fails > 0)
    out["wave1"]=counts_and_interval(errors["stale"],errors["placeholder"],8)
    out["wave2_vs_placeholder"]=counts_and_interval(errors["out_of_table_stale"],errors["placeholder"],8)
    out["wave_labels"],out["passages_with_error"],out["wave_donor_match"]=dict(labels),dict(n_pass),dict(donor)

    supplement=study/"tmlr_upgrade"
    rows=tab(supplement/"study3c_blind/slots.tsv","\t")
    group_counts=defaultdict(lambda:defaultdict(Counter))
    unequal=changed=0
    for r in rows:
        assert r["read_A"] == r["read_B"]
        arm=r["arm"]
        block=r["block"]
        for kind,col in (("parser","parser"),("readers","read_A")):
            hit=r["stale"] in r[col].split(",")
            group_counts[kind][arm][block] += hit
        diff=r["parser"] != r["read_A"]
        changed += ((r["stale"] in r["read_A"].split(",")) != (r["stale"] in r["parser"].split(",")))
        unequal += diff
        flagged=diff or r["review_unresolved"]=="1" or r["review_contradiction"]=="1"
        adverse=arm=="absent" if flagged else r["stale"] in r["read_A"].split(",")
        group_counts["adverse"][arm][block]+=adverse
    out["3c"]={k:counts_and_interval(v["present"],v["absent"],8) for k,v in group_counts.items()}
    out["3c_readers"]={"slots":len(rows),"different_sets_from_parser":unequal,"changed_stale_flags":changed}
    gaps=[]
    for b in read(supplement/"study3c/cases.json"):
        if b["split"]!="sealed_heldout":
            continue
        target,orig,repl=[[Decimal(x) for x in s] for s in
                          (b["rows"][b["target_slot"]]["scores"],b["rows"][b["replacement_slot"]]["scores"],b["replacement"]["scores"])]
        assert (orig[0]-orig[1])*(repl[0]-repl[1])>0
        assert all((a-x)*(z-x)>0 for a,z,x in zip(orig,repl,target))
        gaps.append(abs(sum(abs(a-x)-abs(z-x) for a,z,x in zip(orig,repl,target))/2))
    out["3c_max_pair_distance_delta"]=str(max(gaps))
    sdir=supplement/"external_prose"
    cases={c["block"]:c for c in read(sdir/"cases.json") if c["split"]=="sealed_heldout"}
    pattern=re.compile(r"(?<![A-Za-z0-9_.])[-+−]?(?:\d+\.\d+|\.\d+|\d+)(?![A-Za-z0-9_]|\.\d)")
    numeric=lambda x:Decimal(x.replace("−","-"))
    scigen=defaultdict(lambda:defaultdict(Counter))
    bg=defaultdict(lambda:defaultdict(Counter))
    bg_n=Counter()
    exact=0
    for c in cases.values():
        target_row=c["rows"][c["target_row_index"]]
        spans=c["spans"]
        repaired=c["masked_draft"]
        for j,col in enumerate(c["target_col_indices"]):
            m=re.fullmatch(r"(-?(?:\d+\.\d+|\.\d+))\s*[%*†‡]?",target_row[col])
            repaired=repaired.replace("<VAL_"+str(j+1)+">",m[1])
        exact += repaired.encode()==c["human_draft"].encode()
        bg_n[c["block"]]=sum(1 for m in pattern.finditer(c["human_draft"])
                            if list(m.span()) not in spans)
    for path in sorted(sdir.glob("outputs_*.json")):
        for rec in read(path):
            block,arm=rec["job_key"].split("/")
            c=cases[block]
            raw=rec["revision"]
            assert hashlib.sha256(raw.encode()).hexdigest()==rec["revision_sha256"]
            have={numeric(m.group()) for m in pattern.finditer(raw)}
            for metric,key in (("donor","stale_values"),("target","target_values")):
                scigen[metric][arm][block]+=sum(numeric(v) in have for v in c[key])
            bg["counts"][arm][block]+=sum(numeric(m.group()) in have for m in pattern.finditer(c["human_draft"])
                                           if list(m.span()) not in c["spans"])
    arm_m,arm_d,arm_r="mask_then_revise","direct_stale","regenerate_from_table"
    out["SciGen"]={metric:{arm:sum(groups.values()) for arm,groups in v.items()} for metric,v in scigen.items()}
    out["SciGen"]["donor_mask_vs_direct"]=counts_and_interval(scigen["donor"][arm_m],scigen["donor"][arm_d],8)
    out["SciGen"]["target_mask_vs_table"]=counts_and_interval(scigen["target"][arm_m],scigen["target"][arm_r],8)
    out["SciGen"]["exact_restored"]=exact
    out["SciGen"]["background"]={arm:sum(v.values()) for arm,v in bg["counts"].items()}
    out["SciGen"]["background"]["denom"]=4*sum(bg_n.values())
    out["SciGen"]["background"]["article_mean_mask_minus_table"]=statistics.mean(
        100*(bg["counts"][arm_m][block]-bg["counts"][arm_r][block])/(4*n)
        for block,n in bg_n.items() if n)
    out["SciGen"]["tier"]=Counter(c["source_tier"] for c in cases.values())

    tabdir=supplement/"external_verifier"
    tf=read(tabdir/"tabfact200_items.json")["items"]
    lbl={r["prompt_sha256"]:int(r["label"]) for r in tf}
    older={r["prompt_sha256"] for r in read(study/"validation/04_external_benchmark/cross_dataset/tabfact_items.json")["items"]}
    assert older <= set(lbl) and len(older)==48 and len(lbl)==len(tf)==200
    de=read(tabdir/"tabfact200_deberta_scores.json")["records"]
    de_scores={r["prompt_sha256"]:r["support_prob"] for r in de}
    b_scores={}
    for line in (tabdir/"tabfact200_bespoke_logits.jsonl").read_text().splitlines():
        row=json.loads(line)
        if row["prompt_sha256"] not in lbl:
            continue
        b_scores[row["prompt_sha256"]]=math.fsum(math.exp(tk["logprob"]) for tk in row["top5"] if tk["token"].lower()=="yes")
    out["TabFact"]={"labels":dict(Counter(lbl.values())), "over_limit":sum(r["premise_deberta_tokens"]>1024 for r in de)}
    for name,pr,cutoff in (("Bespoke",b_scores,0.631),("DeBERTa",de_scores,0.234)):
        assert set(pr)==set(lbl)
        pos=[pr[k] for k,v in lbl.items() if v]
        neg=[pr[k] for k,v in lbl.items() if not v]
        auc=sum((u>v)+0.5*(u==v) for u in pos for v in neg)/(len(pos)*len(neg))
        out["TabFact"][name]={"correct":sum((v>=cutoff)==lbl[k] for k,v in pr.items()),
            "new_correct":sum((v>=cutoff)==lbl[k] for k,v in pr.items() if k not in older),
            "false_accept":sum(v>=cutoff for v in neg),"false_reject":sum(v<cutoff for v in pos),"auc":auc}
    seen=read(study/"evidence/gold_v5/dev_inspected_ids.json")
    assert not set(seen["dev_inspected_ids"]) & set(seen["strictly_unseen_281_ids"])
    out["reference_scope"]={"previously_inspected":len(seen["dev_inspected_ids"]),"unseen":len(seen["strictly_unseen_281_ids"])}
    for cohort in ("S1-unseen","S2C","S3"):
        rows=[r for r in read(study/"postfreeze_verifiers/inputs.json") if r["cohort"]==cohort]
        rates={}
        for gold,wrong,key in ((False,True,"FAR"),(True,False,"FRR")):
            sub=[r for r in rows if r["gold"]==gold]
            events=[r for r in sub if r["schema"]==wrong]
            rates[key]={"counts":[len(events),len(sub)],
                "weighted":100*sum(r["weight"] for r in events)/sum(r["weight"] for r in sub)}
        out["reference_scope"][cohort]=rates
    b=blocks["android-s3-03"]
    schema=schema_gate_v5.TableSchema.from_rows(b["shown_rows_16"],b["targets"])
    out["V0_example"]={x:schema_gate_v5.evaluate_passage_v5(x,schema)["v0_accept"] for x in ("0.298","0.999","0.298 0.999")}
    study1=tab(study/"tables_v2/sealed_heldout-claims-v2.csv",",")
    out["Study1_labels"]=dict(Counter(r["label"] for r in study1))
    s1_guide=[r for r in read(study/"evidence/cases_v2.json")["cases"] if r["group"]=="scifact-11"][0]
    s1_schema=schema_gate_v5.TableSchema.from_rows(s1_guide["targets"],s1_guide["targets"])
    out["V0_S1_targetrows"]={x:schema_gate_v5.evaluate_passage_v5(x,s1_schema)["v0_accept"] for x in ("0.666","0.999","0.666 0.999")}
    return out

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    print(json.dumps(audit(parser.parse_args().study.resolve()),indent=2,sort_keys=True))
