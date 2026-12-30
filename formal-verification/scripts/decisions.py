"""C012 finite check on every released Study 1 target, no fitting or resampling."""
from pathlib import Path
import csv, hashlib, json, sys
from collections import Counter
if not __debug__: raise RuntimeError('Assertions required')
root=Path('.work/supp/study').resolve()
inputs=json.loads(Path('evidence/inputs.json').read_bytes())['files']
def check(file):
    data=file.read_bytes()
    assert hashlib.sha256(data).hexdigest()==inputs['supp/study/'+file.relative_to(root).as_posix()],file
    return data
def read(file): return json.loads(check(file))
for name in ('verifier_v2.py','grade.py','run.py'): check(root/name)
sys.path.insert(0,str(root))
import verifier_v2 as v
e=root/'evidence'
fit=read(e/'verifier_fit_v2.json')
assert fit['input_manifest_sha256']==v.sha(e/'cases_v2.json')
cases={c['group']:c for c in read(e/'cases_v2.json')['cases']}
v4,v5='V4_full_scope_passage_gate','V5_calibrated_logistic'
tau=fit['models'][v5]['threshold']
summary={}
trace=[]
seen=set()
for split in ('train_dev','calibration_val','sealed_heldout'):
    d=e/'scoring_v2'/split
    packet=read(d/'blind-packet.json')
    label_rows=read(d/'prose-labels.json')['rows']
    ids=read(d/'id-labels.json')
    assert v.sha(d/'prose-labels.json')==ids['prose_sha256']
    texts={x['id']:x['prose'] for x in packet}
    labels={x['id']:x for x in label_rows}
    expected=list(csv.DictReader(check(root/'tables_v2'/(split+'-claims-v2.csv')).decode('utf-8-sig').splitlines()))
    target={(x['blind_id'],x['method']):x for x in expected}
    assert len(expected)==len(target)==2*len(texts)==2*len(labels)==2*len(ids['rows'])
    assert len(texts)==len(packet)==len(label_rows)
    n=Counter()
    low,high=1.,0.
    for entry in ids['rows']:
        bid=entry['id']
        c=cases[entry['group']]
        rows=v.shown_rows_for_entry(c,entry)
        scope=v.make_target_scope(c)
        assert rows
        p,diag=v.arena_passage_decisions(texts[bid],c['targets'],rows,scope,fit)
        n['passages']+=1
        n['passage_disagreement']+=int(p[v4]!=p[v5])
        for t in c['targets']:
            method=t['method']
            key=(bid,method)
            row=target.pop(key)
            assert (split,*key) not in seen and row['label']==labels[bid]['labels'][method]
            seen.add((split,*key))
            assert all(row[k]==entry[k] for k in ['group','condition','model_family','rung'])
            claim=labels[bid]['claims'].get(method)
            res=v.arena_claim_decisions(claim,rows,scope,fit)
            fresh=diag['per_method'][method]
            unresolved=not claim or claim.get('ambiguous') or not claim.get('number') or any(not claim.get(f) for f in v.FIELDS)
            n['targets']+=1
            n['unresolved']+=int(bool(unresolved))
            n['stored_disagreement']+=int(res[v4]!=res[v5])
            n['reparsed_disagreement']+=int(fresh[v4]!=fresh[v5])
            n['decision_drift']+=int(fresh[v4]!=res[v4])
            n['v4_accepted']+=int(res[v4])
            if unresolved: assert not res[v4] and not res[v5]
            else:
                for r in rows:
                    f=v.extract_symmetric_features(claim,r,scope)
                    flag=all(f[:6]+f[8:])
                    score=v.logistic_probability(f,fit['models'][v5])
                    assert len(f)==10 and 0<=f[6]<=1 and 0<=f[7]<=1 and (not f[8] or f[7]==0)
                    n['candidate_pairs']+=1
                    if flag: low=min(low,score)
                    else: high=max(high,score)
            trace.append([split,bid,method,row['label'],res[v4],res[v5],res['V5_probability'],fresh[v4],fresh[v5],p[v4],p[v5]])
    assert not target
    summary[split]={**n,'all_on_min_observed':low,'any_off_max_observed':high,'cutoff':tau}
    print(split,summary[split],flush=True)
with open('evidence/claim-decisions.csv','w',newline='') as file:
    w=csv.writer(file)
    w.writerow('split id method label stored_v4 stored_v5 probability reparsed_v4 reparsed_v5 passage_v4 passage_v5'.split())
    w.writerows(trace)
Path('evidence/decisions.json').write_text(json.dumps(summary,indent=2))
assert all(not x['stored_disagreement'] and not x['reparsed_disagreement'] and x['any_off_max_observed']<tau<x['all_on_min_observed'] for x in summary.values())
