import json,sys,itertools
from pathlib import Path
from collections import Counter
if not __debug__: raise RuntimeError
root=Path('.work/supp/study')
def read(f):return json.loads((root/f).read_bytes())
blocks=read('evidence/v5_prospective/cases_v5_ext.json')['blocks']
keys=Counter()
for b in blocks:
    if b['split_role']!='sealed_heldout': continue
    for t in b['targets']:
        rows=[r for r in b['shown_rows_16'] if all(r[f]==t[f] for f in ('panel','method'))]
        keys[len(rows)]+=1
        scores=[r['score'] for r in rows if r['dataset']==b['dataset'] and r['metric']=='nDCG@10' and r['split']=='test']
        assert scores==[t['score']]
assert sum(keys.values())==60
print('C011 60 exact scoped hits. Unscoped key multiplicities',keys)
sys.path.insert(0,str(root.resolve()))
import verifier_v2 as v
fit=read('evidence/verifier_fit_v2.json')
params=fit['models']['V5_calibrated_logistic']
vals={False:[],True:[]}
for bits in itertools.product([0,1],repeat=8):
    for cov,dist in itertools.product([0.,1.],repeat=2):
        if bits[6] and dist:continue
        p=v.logistic_probability([*bits[:6],cov,dist,*bits[6:]],params)
        vals[all(bits)].append(p)
        assert (p>=params['threshold'])==all(bits)
print('C012 released function endpoint test',sum(map(len,vals.values())),min(vals[True]),params['threshold'],max(vals[False]))
for invalid in [None,{},dict(ambiguous=True)]:
    d=v.arena_claim_decisions(invalid,[],{},fit)
    assert not d['V4_full_scope_passage_gate'] and not d['V5_calibrated_logistic']
print('C012 three invalid-claim controls rejected by both')
