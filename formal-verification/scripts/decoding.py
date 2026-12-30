from pathlib import Path
import csv,json,sys,statistics,math
from collections import defaultdict,Counter
from scipy.stats import t
if not __debug__:raise RuntimeError
root=Path('.work/supp/study').resolve()
sys.path.insert(0,str(root))
import study2_scorer_v4 as scorer
out={}
with (root/'tables_v2/sealed_heldout-claims-v2.csv').open() as f:
    rows=list(csv.DictReader(f))
l3=[r for r in rows if r['rung'].startswith('L3') and r['condition'] in 'AC']
depth=defaultdict(list)
for g in {r['group'] for r in l3}:
    sub=[[r for r in l3 if r['group']==g and r['condition']==c] for c in 'AC']
    assert [len(s) for s in sub]==[8,8]
    pos=[float(s[0]['target_row_pos_norm']) for s in sub]
    gap=(pos[1]>pos[0])-(pos[1]<pos[0])
    a,c=[sum(r['label']=='misattributed' for r in s) for s in sub]
    depth[gap].append(12.5*(c-a))
out['depth']={k:[len(v),statistics.mean(v)] for k,v in depth.items()}
print(out)
assert [len(depth[x]) for x in [-1,0,1]]==[15,4,17]
assert [round(statistics.mean(depth[x]),2) for x in [-1,1]]==[-19.17,-4.41]
p=root/'evidence/v4_deconfounded'
blocks={r['group']:r for r in json.loads((p/'cases_v4.json').read_bytes())['blocks']}
gens=json.loads((p/'heldout_raw_generations_v4.json').read_bytes())
out['decode']=Counter()
grouped=defaultdict(dict)
for key,r in gens.items():
    if not key.startswith('2C::'):continue
    _,g,tag,fam=key.split('::')
    mm=blocks[g]['multimetric_2c']
    labels=scorer.score_passage_v4(r['revision'],mm['targets'],mm['shown_rows'])['labels']
    assert len(labels)==4
    hits=sum(x=='misattributed' for x in labels.values())
    grouped[g,fam][tag]=hits*25
    out['decode'][tag]+=hits
assert out['decode']=={'greedy_s42':11,'temp07_s101':13,'temp07_s202':8,'temp07_s303':3}
delta=defaultdict(list)
sds=[]
for (g,m),scores in grouped.items():
    stochastic=[v for k,v in scores.items() if k.startswith('temp')]
    assert len(stochastic)==3
    delta[g].append(scores['greedy_s42']-statistics.mean(stochastic))
    sds.append([statistics.pstdev(stochastic),statistics.stdev(stochastic)])
assert len(delta)==12 and all(len(v)==4 for v in delta.values())
effects=[statistics.mean(v) for v in delta.values()]
d=statistics.mean(effects)
se=statistics.stdev(effects)/math.sqrt(12)
half=t.ppf(.975,11)*se
out['interval']=[d,d-half,d+half]
out['tost']=float(t.sf((5-abs(d))/se,11))
out['within']=[statistics.mean(z) for z in zip(*sds)]
print(out)
assert [round(x,2) for x in out['interval']]==[1.56,-6.10,9.22]
assert round(out['tost'],3)==.172
assert [round(x,2) for x in out['within']]==[4.60,5.63]
Path('evidence/decoding.json').write_text(json.dumps(out,indent=2))
