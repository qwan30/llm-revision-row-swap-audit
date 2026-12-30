"""Reconstruct the paired McNemar cells from individual decisions."""
from collections import defaultdict
from pathlib import Path
from math import comb
import csv,json,sys,statistics
from scipy.stats import t
if not __debug__: raise RuntimeError('Enable assertions')
root=Path('.work/supp/study').resolve()
sys.path.insert(0,str(root))
import arena_verifiers_v5
def load(path): return json.loads((root/path).read_bytes())
def cached(name):return load('evidence/verifiers_v5/'+name+'.json')
items={r['id']:r for r in load('postfreeze_verifiers/inputs.json')}
cohorts=arena_verifiers_v5._load_all_cohorts()
pred=load('postfreeze_verifiers/decisions.json')
votes=defaultdict(list)
for k,r in cached('zeroshot_4fam_cache_v5').items():
    votes[k.rsplit('::',1)[0]].append(bool(r['parsed'].get('overall_passage_valid',False)))
for key,section in [('cot','parsed'),('pot','execution')]:
    for k,r in cached(key+'_verifier_cache_v5').items():
        pred[k.rsplit('::',1)[0]][key]=bool(r[section].get('overall_passage_valid',False))
with open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig') as f:
    rows={int(r['ID'][1:]):r['verbatim'] for r in csv.DictReader(f)}
results=defaultdict(list)
for cohort,group,denoms in [('S1','S1-unseen',[147,134]),('S2C','S2C',[78,114]),('S3','S3',[206,154])]:
    units={r['id']:r for r in cohorts[cohort] if items[r['id']]['cohort']==group}
    assert len(units)==sum(denoms)
    for k,r in units.items():
        assert len(votes[k])==3 and bool(r['factual_gold'])==items[k]['gold']
        pred[k].update(v4=bool(r['v4_gate']),arth=bool(r['v4_arth_gate']),poll=sum(votes[k])>=2)
    for label,n in enumerate(denoms):
        ids=[k for k in units if items[k]['gold']==label]
        assert len(ids)==n
        for number,name in enumerate(['v4','arth','scoped','pot','cot','poll'],587):
            blocks=defaultdict(list)
            diff=[]
            for k in ids:
                delta=int(pred[k]['schema']!=label)-int(pred[k][name]!=label)
                diff.append(delta)
                blocks[units[k]['group']].append(delta)
            a,b=diff.count(1),diff.count(-1)
            p=min(1,2*sum(comb(a+b,j) for j in range(min(a,b)+1))/2**(a+b))
            fmt='<.0001' if p<.0001 else '1.0' if p>=.995 else (f'{p:.4f}' if p<.01 else f'{p:.2f}').lstrip('0')
            means=[statistics.mean(v) for v in blocks.values()]
            se=statistics.stdev(means)/len(means)**.5
            pb=float(2*t.sf(abs(statistics.mean(means)/se),len(means)-1)) if se else 1.
            star='$^*$' if pb<.05 else ''
            expected=f'${100*(a-b)/n:+.1f}${star} ({fmt})'
            printed=rows[number].split('&')[len(results[number])+1].strip().rstrip(chr(92))
            assert expected==printed,(number,expected,printed)
            results[number].append(dict(cohort=group,clean=label,discordant=[a,b],n=n,blocks=len(means),exact=p,block_t_p=pb,printed=printed))
assert sum(map(len,results.values()))==36
Path('evidence/paired.json').write_text(json.dumps(results,indent=2))
print('36 paired rate differences, exact McNemar tests and block significance markers matched.')
