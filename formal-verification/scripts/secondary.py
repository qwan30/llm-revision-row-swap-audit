"""Recompute paired t intervals, exact signs and familywise adjustment."""
import json, math, statistics
from pathlib import Path
from collections import Counter
from scipy.stats import t
root = Path('.work/supp/study/tmlr_upgrade')
ends = json.loads((root/'study3c/result.json').read_bytes())['endpoints']
result = {}
for name,row in ends.items():
    scale = row['opportunities_per_arm']//30
    ds = [round(d*scale/100) for d in row['block_differences_pp'].values()]
    assert len(ds)==30 and sum(ds)==row['counts']['present']-row['counts']['absent']
    pmf = Counter({0:1})
    for v in ds:
        nxt = Counter()
        for x,n in pmf.items():
            nxt[x+v]+=n
            nxt[x-v]+=n
        pmf = nxt
    p = sum(n for x,n in pmf.items() if abs(x)>=abs(sum(ds)))/2**30
    mean = statistics.mean(ds)*100/scale
    margin = float(t.ppf(.975,29))*statistics.stdev(ds)*100/(scale*math.sqrt(30))
    vals = [mean,mean-margin,mean+margin,p]
    assert all(math.isclose(a,b,abs_tol=1e-11) for a,b in zip(vals,[row['difference_pp'],*row['paired_t95_pp'],row['exact_block_signflip_p']]))
    result[name] = vals
primary = ends['primary_target_slot_stale']
omit = primary['leave_one_model_out_pp'].values()
assert [round(min(omit),2),round(max(omit),2)]==[13.89,17.78]
groups = primary['block_differences_pp']
assert [round(statistics.mean(v for k,v in groups.items() if k.startswith(prefix)),2) for prefix in 'EG']==[20,10.83]
configs = json.loads((root/'frontier_v2/frontier_aggregate_v6.json').read_bytes())['configurations']
tests = [v for c in configs.values() for v in c['contrasts'].values()]
assert len(tests)==15
adj = 0
for j,r in enumerate(sorted(tests,key=lambda d:d['exact_signflip_p'])):
    adj = min(1,max(adj,(15-j)*r['exact_signflip_p']))
    assert r['n_blocks']==30 and math.isclose(adj,r['holm_p'])
for k,c in configs.items():
    q = c['quality']
    if k.endswith('q8'):
        assert q['finish_reasons']=={'stop':180}
        assert [round(c['contrasts'][s]['holm_p'],4) for s in ['wave1','study3c','scigen']]==[.0483,.0195,.375]
    else:
        assert q['missing_finish_by_study']=={'wave1':60}
        assert c['contrasts']['study3c']['difference_pp']>0 and .125<=c['contrasts']['study3c']['holm_p']<=.375
    result[k]=c['contrasts']
print(json.dumps(result,indent=2))
Path('evidence/secondary.json').write_text(json.dumps(result,indent=2))
