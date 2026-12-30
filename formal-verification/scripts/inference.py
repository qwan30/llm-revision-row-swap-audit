import numpy as np
from scipy.stats import ttest_1samp
from collections import defaultdict
from pathlib import Path
import json,sys
if not __debug__:raise RuntimeError
s=Path('.work/supp/study').resolve()
sys.path.insert(0,str(s))
import study3_scorer as sc
v=s/'evidence/v5_prospective'
read=lambda file:json.loads((v/file).read_bytes())
cases={b['group']:b for b in read('cases_v5.json')['blocks'] if b['split_role']=='sealed_heldout'}
effects=defaultdict(int)
for key,r in read('heldout_raw_generations_v5.json').items():
    _,g,arm,_=key.split('::')
    b=cases[g]
    claims=sc.score_passage_v5(r['revision'],b['targets'],b['shown_rows_16'],b['stale_seed_scores'])['target_claims']
    effects[g]+=(1 if arm=='stale' else -1)*sum(c['label']!='correct' for c in claims)
x=np.array([effects[g] for g in cases])
nz=x[x!=0]
assert len(x)==30 and x.sum()==105 and min(x)==0
rng=np.random.default_rng(20261124)
sim=rng.choice([-1.,1.],size=(100000,len(nz)))@nz
mc=(1+sum(abs(sim)>=abs(x.sum())))/100001
d=defaultdict(list)
for g,b in cases.items():d[b['subforum']].append(effects[g])
dom=[np.mean(a) for a in d.values()]
assert len(dom)==6 and min(dom)>0
frozen=next(v for v in read('study3_analysis_v5.json').values() if isinstance(v,dict) and v.get('estimate_pp')==43.75)
assert round(mc,6)==frozen['permutation_p'] and 2/2**len(dom)==frozen['domain_exact_signflip_p']
print('Wave 1 prespecified Monte Carlo',mc,'exact',2/2**len(nz),'six-domain exact',2/2**len(dom),'t test',ttest_1samp(x,0))
