import json, re, math
from decimal import Decimal
from pathlib import Path
data=json.loads(Path('.work/supp/study/evidence/verifier_fit_v2.json').read_bytes(),parse_float=Decimal)
def fit(x):
    if isinstance(x,dict):
        if 'coefficients' in x: yield x
        for v in x.values(): yield from fit(v)
    if isinstance(x,list):
        for v in x: yield from fit(v)
params,=fit(data)
scale=10**15
weights=[x*scale for x in params['coefficients']]
base=params['intercept']*scale
bits=weights[:6]+weights[8:]
assert min(bits)>0 and weights[6]>0>weights[7]
lo=base+sum(bits)
hi=lo-min(bits)+weights[6]
src=Path('Spec/Claims.lean').read_text(encoding='utf8').split('let z :=')[1]
terms=re.findall(r'(-?\d{15,})\*([a-z]+)',src.replace('- ','-'))
assert [(int(x),y) for x,y in terms]==list(zip([base,*weights,lo,hi],'d a b c e f g cov dist h i d d'.split(),strict=True))
tau=params['threshold']
for z in (lo,hi):
    print(z,1/(1+(-z/scale).exp()))
print('tau',tau,'logit',(tau/(1-tau)).ln())
assert hi/scale < (tau/(1-tau)).ln() < lo/scale
