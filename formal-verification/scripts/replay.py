from collections import Counter,defaultdict
from pathlib import Path
from decimal import Decimal
from statistics import mean,stdev
from scipy.stats import t
import csv,sys,json,re,math
if not __debug__: raise RuntimeError
study=Path('.work/supp/study').resolve()
up=study/'tmlr_upgrade'
sys.path.insert(0,str(study))
import study3_scorer
def read(p): return json.loads(p.read_bytes())
def contrast(name,a,b,totals,ci=None):
    assert a.keys()==b.keys() and len(a)==30
    dif=[a[k]-b[k] for k in sorted(a)]
    delta=mean(dif)*12.5
    radius=t.ppf(.975,29)*stdev(dif)*12.5/math.sqrt(30)
    interval=tuple(round(float(delta+x),2) for x in (-radius,radius))
    ways={0:1}
    for n in dif:
        new=Counter()
        for x,c in ways.items():
            new[x+n]+=c
            new[x-n]+=c
        ways=new
    p=sum(c for x,c in ways.items() if abs(x)>=abs(sum(dif)))/2**30
    print(name,sum(a.values()),sum(b.values()),delta,interval,'exact sign flip',p,'differences',dif)
    assert (sum(a.values()),sum(b.values()))==totals and (ci is None or ci==interval)
    return p
v=study/'evidence/v5_prospective'
blocks={b['group']:b for b in read(v/'cases_v5.json')['blocks'] if b['split_role']=='sealed_heldout'}
raw=read(v/'heldout_raw_generations_v5.json')
assert len(raw)==240 and len(blocks)==30
labels=defaultdict(Counter)
counts=defaultdict(Counter)
models=set()
for key,rec in raw.items():
    _,k,arm,m=key.split('::')
    models.add(m)
    b=blocks[k]
    claims=study3_scorer.score_passage_v5(rec['revision'],b['targets'],b['shown_rows_16'],b['stale_seed_scores'])['target_claims']
    assert len(claims)==2
    labels[arm].update(c['label'] for c in claims)
    counts[arm][k]+=sum(c['fixed16_target_numeric_error'] for c in claims)
    counts[arm+'swap'][k]+=sum(c['label']=='misattributed' for c in claims)
assert len(models)==4
print(labels)
contrast('C001',counts['stale'],counts['placeholder'],(162,57),(34.20,53.30))
contrast('swap',counts['staleswap'],counts['placeholderswap'],(138,36),(31.29,53.71))
rows=list(csv.DictReader((up/'study3c_blind/slots.tsv').open(encoding='utf8'),delimiter='\t'))
assert len({(r['block'],r['arm'],r['model'],r['method']) for r in rows})==len(rows)==480
disputed=changed=0
for r in rows:
    k,arm=r['block'],r['arm']
    assert r['read_A']==r['read_B']
    before,after=[r['stale'] in r[x].split(',') for x in ('parser','read_A')]
    diff=r['parser']!=r['read_A']
    disputed+=diff
    changed+=before!=after
    flag=diff or r['read_A']=='-' or ',' in r['read_A']
    for n,x in enumerate([before,after,(arm=='absent') if flag else after],2):
        counts[n,arm][k]+=int(x)
assert (disputed,changed)==(7,4)
for n,tot,ci in [(2,(70,33),(6.78,24.06)),(3,(72,35),(7.41,23.42)),(4,(68,38),None)]:
    p=contrast(f'C00{n}',counts[n,'present'],counts[n,'absent'],tot,ci)
    if n==2: assert round(p,5)==.00116
sg=up/'external_prose'
cases={c['block']:c for c in read(sg/'cases.json') if c['split']=='sealed_heldout'}
def numbers(s):
    return [Decimal(x.replace('−','-')) for x in re.findall(r'(?<![a-zA-Z0-9_.])[+−-]?(?:\d+\.\d+|\.\d+|\d+)(?![a-zA-Z0-9_]|\.\d)',s)]
bg={}
for k,c in cases.items():
    s=c['masked_draft']
    bg[k]=numbers(s)
    for j,col in enumerate(c['target_col_indices'],1):
        cell=c['rows'][c['target_row_index']][col]
        value=re.search(r'-?\d*\.\d+',cell)[0]
        s=s.replace(f'<VAL_{j}>',value)
    assert s==c['human_draft']
assert len(cases)==30 and sum(map(len,bg.values()))==64
print('C009 exact patches',len(cases))
d,m,g='direct_stale','mask_then_revise','regenerate_from_table'
seen=set()
for file in sg.glob('outputs_*.json'):
    for r in read(file):
        k,arm=r['job_key'].split('/')
        seen.add((k,arm,r['model_family']))
        values=set(numbers(r['revision']))
        for e in ('target','stale','bg'):
            expected=bg[k] if e=='bg' else list(map(Decimal,cases[k][e+'_values']))
            counts[arm,e][k]+=sum(x in values for x in expected)
assert len(seen)==360
contrast('C005 donor',counts[m,'stale'],counts[d,'stale'],(6,53),(-27.21,-11.96))
contrast('C005 target',counts[m,'target'],counts[g,'target'],(220,221),(-5.39,4.56))
for arm in [d,m,g]: print(arm,[sum(counts[arm,e].values()) for e in ('target','stale','bg')])
assert [sum(counts[x,'bg'].values()) for x in (m,d,g)]==[248,230,52]
a=[25*(counts[m,'bg'][k]-counts[g,'bg'][k])/len(v) for k,v in bg.items() if v]
print('C006 pooled',100*(248-52)/256,'article mean',mean(a))
assert len(a)==23 and round(mean(a),2)==73.42

half=t.ppf(.975,len(a)-1)*stdev(a)/math.sqrt(len(a))
article_ci=[round(float(mean(a)+x),2) for x in (-half,half)]
print('C191 equal article CI',article_ci)
assert article_ci==[58.99,87.86]
