"""Recompute Study 1 table rows from released claim CSVs, independent of analyze_v2."""
from pathlib import Path
import json,csv,re,itertools
from collections import Counter
import numpy as np
from scipy import stats
if not __debug__:raise RuntimeError
root=Path('.work/supp/study')
tables=root/'paper/generated_v4'
checks={}
def data(name):
    return [(i,s.split('&')) for i,s in enumerate((tables/(name+'.tex')).read_text().splitlines(),1) if i>=5 and '&' in s]
def compare(name,i,printed,values,scope='full'):
    assert len(printed)==len(values),(name,i,printed,values)
    mismatch=[]
    for j,(txt,x) in enumerate(zip(printed,values)):
        if x is None:
            assert txt=='--'
            continue
        delta=abs(float(txt)-x)
        if delta>0.5*10**(-len(txt.partition('.')[2]))+1e-10:mismatch.append(j)
    checks[f'legacy_paper/generated_v4/{name}.tex:{i}']=dict(printed=printed,recomputed=values,disagreements=mismatch,scope=scope)
def nums(s):
    return re.findall(r'-?\d+(?:\.\d+)?|--',s.replace('{,}',',').replace('1,','1,'))
def rate(lab,kind):
    return int(lab=='misattributed' if kind=='swap' else lab!='correct')
def delta(rows,field,kind,formula,rung=''):
    totals=Counter()
    denom=Counter()
    for r in rows:
        if not r['rung'].startswith(rung):continue
        k=r['group'],r['condition']
        totals[k]+=rate(r[field],kind)
        denom[k]+=1
    assert set(denom.values())=={8 if rung else 24}
    groups=sorted(set(r['group'] for r in rows))
    assert len(denom)==4*len(groups)
    return np.array([sum(totals[g,c]*w for c,w in zip('ABCD',formula)) for g in groups])
ca,dc,ba,inter,db=(-1,0,1,0),(0,0,-1,1),(-1,1,0,0),(1,-1,-1,1),(0,-1,0,1)
def ci(a,n):
    x=a*100/n
    m=x.mean()
    h=stats.t.ppf(.975,len(x)-1)*stats.sem(x)
    return [float(m),float(m-h),float(m+h)]
name='cross-split-table'
for (i,fields),split in zip(data(name),['train_dev','calibration_val','sealed_heldout'],strict=True):
    rows=list(csv.DictReader((root/'tables_v2'/(split+'-claims-v2.csv')).open()))
    assert len({(r['group'],r['rung'],r['condition'],r['model_family'],r['method']) for r in rows})==len(rows)
    vals=[]
    for l in ['L1','L2','L3']:
        sub=[r for r in rows if r['rung'].startswith(l)]
        vals.append(100*sum(r['label']=='misattributed' for r in sub)/len(sub))
    vals += [float(delta(rows,'label',k,f).mean()*100/24) for k,f in [('swap',ca),('swap',dc),('error',dc),('error',ba)]]
    compare(name,i,nums(' '.join(fields[1:])),vals)
name='study1-rungs-compact'
for (i,f),l in zip(data(name),['L1','L2','L3',''],strict=True):
    sub=[r for r in rows if r['rung'].startswith(l)]
    swaps=sum(r['label']=='misattributed' for r in sub)
    vals=[swaps,100*swaps/len(sub),100*sum(r['label']!='correct' for r in sub)/len(sub)]
    vals += [float(delta(rows,'label','swap',a,l).mean()*100/(8 if l else 24)) for a in (ca,db)]
    compare(name,i,nums(' '.join(f[1:])),vals)
cases={c['group']:c for c in json.loads((root/'evidence/cases_v2.json').read_bytes())['cases']}
matrix=Counter()
for r in rows:
    shown=cases[r['group']]['rungs'][r['rung']]['rows_near' if r['condition'] in 'CD' else 'rows_far']
    num=r['reported_score']
    idx=3 if not re.fullmatch(r'\d+\.\d{3}',num) else 0 if num==r['expected_score'] else 1 if num in {x['score'] for x in shown} else 2
    for key in [r['label'],'total']:matrix[key,idx]+=1
name='study1-denominator-table'
for i,f in data(name):
    label=f[0].strip().lower().replace(' ','_')
    a=[matrix[label,j] for j in range(4)]
    compare(name,i,nums(' '.join(f[1:]).replace(',','')),a+[sum(a)])
signs=np.random.default_rng(841371).choice((-1,1),size=(10000,36))
def perm(a):
    nz=a[a!=0]
    if len(nz)<=12:
        return sum(abs(np.dot(s,nz))>=abs(sum(a)) for s in itertools.product([-1,1],repeat=len(nz)))/2**len(nz)
    return (1+int(np.sum(abs(signs@a)>=abs(a.sum()))))/10001
def family(field,kind):
    scores=[]
    for l in ('','L1','L2','L3'):
        for formula in (ca,dc,ba,inter):
            a=delta(rows,field,kind,formula,l)
            scores.append(ci(a,8 if l else 24)+[float(stats.wilcoxon(a).pvalue),perm(a)])
    ps=np.array([s[-1] for s in scores])
    order=ps.argsort()
    holm=np.minimum(1,np.maximum.accumulate(ps[order]*np.arange(16,0,-1)))[order.argsort()]
    bh=stats.false_discovery_control(ps)
    return [s+[float(h),float(b)] for s,h,b in zip(scores,holm,bh)]
families={(f,k):family(f,k) for f in ('label','judge_label') for k in ('swap','error')}
for name,seq in [('secondary-contrasts-table',families['label','error']+families['judge_label','error']),('secondary-judge-table',families['judge_label','swap'])]:
    for (i,f),values in zip(data(name),seq,strict=True):
        compare(name,i,nums(' '.join(f[2:])),values)
def crossed(field,kind,formula):
    from scipy.optimize import minimize
    families=sorted({r['model_family'] for r in rows})
    cells=Counter()
    for r in rows:
        cells[r['group'],r['model_family']]+=formula[ord(r['condition'])-65]*rate(r[field],kind)
    x=np.array([[cells[g,m] for m in families] for g in groups])*100/6
    assert x.shape==(36,4)
    u=x.mean()
    b=x.mean(axis=1)-u
    m=x.mean(axis=0)-u
    e=x-u-b[:,None]-m
    df=np.array([35,3,105])
    ms=np.array([4*b@b,36*m@m,(e**2).sum()])/df
    # Restricted likelihood in the orthogonal log-variance coordinates.
    opt=minimize(lambda y:df@(y+ms*np.exp(-y)),np.log(ms),
                 jac=lambda y:df*(1-ms*np.exp(-y)),method='SLSQP',
                 constraints={'type':'ineq','fun':lambda y:y[:2]-y[2]},
                 options={'ftol':1e-12})
    assert opt.success,opt.message
    v=np.exp(opt.x)
    interior=v[:2]>v[2]*(1+1e-6)
    total=v[0]+v[1]-v[2]
    if all(interior): dof=total**2/sum(v**2/df)
    elif any(interior): dof=df[:2][interior][0]
    else: dof=df.sum()
    se=np.sqrt(total/x.size)
    h=se*stats.t.ppf(.975,dof)
    return list(map(float,[u-h,u+h,2*stats.t.sf(abs(u)/se,dof)]))
name='study1-contrasts-lineage'
groups=sorted({r['group'] for r in rows})
datasets={r['group']:r['dataset'] for r in rows}
for j,(i,f) in enumerate(data(name)):
    field='judge_label' if j==7 else 'label'
    kind='swap' if j<5 else 'error'
    formula=[ca,db,dc,ba,inter,dc,ba,dc][j]
    a=delta(rows,field,kind,formula)
    ds=Counter()
    for g,x in zip(groups,a):ds[datasets[g]]+=int(x)
    assert len(ds)==6
    exact=sum(abs(np.dot(s,list(ds.values())))>=abs(a.sum()) for s in itertools.product([-1,1],repeat=6))/64
    holm=None if j==1 else families[field,kind][[ca,dc,ba,inter].index(formula)][5]
    block=ci(a,24)
    compare(name,i,nums(' '.join(f[1:])),block[:1]+crossed(field,kind,formula)+block[1:]+[holm,None if j==4 else exact])
for result in checks.values():
    result['double_rounding']={j:round(round(result['recomputed'][j]/100,5)*100,2) for j in result['disagreements'] if j in (1,2)}
Path('evidence/study1-tables.json').write_text(json.dumps(checks,indent=2))
bad={k:v for k,v in checks.items() if v['disagreements']}
print(len(checks),'rows checked',len(bad),'with discrepancies')
for k,v in list(bad.items())[:5]: print(k,v)
assert not bad
