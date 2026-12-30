from pathlib import Path
import json,sys,itertools,re
import numpy as np
from scipy import stats
from crossed import fit
if not __debug__:raise RuntimeError
study=Path('.work/supp/study').resolve()
sys.path.insert(0,str(study))
import study2_scorer_v4 as scorer,grade
base=study/'evidence/v4_deconfounded'
def load(f):return json.loads((base/f).read_bytes())
raw=load('heldout_raw_generations_v4.json')
blocks={b['group']:b for b in load('cases_v4.json')['blocks'] if b['split_role']=='sealed_heldout'}
groups=sorted(blocks)
small=[g for g in groups if blocks[g]['block_index'] in (3,4)]
models=sorted({r['model_family'] for k,r in raw.items() if k.startswith('2A::')})
assert (len(models),len(groups),len(small))==(4,24,12)
x=np.zeros((3,3,12,4,5))
for i,d in enumerate(['preserve','placeholder','stale']):
    for j,size in enumerate(['3row','8row','16row']):
        for k,g in enumerate(small):
            b=blocks[g]
            shown=b['factorial_2a_tables'][size]
            allrows=b['factorial_2a_tables']['16row']
            for l,m in enumerate(models):
                r=raw[f'2A::{g}::{d}::{size}::{m}']
                sc=scorer.score_passage_v4(r['revision'],b['targets'],shown)
                claims=scorer.initial_assertions_for_rows(sc['blinded_prose'],b['targets'],allrows)['claims']
                x[i,j,k,l,4]=sum(y=='misattributed' for y in sc['labels'].values())
                for target in b['targets']:
                    c=claims.get(target['method'])
                    label=grade.classify(c,grade.row_without_ids(target),list(map(grade.row_without_ids,allrows)))
                    if label!='correct':x[i,j,k,l,1]+=1
                    if label=='misattributed':
                        def hit(pool):return any(grade.numeric_match(c['number'],r['score'],c.get('scale'),require_full_precision=False) for r in pool)
                        x[i,j,k,l,0]+=1
                        if hit(b['neutral_stale_rows']):x[i,j,k,l,2]+=1
                        elif hit(shown):x[i,j,k,l,3]+=1
assert np.array_equal(x[...,0],x[...,2]+x[...,3])
y=np.zeros((4,24,4,2))
for i,pc in enumerate(['near_pos','near_neg','far_pos','far_neg']):
    for k,g in enumerate(groups):
        b=blocks[g]
        for l,m in enumerate(models):
            r=raw[f'2B::{g}::{pc}::{m}']
            labels=scorer.score_passage_v4(r['revision'],b['targets'],b['factorial_2b_tables'][pc])['labels']
            assert len(labels)==2
            for method,value in labels.items():
                if value=='misattributed':
                    y[i,k,l,0]+=1
                    y[i,k,l,1]+=int('RM3' in method)
x*=50
y*=50
out={}
def compare(name,values):
    file='legacy_paper/generated_v4/'+name+'.tex'
    lines=(study/'paper_v6'/file.replace('legacy_paper/','../paper/')).read_text().splitlines()
    rows=[(n,s.split('&',1)[1]) for n,s in enumerate(lines,1) if n>=5 and '&' in s]
    for (n,text),a in zip(rows,values,strict=True):
        printed=re.findall(r'-?\d+(?:\.\d+)?|--',text)
        assert len(printed)==len(a),(printed,a)
        diff=[]
        for idx,(s,v) in enumerate(zip(printed,a)):
            if s=='--':assert v is None
            elif abs(float(s)-v)>0.5*10**(-len(s.partition('.')[2]))+1e-9:diff.append(idx)
        out[f'{file}:{n}']=dict(printed=printed,recomputed=a,disagreements=diff,scope='Study 2 released parser, independent aggregation')
grid=x.mean(axis=(2,3))
compare('study2-2a-grid',[a[:,:2].flatten().tolist() for a in grid]+[grid[2,:,k].tolist() for k in (2,3)])
def summarize(a):
    vals=a.mean(axis=1)
    h=stats.t.ppf(.975,len(vals)-1)*stats.sem(vals)
    ci,se,df=fit(a)
    return [vals.mean(),*ci,vals.mean()-h,vals.mean()+h],se,df
def holm(a):
    return [max(min(1,(len(a)-j)*v) for j,v in enumerate(sorted(a)) if v<=p) for p in a]
def flip(a):
    a=np.rint(a*12000).astype(int)
    if np.count_nonzero(a)>20:
        trials=np.random.default_rng(841371).choice((-1,1),(10000,len(a)))
        return float((1+np.sum(abs(trials@a)>=abs(a.sum())))/10001)
    a=a[a!=0]
    return sum(abs(np.dot(t,a))>=abs(a.sum()) for t in itertools.product((-1,1),repeat=len(a)))/2**len(a)
draft=x.mean(axis=1)
size=x.mean(axis=0)
pairs=[draft[2]-draft[1],size[1]-size[0],size[2]-size[1],draft[1]-draft[0]]
statsA=[summarize(a[:,:,0])[0] for a in pairs]
adjust=[holm([summarize(a[:,:,k])[0][3] for a in pairs]) for k in (0,1)]
contrast=[[a[0],pairs[j][:,:,1].mean(),*a[1:],adjust[0][j],adjust[1][j]] for j,a in enumerate(statsA)]
near,sign,inter=[np.tensordot(w,y,axes=1) for w in ([.5,.5,-.5,-.5],[.5,-.5,.5,-.5],[1,-1,-1,1])]
z,se,df=summarize(near[:,:,0])
p,q=stats.t.sf((5-z[0])/se,df),stats.t.sf((5+z[0])/se,df)
a=summarize(sign[:,:,0])[0]
b=summarize(inter[:,:,0])[0]
adjust=holm([z[3],a[3],b[3]])
rm3=[]
for k,g in enumerate(groups):
    gaps=blocks[g]['gaps']
    pos,neg=[float(gaps[arm]['rm3']) for arm in ('near_pos','near_neg')]
    if pos*neg<0:rm3.append(np.sign(pos)*2*(y[0,k,:,1]-y[1,k,:,1]).mean())
assert len(rm3)==16
rm3=np.array(rm3)
contrast.extend([[*z,p,max(p,q)],[a[0],rm3.mean(),*a[1:],adjust[1],flip(rm3)],[*b,adjust[2]]])
compare('study2-contrasts',contrast)
slices=[]
for j,v in enumerate([pairs[0],x[2,2]-x[1,2],x[1,2]-x[0,2],x[1,2]-x[1,1],*[x[i,2]-x[i,0] for i in range(3)]]):
    a=v[:,:,0 if j else 4]
    st=summarize(a)[0]
    vals=a.mean(axis=1)
    dom=[np.mean([w for g,w in zip(small,vals) if blocks[g]['subforum']==d]) for d in sorted({blocks[g]['subforum'] for g in small})]
    slices.append([st[0],v[:,:,1].mean() if j else None,*st[1:],flip(vals),flip(np.array(dom))])
compare('study2-16r-slice-contrasts',slices)
Path('evidence/study2.json').write_text(json.dumps(out,indent=2))
bad={k:v for k,v in out.items() if v['disagreements']}
print(len(out),'rows',len(bad),'discrepancies',bad)
assert not bad
