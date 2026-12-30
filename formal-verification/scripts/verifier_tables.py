from pathlib import Path
import json,sys,re,statistics
from collections import Counter
if not __debug__: raise RuntimeError
root=Path('.work/supp/study').resolve()
sys.path.insert(0,str(root))
import verifier_v2 as v, schema_gate_v5 as gate
def read(path):return json.loads((root/path).read_bytes())
results={}
def table(name,start=5):
    file='legacy_paper/generated_v4/'+name+'.tex' if name!='verifier-table' else 'generated_v6/verifier-table.tex'
    for n,s in enumerate((root/'paper_v6'/file.replace('legacy_paper/','../paper/')).read_text().splitlines(),1):
        if n>=start and '&' in s:
            yield file+':'+str(n),[c.strip().rstrip('\\').strip() for c in s.split('&')]
def nums(s):return re.findall(r'-?\d+(?:\.\d+)?',s)
def compare(key,printed,values,scope):
    assert len(printed)==len(values),(key,printed,values)
    differences=[]
    for i,(p,x) in enumerate(zip(printed,values)):
        if isinstance(x,str):ok=p==x
        else:ok=abs(float(p)-x)<=0.5*10**(-len(p.partition('.')[2]))+1e-10
        if not ok:differences.append(i)
    results[key]=dict(printed=printed,recomputed=values,scope=scope,disagreements=differences)
fit=read('evidence/verifier_fit_v2.json')
cases=read('evidence/cases_v2.json')['cases']
held=[c for c in cases if c['group'] in fit['test_groups_reserved']]
assert len(held)==36
counts=Counter()
roles={}
for case in held:
    vectors=v.build_sixteen_vector_e2e_prose_suite(case)
    for vec,items in vectors.items():
        (kind,(text,targets),rows,scope,truth),=items
        assert kind=='passage' and roles.setdefault(vec[:3],truth)==truth
        decisions,_=v.arena_passage_decisions(text,targets,rows,scope,fit)
        for verifier in v.ARENA_VERIFIERS: counts[vec[:3],verifier]+=int(decisions[verifier])
for key,cells in table('redteam-detail-table-v4'):
    a=cells[0][:3]
    values=['POS' if roles[a] else 'NEG',len(held)]
    for verifier in v.ARENA_VERIFIERS:
        k=counts[a,verifier]
        values.extend([k,len(held),100*k/len(held)])
    compare(key,[cells[1]]+nums(' '.join(cells[2:])),values,'36 held blocks, frozen V1 through V5+Gate passage decisions. Counts and percent.')
targets=[dict(dataset='SciFact',split='test',panel='RQHU',method=m,metric='nDCG@10',query_count=15,precision=3,score=s) for m,s in [('BM25','0.666'),('BM25 + RM3','0.628')]]
base='On the SciFact test panel RQHU (15 queries), BM25 achieved 0.666 nDCG@10, while BM25 + RM3 achieved 0.628 nDCG@10.'
for i,(key,cells) in enumerate(table('v5-minimal-pair-probes')):
    text=base if i==0 else base+' '+re.search(r"``(.*)''",cells[0])[1]
    actual=['Accept' if gate.check_v5_schema_passage(text,targets,targets,pre_audit_locked=locked) else 'Reject' for locked in (True,False)]
    compare(key,cells[2:],actual,'Fixed RQHU example, base and extended decisions only. Validity labels taken as supplied.')
inputs=read('postfreeze_verifiers/inputs.json')
dec=read('postfreeze_verifiers/decisions.json')
cohorts={c:[r for r in inputs if r['cohort']==c] for c in ['S1-unseen','S2C','S3']}
assert [len(q) for q in cohorts.values()]==[281,192,360]
def rates(rows,rule,weighted=False):
    for gold in [False,True]:
        subset=[r for r in rows if r['gold']==gold]
        w=lambda r:r['weight'] if weighted else 1
        n=sum(w(r) for r in subset if rule(r)!=gold)
        total=sum(map(w,subset))
        yield n,total,100*n/total
def decision(r,method):
    d=dec[r['id']]
    assert r['schema']==d['schema'] and r['cohort']==d['cohort']
    for key in ['scoped','bespoke']:assert d['schema_'+key]==(r['schema'] and d[key])
    return d[method]
for (key,cells),method in zip(table('verifier-extension'),['schema','scoped','schema_scoped','bespoke','schema_bespoke',None],strict=True):
    vals=[pair[0 if method else 1] for group in cohorts.values() for pair in rates(group,lambda r:decision(r,method or 'schema'))]
    compare(key,nums(' '.join(cells[1:])),vals,'Unweighted false acceptance and rejection counts or denominators in S1, S2C and S3. Released decisions.')
tf=json.loads(Path('reviews/reviewer_B_evidence/results.json').read_bytes())['TabFact']
for (key,cells),method in zip(table('verifier-table'),['schema','schema_scoped','schema_bespoke','Bespoke','DeBERTa'],strict=True):
    if method in tf:
        d=tf[method]
        vals=[100*d['false_accept']/111,100*d['false_reject']/89,d['auc']]
    else: vals=[p[2] for p in rates(cohorts['S1-unseen'],lambda r:decision(r,method),True)]
    compare(key,nums(' '.join(cells[1:])),vals,'IPW on unseen S1, or TabFact 111 refuted and 89 entailed under fixed thresholds.')
ev='evidence/verifiers_v5/'
lengths=read(ev+'minicheck_s2c_token_lengths_v5.json')['items']
for (key,cells),mode in zip(table('minicheck-s2c-2x2'),['unified_linearized','scoped_decontext'],strict=True):
    scores={r['id']:r['min_sentence_support_prob'] for r in read(ev+'minicheck_'+mode+'_v5.json')}
    vals=[statistics.median(lengths[r['id']][mode.split('_')[0]+'_premise_tokens'] for r in cohorts['S2C'])]
    for tau in [.5,.234,.615]:
        for n,d,p in rates(cohorts['S2C'],lambda r:scores[r['id']]>=tau):vals.extend([p,n,d])
    compare(key,nums(' '.join(cells)),vals,'192 S2C records, stored premise token counts and support scores at three fixed cutoffs.')
params=fit['models']['V5_calibrated_logistic']
for i,(key,cells) in enumerate(table('coefficients-table-v4')):
    if i<10:
        label=fit['features'][i]
        assert label in cells[0].replace('\\','')
        printed=nums(' '.join(cells[2:]))
        vals=[fit['training_matrix_stats']['feature_sds'][label],params['coefficients'][i]]
    else:
        printed=nums(cells[1].replace('L2','')+cells[-1])
        vals=[fit['training_matrix_stats']['matrix_rank'],len(fit['features']),params['best_C'],params['cv_folds'],next(a['mean_margin'] for a in params['cv_grid'] if a['C']==params['best_C']),params['threshold'],params['intercept']]
    compare(key,printed,vals,'Archived fit statistics and coefficient transcription. Feature semantics and refitting excluded.')
Path('evidence/verifier-tables.json').write_text(json.dumps(results,indent=2))
bad={k:r for k,r in results.items() if r['disagreements']}
print(len(results),len(bad),list(bad.items())[:2])
assert not bad
