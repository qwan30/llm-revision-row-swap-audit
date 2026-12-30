"""Audit archived arena aggregates and derive dominance from both coordinates."""
import csv, json, re
from pathlib import Path
from scipy.stats import binomtest
if not __debug__: raise RuntimeError('Enable assertions')
src=Path('.work/supp/study')
arena=json.loads((src/'evidence/verifiers_v5/verifier_arena_v5.json').read_bytes())
legacy=json.loads(Path('evidence/render-legacy.json').read_bytes())
assert len(legacy)==31 and all(a==b for a,b in legacy.values())
with open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig') as f:
    rows={int(r['ID'][1:]):r for r in csv.DictReader(f)}
out={}
def record(n,values,start=1):
    raw=' '.join(rows[n]['verbatim'].split('&')[start:])
    given=[float(x) for x in re.findall(r'[0-9]+(?:[.][0-9]+)?',raw)]
    assert given==values,(n,given,values)
    out[n]=dict(location=rows[n]['location'],checked=values)
def rate(d,weighted):
    for field,x,y in [('far_pct','fa','n_flawed'),('frr_pct','fr','n_clean')]:
        assert abs(d[field]-100*d[x]/d[y])<=.005000001
    return [d[('post_strat_' if weighted else '')+x+'_pct'] for x in ['far','frr']]
def raw(d):
    return [d[k] for k in ('fa','n_flawed','fr','n_clean')]
def stats(split,key):
    return arena[split]['verifiers'][key]
u='S1_unseen_281'
splits=['val120',u,'S2C_192','S3_360']
order=['V0_token_set_membership','MiniCheck_Linearized_050','MiniCheck_Scoped_Decontext_050','MiniCheck_Scoped_Decontext','LLM_Verifier_4Fam_Default','PoLL_3Fam_Jury','LLM_Verifier_4Fam_CoT','PoT_Verifier_4Fam','V4_full_scope_passage_gate','V4_arth_delta_passive_gate','V5_schema_gate']
points={}
for i,key in enumerate(order):
    a,b,c,d=points[key]=[rate(stats(s,key),j<2) for j,s in enumerate(splits)]
    record(532+i,a+b+raw(stats(u,key))+c+d)
for i,key in enumerate(order[:-1]):
    labels=[]
    for base,comp in zip(points[order[-1]],points[key]):
        x,y=[round(c-b,2) for b,c in zip(base,comp)]
        if min(x,y)<0:
            label='Trade-off ($-$'+('FAR' if x<0 else 'FRR')+f' {-min(x,y):.2f})'
        else:
            label='Dom.'+chr(92)+' ('+('both' if min(x,y)>0 else 'FAR tie' if x==0 else 'FRR tie')+')'
        labels.append(label)
    assert [s.strip().rstrip(chr(92)) for s in rows[572+i]['verbatim'].split('&')[1:]]==labels,(key,labels)
    out[572+i]=dict(location=rows[572+i]['location'],checked=labels)
fallback=['PoT_Verifier_4Fam_ZeroCoTFallback','PoT_Verifier_4Fam_CoTFallback']
cp_diff={}
for i,key in enumerate(order[:2]+['MiniCheck_Linearized_CalJ']+order[2:8]+fallback+order[8:]+['V5_schema_r3_grammar']):
    ins,b,all_s,val,s2=[stats(s,key) for s in ['S1_inspected_80',u,'S1_all_361','val120','S2C_192']]
    assert all_s['fa']==b['fa']+ins['fa'] and all_s['fr']==b['fr']+ins['fr']
    cp=[round(x,1) for x in val['frr_cp95_pct']]
    direct=[round(100*v,1) for v in binomtest(val['fr'],val['n_clean']).proportion_ci(method='exact')]
    if cp!=direct: cp_diff[624+i]=dict(direct=direct,printed=cp)
    record(624+i,raw(ins)+rate(b,True)+b['manski_bounds_1728_far_pct']+b['imbens_manski_ci95_1728_far_pct']+rate(all_s,True)+cp+rate(s2,False))
for i,fam in enumerate(['qwen2.5-7b','llama3.1-8b','mistral-7b','phi4-mini']):
    values=[]
    for s,mode in [(u,'zeroshot_4fam'),(u,'cot_4fam')]+[(s,'pot_4fam') for s in splits[1:]]:
        data=arena[s]['per_family_breakdown'][mode][fam]
        values+=rate(data,s==u)
        if mode=='pot_4fam': values.append(round(data['exec_fail_pct'],1))
    record(643+i,values,2)
for n,key in [(647,order[7]),(649,fallback[0]),(650,fallback[1]),(651,'LLM_Judge_A_Cached'),(652,order[5])]:
    values=[]
    for s in (splits[1:] if n<651 else [u]):
        data=stats(s,key)
        values+=rate(data,s==u)
        if n==647: values.append(data['exec_fail_pct'])
    record(n,values,2)
print('Matched before pooled analysis',len(out),'rows. Direct interval differences',cp_diff)

cohorts=['S1-unseen','S2C','S3']
items=json.loads((src/'postfreeze_verifiers/inputs.json').read_bytes())
pot=json.loads((src/'evidence/verifiers_v5/pot_verifier_cache_v5.json').read_bytes())
lookup={k.rsplit('::',1)[0]:(k.rsplit('::',1)[1],r['execution']) for k,r in pot.items()}
assert len(lookup)==len(pot)
values=[]
for group in cohorts:
    sub=[r for r in items if r['cohort']==group and lookup[r['id']][0]!='mistral-7b']
    for y in (False,True):
        eligible=[r for r in sub if r['gold']==y]
        bad=[r for r in eligible if bool(lookup[r['id']][1].get('overall_passage_valid',False))!=y]
        values.append(round(100*sum(r['weight'] for r in bad)/sum(r['weight'] for r in eligible),2))
    values.append(round(100*sum(not lookup[r['id']][1]['executed_ok'] for r in sub)/len(sub),1))
print('Three-family raw rates',values)
record(648,values,2)

assert set(cp_diff)=={631}
assert len(out)==46
Path('evidence/arena.json').write_text(json.dumps(dict(rows=out,direct_cp_differences=cp_diff),indent=2))
