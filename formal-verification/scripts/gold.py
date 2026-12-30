"""Check reviewer counts and sensitivity to adjudication using released records."""
import json, csv, hashlib
from collections import Counter
from pathlib import Path
if not __debug__: raise RuntimeError('Enable assertions')
root=Path('.work/supp/study')
def read(p):return json.loads((root/p).read_bytes())
gold='evidence/gold_v5/'
refs=read(gold+'all_1046_resolved_gold_v5.json')
adjudicated=read(gold+'author_item_adjudication_ledger_v5.json')['items']
assert len(refs)==1046 and len(adjudicated)==705
out={}
sources=Counter(r['adjudication_source'] for r in refs.values())
assert sorted(sources.values())==[112,193,341,400]
out['sources']=sources
assert {k for k,r in refs.items() if r['adjudication_source'].startswith('author_')}==adjudicated.keys()
assert sum(r['pass_a_factual_valid']==r['pass_b_factual_valid']!=r['gold_passage_valid'] for r in refs.values())==274
seen=set()
for line in (root/gold/'dual_rubric_receipts_r2_v5.jsonl').read_text(encoding='utf8').splitlines():
    r=json.loads(line)
    k,role=r['blind_id'],r['pass_role']
    assert (k,role) not in seen and r['model_family']==refs[k][role+'_family']!=refs[k]['editor_family']
    assert r['max_tokens']==512 and r['status']=='completed' and r['finish_reason']!='length'
    assert hashlib.sha256(r['raw_response'].encode()).hexdigest()==r['response_sha256']
    seen.add((k,role))
assert seen=={(k,role) for k in refs for role in ['pass_a','pass_b']}
out['receipts']=len(seen)
for c in sorted({r['cohort'] for r in refs.values()}):
    pairs=[(r['pass_a_factual_valid'],r['pass_b_factual_valid']) for r in refs.values() if r['cohort']==c]
    n=len(pairs)
    a,b=map(sum,zip(*pairs))
    chance=a*b+(n-a)*(n-b)
    k=(n*sum(x==y for x,y in pairs)-chance)/(n*n-chance)
    out[c]=[n,k]
    assert round(k,3)=={133:.218,361:.103,192:.175,360:.380}[n],(c,k)
sheets={}
for p in (root/'evidence/human_audit_packet').glob('*sheet.csv'):
    with p.open(encoding='utf-8-sig',newline='') as f: rows=list(csv.DictReader(f))
    assert rows and all(not r[k] for r in rows for k in ['factual_full_passage_valid','strict_target_only_valid'])
    sheets[p.name]=len(rows)
assert len(sheets)==6
out['blank_sheets']=sheets
items={r['id']:r for r in read('postfreeze_verifiers/inputs.json') if r['cohort']!='challenge'}
mapping=read(gold+'study3_gold_360_v5.json')['gold_by_job_key']
assert len(mapping)==360
for job,r in mapping.items():
    blind=r['blind_id']
    assert blind=='S3G_'+hashlib.sha256(job.encode()).hexdigest()[:12]
    refs[job]=refs.pop(blind)
    if blind in adjudicated: adjudicated[job]=adjudicated.pop(blind)
assert items.keys()==refs.keys() and all(items[k]['gold']==r['gold_passage_valid'] for k,r in refs.items())
pred=read('postfreeze_verifiers/decisions.json')
pot=read('evidence/verifiers_v5/pot_verifier_cache_v5.json')
for k,r in pot.items():pred[k.rsplit('::',1)[0]]['pot']=bool(r['execution'].get('overall_passage_valid',False))
for group,expected in [('S2C',[[76,2,13],[2,0,0]]),('S3',[[139,0,25],[67,0,2]])]:
    result=[]
    for condition in [True,False]:
        ids=[k for k,r in items.items() if r['cohort']==group and (k in adjudicated)==condition and not r['gold']]
        result.append([len(ids)]+[sum(pred[k][field] for k in ids) for field in ['schema','scoped']])
    assert result==expected,result
    out[group]=result
scoped={r['id']:r['min_sentence_support_prob'] for r in read('evidence/verifiers_v5/minicheck_scoped_decontext_v5.json')}
for t in [.229,.234]:
    pair=[sum((scoped[k]>=t)!=y for k,r in items.items() if r['cohort']=='S2C' and r['gold']==y) for y in [False,True]]
    assert pair==([14,21] if t==.229 else [13,21])
    out[str(t)]=pair
unseen={k for k,r in items.items() if r['cohort']=='S1-unseen'}
prior={k for k,r in items.items() if r['cohort']=='S1-inspected'}
groups={r['id']:r['group'] for r in read('evidence/scoring_v2/sealed_heldout/id-labels.json')['rows']}
shared={groups[k] for k in unseen}&{groups[k] for k in prior}
assert len(shared)==32 and sum(groups[k] in shared for k in unseen)==242
assert not {items[k]['passage'] for k in prior}&{items[k]['passage'] for k in unseen}
for y,expected in [(False,[122,2,50,28]),(True,[97,12,28,15])]:
    eligible=[k for k in unseen if k in adjudicated and items[k]['gold']==y]
    counts=[len(eligible)]+[sum(pred[k][f]!=y for k in eligible) for f in ['schema','scoped','pot']]
    assert counts==expected,counts
    out['S1_adjudicated_'+str(y)]=counts
for flip in [set(),{'X54a12781b55e74','X912f8dfde32f60'}]:
    assert flip<=unseen and all('significant' in items[k]['passage'].lower() for k in flip)
    rates=[]
    for y in [False,True]:
        sub=[k for k in unseen if (items[k]['gold']^(k in flip))==y]
        rates.append(round(100*sum(items[k]['weight'] for k in sub if pred[k]['schema']!=y)/sum(items[k]['weight'] for k in sub),2))
    assert rates==([1.83,4.08] if flip else [1.17,4.54]),rates
    out['flip_'+str(len(flip))]=rates
k='Xbf1def4a6b9833'
assert k in prior and '0.307 for BM25 on panel VYKD' in items[k]['passage']
assert 'panel VYKD (15 queries), BM25 achieved 0.307' in items[k]['document']
out['inspected_example']=items[k]
Path('evidence/gold.json').write_text(json.dumps(out,indent=2))
print('1046 records, 2092 receipts, 6 blank sheets, 4 kappas, 3 adjudication strata and H2 sensitivity checked.')

