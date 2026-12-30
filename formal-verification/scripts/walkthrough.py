import csv,json,sys
from pathlib import Path
root=Path('.work/supp/study').resolve()
sys.path.insert(0,str(root))
import study3_runner as runner
from schema_gate_v5 import TableSchema,evaluate_passage_v5
def load(path):
    return json.loads((root/'evidence'/path).read_bytes())
p='v5_prospective/'
b=next(b for b in load(p+'cases_v5_ext.json')['blocks'] if b['group']=='android-s3-03')
with open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig') as f:
    ledger={r['ID']:r['verbatim'] for r in csv.DictReader(f)}
shown=b['shown_rows_16']
for n,i in enumerate([0,1,3,4,10,12],43):
    for v in [f'{i:02}',*[shown[i][k] for k in ('result_id','panel','split','method','score')]]:
        assert v.replace(' ','') in ledger[f'C{n:03}'],v
assert 'ZQRM' not in runner.UNIFIED_INSTRUCTION and 'ZQRM' in b['drafts']['placeholder']
assert 'named dataset and query panel' in runner.UNIFIED_INSTRUCTION
data=load(p+'heldout_raw_generations_v5.json')|load(p+'heldout_oot_generations_v5.json')
schema=TableSchema.from_rows(shown,b['targets'])
out={'instruction':runner.UNIFIED_INSTRUCTION,'drafts':b['drafts'],'rows':shown,'revisions':{}}
for token in ['0.127','0.092']:
    assert token in b['drafts']['out_of_table_stale'] and token not in str(shown)
for m in ['qwen2.5-7b','llama3.1-8b','phi4-mini']:
    for arm in ['placeholder','stale','out_of_table_stale']:
        k=f'S3::android-s3-03::{arm}::{m}'
        s=data[k]['revision']
        assert 'panel ZQRM (10 queries)' in s
        a,z=('0.565','0.532') if arm=='stale' else ('0.298','0.289')
        assert f'BM25 achieved {a} nDCG@10, while BM25 + RM3 recorded {z} nDCG@10' in s
        accepted=evaluate_passage_v5(s,schema,pre_audit_locked=True)['v5_accept']
        assert accepted==(arm!='stale')
        out['revisions'][k]=[s,accepted]
q='scoring_v2/sealed_heldout/'
r,=[r for r in load(q+'id-labels.json')['rows'] if r['group']=='nfcorpus-12' and r['rung']=='L3_correct_16row' and r['condition']=='B' and r['model_family']=='phi4-mini']
s,=[x['prose'] for x in load(q+'blind-packet.json') if x['id']==r['id']]
target=next(c for c in load('cases_v2.json')['cases'] if c['group']=='nfcorpus-12')['targets'][0]
assert target['score']=='0.394' and target['result_id']==r['citations']['BM25']['id']=='R-94021F2805'
assert 'SCQM (15 queries), BM25 achieved 0.283' in s
out['NFCorpus']=[s,r,target]
Path('evidence/walkthrough.json').write_text(json.dumps(out,indent=2))
print('6 displayed rows, 9 revisions and gate decisions, one joined NFCorpus record. Prompt paraphrase confirmed.')
