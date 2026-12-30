"""Check the study lock inventories and the table of checkpoint contrasts."""
import csv,json,hashlib,re
from pathlib import Path
if not __debug__:raise RuntimeError('Enable assertions')
root=Path('.work/supp/study')
ev=root/'evidence'
def load(p):return json.loads(p.read_bytes())
v5=ev/'v5_prospective'
earlier=load(ev/'heldout-v2-lock.json')
wave=load(v5/'freeze_v5.json')
review=load(v5/'review_v5.json')
assert review['manifest_sha256']==hashlib.sha256((v5/'freeze_v5.json').read_bytes()).hexdigest()
assert review['reviewer_session']!=wave['executor_session']
assert earlier['model_gguf_sha256']==wave['model_gguf_sha256']
changed=[p for p,h in earlier['hashes'].items() if h!=earlier['original_pre_inference_hashes'][p]]
assert len(changed)==15 and len(earlier['hashes'])==len(earlier['original_pre_inference_hashes'])==24
out=dict(changed=changed,hardware=earlier['hardware'],review_digest=review['manifest_sha256'])
notices=(root/'THIRD_PARTY_NOTICES.md').read_text(encoding='utf8')
with open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig') as f:
    ledger={r['ID']:r for r in csv.DictReader(f)}
models=['qwen2.5-7b','llama3.1-8b','mistral-7b','phi4-mini']
for n,model in enumerate(models,670):
    sha=earlier['model_gguf_sha256'][model]
    row=ledger[f'C{n}']['verbatim'].replace(chr(92)+'_','_')
    assert sha in notices and sha[:8] in row
    out[model]=sha
stats=load(Path('evidence/secondary.json'))
table=Path('../pilot/study/TMLR-submit-v7/source/generated_v6/checkpoint-table.tex').read_text().splitlines()
for name,row in zip(models+['phi4-mini-q8'],table[4:9],strict=True):
    printed=[float(v.strip().rstrip(chr(92))) for v in row.split('&')[1:]]
    assert printed==[round(stats[name][key]['difference_pp'],2) for key in ['wave1','study3c','scigen']]
    out[name+'_effects']=printed
Path('evidence/provenance.json').write_text(json.dumps(out,indent=2))
print('4 matching model digests, 15 amended files, Wave 1 session and manifest link, 15 checkpoint effects.')
