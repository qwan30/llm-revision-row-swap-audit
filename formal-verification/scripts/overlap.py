"""Resolve TabFact overlap by prompt digest and audit the two blind readings."""
from pathlib import Path
import csv,json,math,hashlib,subprocess,sys
root = Path('.work/supp/study')
base = root/'tmlr_upgrade/external_verifier'
old = json.loads((root/'validation/04_external_benchmark/cross_dataset/tabfact_items.json').read_bytes())['items']
items = (base/'tabfact200_items.json').read_bytes()
new = json.loads(items)['items']
subset = {r['prompt_sha256']:r for r in old}
full = {r['prompt_sha256']:r for r in new}
assert len(subset)==48 and len(full)==len({r['table'] for r in new})==200
assert all(all(full[k][f]==r[f] for f in ['table','document','claim','label']) for k,r in subset.items())
deb = json.loads((base/'tabfact200_deberta_scores.json').read_bytes())
assert deb['items_sha256']==hashlib.sha256(items).hexdigest()
assert sum(r['premise_deberta_tokens']>1024 for r in deb['records'])==5
scores = {r['table']:r['support_prob'] for r in deb['records']}
bes = {}
for line in (base/'tabfact200_bespoke_logits.jsonl').read_text().splitlines():
    r = json.loads(line)
    value = math.fsum(math.exp(v['logprob']) for v in r['top5'] if v['token'].lower()=='yes')
    assert math.isclose(value,r['support'],abs_tol=1e-12)
    bes[r['prompt_sha256']] = value
assert len(bes)==202 and full.keys()<=bes.keys() and len(scores)==200
out = {}
for name,pred,cut,expected in [('Bespoke',bes,.631,[149,37,112,.830]),('DeBERTa',{k:scores[r['table']] for k,r in full.items()},.234,[120,27,93,.591])]:
    yes,no = [[pred[k] for k,r in full.items() if r['label']==label] for label in (1,0)]
    assert (len(yes),len(no))==(89,111)
    auc = sum((x>y)+.5*(x==y) for x in yes for y in no)/(89*111)
    correct = {k for k,r in full.items() if (pred[k]>=cut)==r['label']}
    values = [len(correct),len(correct&subset.keys()),len(correct-subset.keys()),round(auc,3)]
    print(name,values)
    assert values==expected
    out[name] = dict(correct=values[0],overlap=values[1],additional=values[2],auc=auc)
    if name=='Bespoke':
        assert all(subset[k]['label']==1 for k in subset.keys()-correct)
blind = root/'tmlr_upgrade/study3c_blind'
subprocess.run([sys.executable,str(blind/'verify.py')],check=True)
with (blind/'slots.tsv').open(encoding='utf8',newline='') as f:
    rows=list(csv.DictReader(f,delimiter=chr(9)))
assert len(rows)==480 and all(r['read_A']==r['read_B'] for r in rows)
assert len({r['revision'] for r in rows})==164
diff = [r for r in rows if r['value_disagreement']=='1']
assert len(diff)==7 and len({r['id_A'] for r in diff})==4 and all(r['model']=='mistral-7b' for r in diff)
assert sum(r['parser_stale']!=r['review_stale'] for r in diff)==4
out['blind'] = dict(slots=len(rows),disagreements=len(diff))
Path('evidence/overlap.json').write_text(json.dumps(out,indent=2))

