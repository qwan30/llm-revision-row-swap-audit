"""Post-freeze counts from individual released labels, plus isolated score replay."""
from pathlib import Path
import json, subprocess, sys, tempfile, zipfile
from collections import Counter

base = Path('.work/supp/study/postfreeze_verifiers')
items = json.loads((base/'inputs.json').read_bytes())
dec = json.loads((base/'decisions.json').read_bytes())
assert len(items)==len(dec)==1061 and {r['id'] for r in items}==dec.keys()
assert Counter(r['cohort'] for r in items)['val120']==133
for r in items:
    d = dec[r['id']]
    assert d['cohort']==r['cohort'] and d['schema']==r['schema']
    for g in ('scoped','bespoke'):
        assert d['schema_'+g]==(d['schema'] and d[g])

out = {}
for g,expected in zip(['schema','scoped','schema_scoped','bespoke','schema_bespoke'],
                      [[3,13,2,6,0,1],[58,34,13,21,27,2],[0,39,0,23,0,3],[40,38,4,36,10,4],[1,44,0,40,0,5]]):
    errors,totals = [],[]
    for c in ['S1-unseen','S2C','S3']:
        for label in [False,True]:
            group = [r for r in items if r['cohort']==c and r['gold']==label]
            totals.append(len(group))
            errors.append(sum(dec[r['id']][g]!=label for r in group))
    assert totals==[147,134,78,114,206,154] and errors==expected
    out[g] = errors
out['denominators'] = totals
for g,expected in [('schema_scoped',11),('schema_bespoke',12)]:
    challenge = Counter((bool(r['gold']),bool(r['schema']),dec[r['id']][g]) for r in items if r['cohort']=='challenge')
    assert challenge==Counter({(False,True,False):expected,(False,True,True):12-expected,(True,True,True):1,(False,False,False):2})
    out[g+'_mutation_rejections'] = expected
with tempfile.TemporaryDirectory(dir='.work') as tmp:
    with zipfile.ZipFile(next(Path('../pilot/study/TMLR-submit-v7/anonymous').glob('*.zip'))) as z:
        z.extractall(tmp)
    root = Path(tmp)/'study'
    for args in [['bespoke.py','prepare'],['replay.py'],['verify.py']]:
        cmd = [sys.executable,'-X','utf8','postfreeze_verifiers/'+args[0],*args[1:]]
        result = subprocess.run(cmd,cwd=root,capture_output=True,encoding='utf8')
        print(args,result.stdout,result.stderr,result.returncode)
        result.check_returncode()
    for name in ['inputs.json','summary.tex','summary.json','decisions.json']:
        assert (root/'postfreeze_verifiers'/name).read_bytes()==(base/name).read_bytes(),name
print(out)
Path('evidence/postfreeze.json').write_text(json.dumps(out,indent=2))
