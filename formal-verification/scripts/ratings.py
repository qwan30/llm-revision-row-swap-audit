"""Recompute the blinded AI ratings and worst-case zero-event bound."""
from collections import Counter
import csv, hashlib, json, subprocess, sys, tempfile, zipfile
from fractions import Fraction
from math import comb
from pathlib import Path

study = Path('.work/supp/study')
base = study/'ai_replication'
units = json.loads((study/'evidence/human_audit_packet/sampling_manifest_blind.json').read_bytes())['sampled_units']
ids = {u['blind_id'] for u in units}
counts = Counter(u['cell_id'] for u in units)
assert len(ids) == len(units) == 144 and list(counts.values()) == [12]*12
assert all((u['population_N_c'],u['sample_n_c'],u['inclusion_prob_pi_c'],u['ht_weight_w_c']) == (30,12,.4,2.5) for u in units)

def sheet(name):
    with (base/name).open(encoding='utf-8-sig',newline='') as f:
        rows = list(csv.DictReader(f))
    result = {r['blind_id']:r for r in rows}
    assert len(result)==len(rows)
    return result

for name in ['rater-a.csv','rater-b.csv']:
    assert hashlib.sha256((base/name).read_bytes()).hexdigest()==json.loads((base/'rater-sha256.json').read_bytes())[name]
a,b,adj = map(sheet,['rater-a.csv','rater-b.csv','adjudication.csv'])
assert ids==a.keys()==b.keys()
out = {}
fields = ['factual_full_passage_valid','strict_target_only_valid','qualitative_direction_ok']
for field in fields:
    pairs = Counter((a[i][field],b[i][field]) for i in ids)
    assert all(x in '01' and len(x)==1 for pair in pairs for x in pair)
    agree = pairs['0','0']+pairs['1','1']
    chance = sum(sum(a[i][field]==x for i in ids)*sum(b[i][field]==x for i in ids) for x in '01')
    k = Fraction(144*agree-chance,144**2-chance)
    out[field] = dict(agree=agree,kappa=str(k),cells={x+y:pairs[x,y] for x in '01' for y in '01'})
    assert (agree,round(float(k),2))==((131,.44) if field==fields[2] else (144,1))
assert adj.keys()=={i for i in ids if a[i][fields[2]]!=b[i][fields[2]]}
assert all(r['reason'].strip() for r in adj.values())
dp = {0:Fraction(1)}
for n in counts.values():
    nxt = {}
    for total,p in dp.items():
        for j in range(31-n):
            nxt[total+j] = max(nxt.get(total+j,0),p*Fraction(comb(30-j,n),comb(30,n)))
    dp = nxt
upper = max(t for t,p in dp.items() if p>=Fraction(1,40))
assert upper==7
out.update(disputes=len(adj),upper=upper,max_zero={t:str(dp[t]) for t in [7,8]})
for name,field in zip(['V5_schema','V5_schema_strict'],fields):
    pred = json.loads((base/'verifier-decisions.json').read_bytes())[name]
    assert pred.keys()==ids and all(type(v)==bool for v in pred.values())
    for value,kind in enumerate(['FA','FR']):
        cohort = {i for i in ids if int(a[i][field])==value}
        errors = sum(pred[i]!=value for i in cohort)
        assert (errors,len(cohort))==(0,[86,58][value])
        out[name+kind] = [errors,len(cohort),100*upper/len(cohort)]

with tempfile.TemporaryDirectory(dir='.work') as tmp:
    with zipfile.ZipFile(next(Path('../pilot/study/TMLR-submit-v7/anonymous').glob('*.zip'))) as z:
        z.extractall(tmp)
    tmpbase = Path(tmp)/'study/ai_replication'
    for args in [['-m','unittest','-v','test_reconciliation'],['replay.py']]:
        result = subprocess.run([sys.executable,'-X','utf8',*args],cwd=tmpbase,capture_output=True,encoding='utf8')
        print(args,result.stdout,result.stderr,result.returncode)
        result.check_returncode()
    for name in ['summary.tex','verifier-decisions.json','agreement.json','results.json']:
        assert (tmpbase/name).read_bytes()==(base/name).read_bytes(), name
print(json.dumps(out,indent=2))
Path('evidence/ratings.json').write_text(json.dumps(out,indent=2))
