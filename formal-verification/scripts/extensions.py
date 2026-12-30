"""Offline appendix checks on frozen records only."""
import csv, json, hashlib, sys, subprocess, math
from pathlib import Path
from collections import Counter
from scipy import stats
root = Path('.work/supp/study').resolve()
sys.path[:0] = [str(root/'study3b'),str(root)]
import experiment as tex
from schema_gate_v5 import TableSchema, evaluate_passage_v5

def read(p):
    return json.loads((root/p).read_bytes())
def sha(s):
    return hashlib.sha256(s.encode()).hexdigest()
def records(p):
    with (root/'validation'/p).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))
out = {}
cases = tex.load('cases.json')
tex.validate_cases(cases)
blocks = {c['block']:c for c in cases[2:]}
assert len(blocks)==30
ties = [sum(len(set(p(c)))==1 for c in blocks.values()) for p in [tex.stale_pair,lambda c:c['replacement']['scores']]]
assert ties==[0,25]
for c in blocks.values():
    assert len(c['rows'])==16 and all(len(r['ids'])==3 for r in c['rows']+[c['replacement']])
    assert tex.score(c,tex.sentence(c,c['rows'][c['target_slot']]['scores']))==0
    assert tex.score(c,tex.sentence(c,tex.stale_pair(c)))==2
ledger = records('05_statistical_audit/study3b_attribution_ledger.csv')
pos = {(r['block'],r['arm'],r['model']):r for r in ledger}
assert len(pos)==len(ledger)
counts, named, attr = Counter(),Counter(),Counter()
seen = set()
for path in (root/'study3b').glob('outputs_*.json'):
    for r in read(path):
        block,arm = r['job_key'].split('/')
        c = blocks[block]
        key = block,arm,r['model_family']
        assert key not in seen
        seen.add(key)
        assert sha(tex.make_prompt(c,arm))==r['prompt_sha256'] and sha(r['revision'])==r['revision_sha256']
        hits = [v for v in tex.stale_pair(c) if v in tex.TOKENS.findall(r['revision'])]
        counts[block,arm]+=len(hits)
        if hits:
            row = pos.pop(key)
            assert row['revision']==r['revision'] and sorted(row['retained'].split())==sorted(hits)
            attr[arm,row['interpretation']]+=len(hits)
            if row['interpretation']=='corresponding_method_target_panel':
                named[block,arm]+=len(hits)
assert not pos and len(seen)==240
for name,measure,expected in [('exact',counts,[136,46,37.5,27.62,47.38]),('named',named,[90,43,19.58,10.19,28.97])]:
    delta = [(measure[b,'present']-measure[b,'absent'])*12.5 for b in blocks]
    mean = sum(delta)/30
    half = stats.t.ppf(.975,29)*stats.sem(delta)
    values = [sum(measure[b,a] for b in blocks) for a in tex.ARMS]+[round(float(x),2) for x in [mean,mean-half,mean+half]]
    assert values==expected,values
    out[name] = values
assert [attr[a,'other_named_panel'] for a in tex.ARMS]==[42,0]
out['attribution'] = {str(k):v for k,v in attr.items()}
out['ties'] = ties
cases = {b['group']:b for b in read('evidence/v5_prospective/cases_v5_ext.json')['blocks']}
probes = records('06_evaluation_validation/independent_metamorphic_probes.csv')
assert len({(r['block'],r['variant']) for r in probes})==len(probes)==120
tally = Counter()
for r in probes:
    b = cases[r['block']]
    schema = TableSchema.from_rows(b['shown_rows_16'],b['targets'])
    assert evaluate_passage_v5(r['passage'],schema,pre_audit_locked=True)['v5_accept'] and r['gate_accept']=='True'
    a,z = map(float,[r['bm25'],r['rm3']])
    correct = dict(source=True,former_higher=a>z,latter_higher=z>a,same_ranked_score=a==z)[r['variant']]
    assert str(correct)==r['asserted_correct']
    if r['variant']!='source':
        tally[str(correct)]+=1
assert tally=={'True':30,'False':60}
out['accepted_variants'] = tally
p = 'validation/04_external_benchmark/cross_dataset/'
items = read(p+'tabfact_items.json')['items']
assert len(items)==len({i['table'] for i in items})==48 and sum(int(i['label']) for i in items)==22
m = read(p+'tabfact_results.json')['methods'][0]
assert (m['correct'],m['false_accept_scored'],m['false_reject_scored'],m['threshold'])==(37,0,11,.631)
ci = stats.binomtest(37,48).proportion_ci(method='wilson')
assert [round(x*100,1) for x in ci]==[63.5,86.7]
out['TabFact_aggregate_only'] = list(ci)
front = root/'tmlr_upgrade/frontier_v2'
subprocess.run([sys.executable,str(front/'openrouter_results.py'),'--check'],check=True)
h = front/'openrouter_heldout'
report = read(h/'results.json')
protocol = read(h/'protocol.json')
assert protocol['max_output_tokens']==768
assert (report['planned_responses'],report['returned_responses'])==(1260,259)
models = list(report['models'].values())
assert [m['returned'] for m in models]==[180,79,0,0,0,0,0]
q = models[0]['quality']
assert q['reasoning_tokens_reported']==80834 and q['finish_reasons']==dict(stop=153,length=27) and len(q['empty_output_ids'])==23
for name,n,limits in [('wave1',[5,5],[-18.3,15]),('study3c',[8,4],[-13.3,26.7]),('scigen',[1,4],[-13.3,3.3])]:
    d = models[0]['contrasts'][name]
    assert d['holm_p_21_planned']==1 and d['blank_or_interrupted_counts']==n
    lo,hi = d['bounds_pp_if_blank_or_interrupted_outcomes_unknown']
    assert [round(lo,1),round(hi,1)]==limits and math.isclose(hi-lo,sum(n)*100/30)
    out[name]=[n,lo,hi]
print(out)
Path('evidence/extensions.json').write_text(json.dumps(out,indent=2))
