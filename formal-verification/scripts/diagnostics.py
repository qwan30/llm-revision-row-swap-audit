"""Check manuscript examples and denominators from archived claim and revision records."""
from collections import Counter,defaultdict
import csv,json,re,sys,statistics
from pathlib import Path
from scipy.stats import t,nct
if not __debug__: raise RuntimeError('Enable assertions')
root=Path('.work/supp/study').resolve()
sys.path.insert(0,str(root))
import study3_scorer
def read(p):return json.loads((root/p).read_bytes())
cases={r['group']:r for r in read('evidence/cases_v2.json')['cases']}
assert len(cases)==96 and len({r['dataset'] for r in cases.values()})==6
for c in cases.values():
    assert re.fullmatch('[A-Z]{4}',c['target_panel'])
    for key,lo,hi in [('far',.075,.220),('near',.003,.025)]:
        assert lo<=abs(c['signed_gaps'][key])<=hi,(c['group'],key,c['signed_gaps'])
        assert [len(c['rungs'][r]['rows_'+key]) for r in sorted(c['rungs'])]==[3,8,16]
with (root/'tables_v2/sealed_heldout-claims-v2.csv').open() as f:
    rows=list(csv.DictReader(f))
out={}
packet=read('evidence/scoring_v2/sealed_heldout/blind-packet.json')
assert len(packet)==1728 and not any(re.search('R-[0-9A-F]{10}',r['prose']) for r in packet)
out['two_panels']=next(x['prose'] for x in packet if x['id']=='X61f9235222c9ba')
print(out['two_panels'])
aa,bb=[Counter(r[k] for r in rows) for k in ['label','judge_label']]
n=len(rows)
chance=sum(aa[k]*bb[k] for k in aa)
kappa=(sum(r['label']==r['judge_label'] for r in rows)*n-chance)/(n*n-chance)
assert n==3456 and round(kappa,3)==.833
out['kappa']=kappa
for cited in [False,True]:
    sub=[r for r in rows if (r['condition'] in 'BD')==cited]
    counts=Counter(r['label'] for r in sub)
    assert len(sub)==1728 and len(sub)-counts['correct']==(547 if cited else 455)
    out['cited_'+str(cited)]=counts
strict_ids=Counter(r['id_status'] for r in rows if r['condition'] in 'BD' and r['label']=='correct')
assert strict_ids=={'target_id':676,'missing':445,'other_row_id':57,'unknown_id':3}
out['strict_id_fr']=dict(status=strict_ids,rejected=1181-strict_ids['target_id'],correct=sum(strict_ids.values()))
swaps=[r for r in rows if r['label']=='misattributed']
same=[r for r in swaps if r['reported_score']==r['expected_score']]
assert len(swaps)==555 and len(same)==13
def condition(r):return 'far' if r['condition'] in 'AB' else 'near'
for r in same:
    shown=cases[r['group']]['rungs'][r['rung']]['rows_'+condition(r)]
    assert sum(x['score']==r['expected_score'] for x in shown)==1
l3=[r for r in swaps if r['rung'].startswith('L3')]
retained=0
for r in l3:
    draft=cases[r['group']]['rungs'][r['rung']]['draft_'+condition(r)]
    scores=re.findall(r'0[.][0-9]{3}',draft)
    assert len(scores)==2
    retained+=scores[int(r['method']!='BM25')]==r['reported_score']
print(len(l3),retained)
assert (len(l3),retained)==(408,259)
sub=[r for r in swaps if r['reported_score']!=r['expected_score'] and r['condition'] in 'BD']
adj=[r for r in sub if r['id_status']=='target_id']
wide=[r for r in sub if r['passage_id_status']=='target_id_present']
out['pointers']=[len(sub),len(adj),len(wide),len({r['blind_id'] for r in sub}),len({r['blind_id'] for r in adj})]
assert out['pointers']==[262,5,41,165,4],out
p='evidence/v5_prospective/'
blocks={b['group']:b for b in read(p+'cases_v5_ext.json')['blocks']}
gens=read(p+'heldout_raw_generations_v5.json')|read(p+'heldout_oot_generations_v5.json')
scope_errors=0
labels,seed,positions,subset=Counter(),Counter(),Counter(),Counter()
by=defaultdict(Counter)
for key,r in gens.items():
    _,group,arm,model=key.split('::')
    b=blocks[group]
    vals=[float(row['score']) for row in b['shown_rows_16']]
    seeds=b['out_of_table_stale_scores']
    inside=all(min(vals)<=float(v)<=max(vals) for v in seeds.values())
    claims=study3_scorer.score_passage_v5(r['revision'],b['targets'],b['shown_rows_16'],b['stale_seed_scores'],arm_seed_scores=seeds if arm=='out_of_table_stale' else {},out_of_table_seed_scores=seeds)['target_claims']
    for c in claims:
        e=c['fixed16_target_numeric_error']
        by[group][arm]+=e
        if inside:subset[arm]+=e
        if arm=='placeholder':positions[b['target_slot_row_index']]+=e
        if arm=='out_of_table_stale':
            scope_errors+=int(c['label']=='misattributed' and c['expected_score']==c['reported_score'])
            labels[c['label']]+=1
            if c['exact_arm_seed_retention']:seed[c['label']]+=1
print(labels,seed,positions,subset)
assert sorted(labels.values())==[6,15,45,48,126] and sorted(seed.values())==[4,46]
assert [positions[k] for k in [0,6,13]]==[2,26,29]
assert [subset[k] for k in ['placeholder','out_of_table_stale','stale']]==[29,58,82]
assert scope_errors==2
out.update(scope_errors=scope_errors,wave2=labels,seed=seed,positions=positions,inside=subset)
arm_counts=Counter(tuple(k.split('::')[1:3]) for k in gens)
assert len(arm_counts)==90 and set(arm_counts.values())=={4}
out['slot_intervals']={}
for position in (0,6,13):
    for arm in ('placeholder','stale','out_of_table_stale'):
        rates=[v[arm]*100/8 for g,v in by.items() if blocks[g]['target_slot_row_index']==position]
        assert len(rates)==10
        mean=statistics.mean(rates)
        half=float(t.ppf(.975,9))*statistics.stdev(rates)/10**.5
        out['slot_intervals'][f'R{position}_{arm}']=[mean,mean-half,mean+half]
assert [round(x,2) for x in out['slot_intervals']['R0_placeholder']]==[2.5,-3.16,8.16]
sd=statistics.stdev((r['stale']-r['placeholder'])*12.5 for r in by.values())
assert len(by)==30 and round(sd,2)==25.59
crit=t.ppf(.975,29)
def power(s,effect=10):
    shift=effect*30**.5/s
    from scipy.integrate import quad
    from scipy.stats import chi2,norm
    def density(x):
        boundary=crit*(x/29)**.5
        return chi2.pdf(x,29)*(norm.cdf(-boundary-shift)+norm.sf(boundary-shift))
    val,err=quad(density,0,float('inf'),epsabs=1e-11,epsrel=1e-11)
    assert err<1e-9
    reference=nct.cdf(-crit,29,shift)+nct.sf(crit,29,shift)
    if reference==reference: assert abs(reference-val)<1e-9
    return float(100*val)
out['power']=[power(s) for s in [16.90,22.78,43.63,sd]]+[power(sd,43.75)]
assert [round(x,1) for x in out['power']]==[87.9,64.2,22.9,54.4,100.0]
assert round(out['power'][0],2)==87.94
dev=defaultdict(Counter)
pilot=read(p+'dev_raw_generations_v5.json')
assert len(pilot)==48
for key,r in pilot.items():
    _,group,arm,model=key.split('::')
    b=blocks[group]
    claims=study3_scorer.score_passage_v5(r['revision'],b['targets'],b['shown_rows_16'],b['stale_seed_scores'],arm_seed_scores={},out_of_table_seed_scores=b['out_of_table_stale_scores'])['target_claims']
    dev[group][arm]+=sum(c['fixed16_target_numeric_error'] for c in claims)
assert len(dev)==6 and set(dev).isdisjoint(by)
effects=[(v['stale']-v['placeholder'])*12.5 for v in dev.values()]
pilot_sd=statistics.stdev(effects)
out['pilot']=dict(blocks=effects,sd=pilot_sd,power=power(pilot_sd),rounded_sd_power=power(round(pilot_sd,2)))
print(out['pilot'])
assert round(pilot_sd,2)==15.81
assert round(out['pilot']['power'],2)==91.73
assert round(out['pilot']['rounded_sd_power'],2)==91.74
Path('evidence/diagnostics.json').write_text(json.dumps(out,indent=2))

