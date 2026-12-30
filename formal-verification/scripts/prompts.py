from pathlib import Path
from collections import Counter,defaultdict
import sys,hashlib,json,subprocess
if not __debug__:raise RuntimeError
study=Path('.work/supp/study').resolve()
def read(path):return json.loads(path.read_bytes())
def validate(r,p):
    for src,txt in [('prompt',p),('revision',r['revision'])]:
        assert hashlib.sha256(txt.encode()).hexdigest()==r[src+'_sha256'],(r['job_key'],src)
if len(sys.argv)==1:
    for task in ['wave','study3c','external_prose']:
        result=subprocess.run([sys.executable,__file__,task],capture_output=True)
        Path('evidence/'+task+'-prompt.log').write_bytes(result.stdout+result.stderr+f'exit={result.returncode}'.encode())
        result.check_returncode()
    sys.exit()
task=sys.argv[1]
sys.path.insert(0,str(study))
stats=defaultdict(Counter)
seen=set()
if task=='wave':
    import study3_runner as runner,study3_scorer as scorer
    root=study/'evidence/v5_prospective'
    cases={b['group']:b for b in read(root/'cases_v5_ext.json')['blocks'] if b['split_role']=='sealed_heldout'}
    for b in cases.values():
        a=b['drafts']['placeholder']
        assert len(b['shown_rows_16'])==16 and len(b['targets'])==2
        for tag,method in [('<BM25_SCORE>','BM25'),('<RERANK_SCORE>','BM25 + RM3')]:
            a=a.replace(tag,b['stale_seed_scores'][method])
        assert a==b['drafts']['stale']
    for name in ['heldout_raw_generations_v5.json','heldout_oot_generations_v5.json']:
        for key,r in read(root/name).items():
            _,g,arm,m=key.split('::')
            b=cases[g]
            assert key==r['job_key'] and m==r['model_family']
            validate(r,runner.build_study3_prompt(b,arm))
            seen.add((g,m,arm))
            seeds={'placeholder':{},'stale':b['stale_seed_scores'],'out_of_table_stale':b['out_of_table_stale_scores']}[arm]
            result=scorer.score_passage_v5(r['revision'],b['targets'],b['shown_rows_16'],b['stale_seed_scores'],arm_seed_scores=seeds,out_of_table_seed_scores=b['out_of_table_stale_scores'],group_id=g,target_slot_row_index=b['target_slot_row_index'])
            for c in result['target_claims']:
                stats[arm].update(n=1,error=c['fixed16_target_numeric_error'],draft=c['exact_arm_seed_retention'],donor=c['exact_stale_seed_retention'])
                if c['exact_stale_seed_retention']:stats[arm][c['label']]+=1
    assert len(seen)==360 and len(cases)==30
    for arm,total in zip(['placeholder','stale','out_of_table_stale'],[(240,57,0,5),(240,162,134,134),(240,114,50,10)]):
        assert tuple(stats[arm][k] for k in ['n','error','draft','donor'])==total,stats
    assert stats['stale']['ambiguous']==13 and stats['stale']['misattributed']==121
else:
    root=study/'tmlr_upgrade'/task
    sys.path.insert(0,str(root))
    import experiment,scorer
    cases={c['block']:c for c in read(root/'cases.json') if c['split']=='sealed_heldout'}
    for c in cases.values():
        if task=='study3c':
            a,b=[experiment.make_prompt(c,arm).splitlines() for arm in ('present','absent')]
            changed=[(x,y) for x,y in zip(a,b,strict=True) if x!=y]
            assert len(changed)==1
            x,y=changed[0]
            assert x.split(' | ')[:-2]==y.split(' | ')[:-2] and c['target_slot']!=c['replacement_slot']
            assert x.split(' | ')[-2:]==c['rows'][c['replacement_slot']]['scores'] and y.split(' | ')[-2:]==c['replacement']['scores']
        else:
            stats['tiers'][c['source_tier']]+=1
            assert c['target_row_index']!=c['donor_row_index']
    for f in root.glob('outputs_*.json'):
        for r in read(f):
            g,arm=r['job_key'].split('/')
            seen.add((g,r['model_family'],arm))
            c=cases[g]
            prompt=experiment.make_prompt(c,arm)
            validate(r,prompt)
            result=scorer.score_revision(c,r['revision'])
            if task=='study3c':
                for k in ['target_slot_stale','unresolved_slots','contradictory_slots']:stats[arm][k]+=result[k]
                if g=='G01' and arm=='present' and r['model_family']=='mistral-7b':print(r['revision'],result['target_by_method'])
            else:
                assert all(str(x) in prompt for x in [c['target_row_label'],*c['target_col_names']])
                if arm=='regenerate_from_table':assert '35 to 70' in prompt and 'Results draft' not in prompt
                else:assert "author's wording" in prompt and c['masked_draft' if arm=='mask_then_revise' else 'stale_draft'] in prompt
                for k in ['target_recovered','stale_retained','clean_both_recovered','masked_rouge_l']:stats[arm][k]+=result[k]
            stats[arm]['n']+=1
    assert len(cases)==30 and len(seen)==(240 if task=='study3c' else 360)
if task=='external_prose':
    assert stats['tiers']=={'expert':8,'medium':22}
    for arm,expected in zip(('direct_stale','mask_then_revise','regenerate_from_table'),[(78.3,22.1,68.3,.908),(91.7,2.5,84.2,.988),(92.1,.8,88.3,.229)]):
        r=stats[arm]
        assert r['n']==120
        assert (round(r['target_recovered']/2.4,1),round(r['stale_retained']/2.4,1),round(r['clean_both_recovered']/1.2,1),round(r['masked_rouge_l']/120,3))==expected
if task=='study3c':
    for arm,expected in [('present',(70,14,4)),('absent',(33,3,1))]:
        assert tuple(stats[arm][k] for k in ['target_slot_stale','unresolved_slots','contradictory_slots'])==expected
print(task,len(seen),json.dumps(stats))
Path('evidence/'+task+'-prompt.json').write_text(json.dumps(stats,indent=2))
