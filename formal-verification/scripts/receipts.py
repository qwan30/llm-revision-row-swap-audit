from pathlib import Path
import json,csv,hashlib,re,collections,subprocess,math
import openpyxl
if not __debug__:raise RuntimeError
h=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads(Path('SPEC_LOCK.json').read_bytes())
assert h('SPEC_LOCK.json')=='f1751c2db46198daafa7faa88227e1ad784722a4f451d1626d9550eda902845d'
for f,d in lock['files'].items():assert h(f)==d
assert h('Solution/Claims.lean') in Path('evidence/run.log').read_text()
for agent in 'AB':
    review=Path(f'reviews/final_review_{agent}.md').read_text(encoding='utf8')
    assert h('Solution/Claims.lean') in review
rows=list(csv.DictReader(open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig')))
assert [r['Lean'] for r in rows if r['Lean']]==lock['theorems']
for field in ['EMPIRICAL','PROOF','REVIEW']:print(field,collections.Counter(r[field] for r in rows))
for f in Path('.').glob('*.md'):
    for link in re.findall(r'\]\(([^)]+)\)',f.read_text(encoding='utf8')):assert Path(link).exists(),link
archive=json.loads(Path('evidence/cleanroom_replay.json').read_bytes())
assert archive['passed'] and archive['pdf_byte_identical'] and archive['zip_byte_identical']
assert len(archive['matches_original_members'])==14 and all(archive['matches_original_members'].values())
assert 'OK\nexit=0' in Path('evidence/tests.log').read_text()
assert json.loads(Path('evidence/independent-repeat.json').read_bytes())==json.loads(Path('reviews/reviewer_B_evidence/results.json').read_bytes())
audit=Path('evidence/audit.log').read_text()
assert [s for s in audit.splitlines() if s.startswith("'")]==[
    f"'{name}' "+('does not depend on any axioms' if i<6 else 'depends on axioms: [propext, Quot.sound]')
    for i,name in enumerate(lock['theorems'])]
assert 'type mismatch' in Path('evidence/type.log').read_text()
assert 'REJECT' in Path('evidence/dependency.log').read_text()
assert '[sorryAx]' in Path('evidence/axiom.log').read_text()
assert 'Three controls rejected.' in Path('evidence/run.log').read_text()
checks={}
for file in ('study1-tables','retrieval','study2','verifier-tables'):
    checks.update(json.loads(Path('evidence/'+file+'.json').read_bytes()))
assert len(checks)==162
assert sum(isinstance(v,(float,int)) and s not in ['--','sim.'] for r in checks.values()
           for v,s in zip(r['recomputed'],r['printed'],strict=True))==1164
assert sum(s not in ['--','sim.'] for r in checks.values() for s in r['printed'])==1210
assert len({r['location'] for r in rows if r['location'] in checks})==162
found=set()
for row in rows:
    if row['location'] in checks:
        record=checks[row['location']]
        assert row['REVIEW']=='OPEN'
        if record['disagreements']:
            found.add(row['ID'])
            for j in record['disagreements']:
                assert record['double_rounding'][str(j)]==float(record['printed'][j])
assert found=={'C367','C368','C381','C404'}
for file in ['scripts/decisions.py','evidence/decisions.json','evidence/claim-decisions.csv']:
    assert h(file) in Path('reviews/appendix_B.md').read_text(encoding='utf8')
trace=list(csv.DictReader(open('evidence/claim-decisions.csv')))
assert len(trace)==len({(r['split'],r['id'],r['method']) for r in trace})==9216
assert all(len({r[c] for c in ['stored_v4','stored_v5','reparsed_v4','reparsed_v5']})==1 for r in trace)
assert len({(r['split'],r['id']) for r in trace if r['passage_v4']!=r['passage_v5']})==256
print('162 rows linked, four strict rounding mismatches retained. Decision hashes match independent review.')
for task in ['wave','study3c','external_prose']:
    log=Path(f'evidence/{task}-prompt.log').read_text(encoding='utf8')
    assert log.endswith('exit=0') and f"{task} {240 if task=='study3c' else 360} " in log
lookup={r['ID']:r for r in rows}
def traverse(cid,stack):
    assert cid not in stack,cid
    for key in lookup[cid]['dependencies'].split():traverse(key,stack+[cid])
for cid,row in lookup.items():
    traverse(cid,[])
    assert row['evidence'].strip()
    for path in row['evidence'].split():assert Path(path).is_file(),(cid,path)
print('Linked evidence exists and recorded dependencies are acyclic.')

# Expanded ledger and supplemental artifact receipts
coverage=json.loads(Path('evidence/coverage.json').read_bytes())
assert coverage['ledger_rows']==873 and coverage['substantive_rows']==779
assert coverage['EMPIRICAL']=={'REPRODUCED':467,'PARTIALLY_REPRODUCED':292,'NOT_APPLICABLE':109,'NOT_TESTABLE':5}
assert coverage['REVIEW']=={'OPEN':758,'CLOSED':103,'BLOCKED':12}
assert coverage['PROOF']=={'KERNEL_VERIFIED':9,'NOT_APPLICABLE':857,'UNPROVED':7}
assert [r['ID'] for r in rows]==[f'C{i:03}' for i in range(1,874)]
assert all(r['expanded_text'] and r['section_or_page'] and r['required_evidence'] for r in rows)
assert len(json.loads(Path('evidence/macro-map.json').read_bytes()))==190
for field in ('EMPIRICAL','REVIEW','PROOF','ORIGINAL_ARGUMENT','category'):
    assert coverage[field]==collections.Counter(r[field] for r in rows)
assert coverage['blocked']==[r['ID'] for r in rows if r['REVIEW']=='BLOCKED']
assert sum(r['category']!='layout or heading' for r in rows)==coverage['substantive_rows']
assert all((r['REVIEW']=='CLOSED')==(bool(r['Lean']) or r['category']=='layout or heading') for r in rows)
edges={(d,r['ID']) for r in rows for d in r['dependencies'].split()}
assert len(edges)==842
assert edges==set(re.findall(r'(C\d+) -> (C\d+);',Path('dependencies.dot').read_text()))
arena=json.loads(Path('evidence/arena.json').read_bytes())
assert len(arena['rows'])==46
for n,record in arena['rows'].items():
    assert record['checked'] and record['location']==lookup['C'+n]['location']
assert arena['direct_cp_differences']=={'631':{'direct':[21.2,45.1],'printed':[21.2,45.0]}}
paired=json.loads(Path('evidence/paired.json').read_bytes())
assert len(paired)==6 and all(len(v)==6 for v in paired.values())
for n,cells in paired.items():
    assert len({(v['cohort'],v['clean']) for v in cells})==6
    for cell in cells:
        assert cell['printed'] in lookup['C'+n]['verbatim']
        a,b=cell['discordant']
        exact=min(1,2*sum(math.comb(a+b,j) for j in range(min(a,b)+1))/2**(a+b))
        assert exact==cell['exact']
gold=json.loads(Path('evidence/gold.json').read_bytes())
assert gold['receipts']==2092 and gold['blank_sheets']['annotator_1_sheet.csv']==144
assert sum(gold['sources'].values())==1046 and len(gold['blank_sheets'])==6
assert sum(v for k,v in gold['sources'].items() if k.startswith('author_'))==705
assert json.loads(Path('evidence/amendment.json').read_bytes())==json.loads(Path('.work/supp/study/evidence/amendment-impact-v2.json').read_bytes())
legacy=json.loads(Path('evidence/render-legacy.json').read_bytes())
assert len(legacy)==31 and all(len(v)==2 and v[0]==v[1] and re.fullmatch('[a-f0-9]{64}',v[0]) for v in legacy.values())
secondary=json.loads(Path('evidence/secondary.json').read_bytes())
endpoints=json.loads(Path('.work/supp/study/tmlr_upgrade/study3c/result.json').read_bytes())['endpoints']
assert len(endpoints)==7
for name,endpoint in endpoints.items():
    expected=[endpoint['difference_pp'],*endpoint['paired_t95_pp'],endpoint['exact_block_signflip_p']]
    assert all(math.isclose(x,y,abs_tol=1e-11) for x,y in zip(secondary[name],expected,strict=True))
figures=json.loads(Path('evidence/figures.json').read_bytes())
bars=figures.pop('scigen_bars')
assert len(bars)==6 and len(figures)==5
for model,series in figures.items():
    assert set(series)=={'wave1','study3c','scigen'}
    for name,record in series.items():
        data=secondary[model][name]
        expected=[data['difference_pp'],*data['paired_bootstrap_95_pp']]
        assert record['archive']==expected
        assert all(abs(a-b)<.001 for a,b in zip(expected,record['pdf'],strict=True))
for i,bar in enumerate(bars):
    assert round(bar['pdf'],1 if i<3 else 3)==float(bar['printed'])
diagnostics=json.loads(Path('evidence/diagnostics.json').read_bytes())
assert diagnostics['pointers']==[262,5,41,165,4]
assert diagnostics['pilot']['blocks']==[50.0,62.5,25.0,62.5,62.5,37.5]
assert round(diagnostics['pilot']['power'],2)==91.73 and round(diagnostics['pilot']['rounded_sd_power'],2)==91.74
assert [round(x,2) for x in diagnostics['slot_intervals']['R0_placeholder']]==[2.5,-3.16,8.16]
assert diagnostics['strict_id_fr']['rejected']==505 and diagnostics['strict_id_fr']['correct']==1181
assert re.search(r'Ran 4 tests in [\d.]+s\s+OK\s+0',Path('evidence/ratings.log').read_text(encoding='utf8'))
assert json.loads(Path('evidence/extensions.json').read_bytes())['accepted_variants']=={'True':30,'False':60}
book=openpyxl.load_workbook('evidence/citations/citation_crosscheck.xlsx',read_only=True)
sheet=book['References']
assert sheet.max_row==95 and sheet.max_column==11
cx=json.loads(Path('evidence/citations/cx_gate.json').read_bytes())
assert cx['counts']=={'MATCH':0,'MINOR':0,'ESCALATE':94} and cx['b_blind'] is False
assert [(row[0],row[1],row[6]) for row in sheet.iter_rows(min_row=2,values_only=True)]==[
    (r['dedup_key'],r['key'],r['verdict']) for r in cx['entries']]
book.close()
refdir=Path('evidence/citations')
keys=re.findall(r'\\bibitem(?:\[.*?\])?\{([^}]+)\}',(refdir/'main.bbl').read_text(encoding='utf8'),re.S)
assert len(keys)==len(set(keys))==94 and set(keys)=={r['key'] for r in cx['entries']}
web=json.loads((refdir/'cx_B_web.json').read_bytes())
assert web['blind'] is False and sum(r['found'] for r in web['entries'])==77
contexts=json.loads((refdir/'contexts.json').read_bytes())
assert len(contexts)==60 and sum(bool(v.get('abstract')) for v in contexts.values())==49
assert h('evidence/inputs.json')=='31f3280202814f57959fb2b933cd2ae5ebdd6ca36d9c04b0128d0c0514b47fba'
inputs=json.loads(Path('evidence/inputs.json').read_bytes())
root=Path('../pilot/study/TMLR-submit-v7')
for key,digest in inputs['files'].items():
    source=(Path('.work')/key) if key.startswith('supp/') else root/key
    assert hashlib.sha256(source.read_bytes()).hexdigest()==digest,(key)
assert len(inputs['files'])==672 and not any(k.endswith('/') for k in inputs['files'])
assert not subprocess.check_output(['git','-C',str(root),'status','--short','--','.']).strip()
assert subprocess.check_output(['git','-C',str(root),'log','-1','--format=%H','--','.'],text=True).strip()==inputs['commit']
print('Expanded receipts passed for 672 hashes, 873 entries, 842 edges, 46 verifier rows, 36 paired cells and 94 citation flags.')
print('Five table differences retained. Whole-paper semantic coverage remains open.')
