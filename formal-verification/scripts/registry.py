from pathlib import Path
import csv,re,json
src=Path('../pilot/study/TMLR-submit-v7/source')
rows=[]
def add(loc,quote,kind,conclusion,scope,dep='',proof='NOT_APPLICABLE',emp='NOT_TESTABLE',spec='NOT_REVIEWED',ev='',review='BLOCKED',decl='',priority='supporting'):
    cid=f'C{len(rows)+1:03}'
    rows.append(dict(ID=cid,location=loc,verbatim=quote,category=kind,conclusion=conclusion,definitions_assumptions_quantifiers=scope,dependencies=dep,importance=priority,Lean=decl,evidence=ev,SPEC_FIDELITY=spec,PROOF=proof,ORIGINAL_ARGUMENT='ALTERNATIVE_PROOF' if decl else 'NOT_CHECKED',EMPIRICAL=emp,REVIEW=review))
items=[
(4,'non-correct claims from 57/240','Wave 1 +43.75 pp and swaps +42.50 pp','30 paired blocks × four checkpoints × two slots per arm, omissions and ambiguity retained',''),
(4,'explicit stale assignments in 70 slots','Original minus replacement +15.42 pp','30 paired blocks, eight slots per arm per block, frozen parser',''),
(45,'The readings added two hits per arm','Reread +15.42 pp','Same 480 slots, two archived AI readings','C002 C008'),
(45,'68/240 versus 38/240','Joint adverse scenario +12.50 pp','All flagged original slots miss, replacement slots hit','C003'),
(4,'Donor values recurred on 53/240','Masked minus direct donor −19.58 pp derived, masked minus table-only target −0.42 pp on p5','Any numeric presence, 30 articles × 8 opportunities per arm',''),
(5,'76.56-point gap','Masked minus regenerated +76.56 pp pooled','256 background occurrences including repeats, 23 eligible articles',''),
(23,'0.9032','Printed threshold separates rational score bands','Every 8-bit vector and rational score under displayed bounds. Auxiliary implication only',''),
(45,'The difference remained','Equal increments cancel in count differences','Auxiliary identity for all integers, same denominator for application',''),
(5,'restored the original text in 30/30','Exact restoration','All 30 published planted examples, known spans and ordered cells',''),
(23,'algebraically equivalent to V4','Exact affine score extrema only','All admissible rational feature vectors. See mapping.txt and Table 26',''),
(1,'Direct lookup retrieves all 60','60 scoped matches, two-field key ambiguous','All 60 targets, dataset, test, nDCG@10, panel and method',''),
(23,'algebraically equivalent to V4','Full deployed claim equivalence remains open','Study 1 claims, nonempty candidate lists. Passage gate excluded','C007 C010'),
(22,'reweighting 66 unseen','MAR violation does not follow from reported selection alone','Eligibility given inspection status, conditioning set unspecified',''),
(41,'Symmetric row-token recall','Set symmetry fails, intended invariance unclear','Nonempty row tokens, sets swapped in counterexample',''),
(23,'any log-present number token','Existential reading conflicts with evaluator','Mixed present and absent decimal tokens, operational V0',''),
(48,'Archived incomplete hosted API probe','259 returns from 1260 planned','Seven configurations, 180 each. Missing calls remain unevaluated','')]
for n,(page,phrase,conclusion,scope,dep) in enumerate(items,1):
    lines=Path(f'evidence/p{page:02}.txt').read_text(encoding='utf8').splitlines()
    pos=next(i for i,s in enumerate(lines) if phrase in s)
    lean=n<=10 and n!=9
    kind='arithmetic' if n<=6 else 'algebra' if lean else 'empirical' if n in (9,11,16) else 'interpretation' if n==13 else 'algorithm'
    ev={7:'audit.log',8:'audit.log',10:'fit.log',11:'bridge.log',12:'bridge.log',13:'../counterexamples/findings.md',14:'../counterexamples/findings.md',15:'../reviews/cross_A.md',16:'archive.log'}.get(n,'replay.log')
    add(f'PDF p{page} lines {pos+1}–{pos+2}', ' '.join(lines[pos:pos+2]),kind,conclusion,scope,dep,
        'KERNEL_VERIFIED' if lean else 'UNPROVED' if n in (12,13,14,15) else 'NOT_APPLICABLE',
        'REPRODUCED' if n in (1,2,3,4,5,6,9,11) else 'PARTIALLY_REPRODUCED' if n in (12,16) else 'NOT_APPLICABLE',
        'VERIFIED' if lean or n==9 else 'MISMATCH' if n==15 else 'AMBIGUOUS' if n in (11,13,14) else 'NOT_REVIEWED',
        'evidence/'+ev+(' evidence/audit.log' if lean else ''),'OPEN',f'C{n:03}' if lean else '','primary' if n==1 else 'supporting')
for r in rows:
    if r['Lean']:
        r['REVIEW']='CLOSED'
        r['evidence']+=' reviews/final_review_A.md reviews/final_review_B.md'
    if r['ID']=='C001':r['evidence']+=' evidence/inference.log'
    if r['ID']=='C002':r['evidence']+=' evidence/lineage.log evidence/archive.log'
visited=set()
def collect(file,section):
    if file in visited:return
    visited.add(file)
    for i,line in enumerate((src/file).read_text(encoding='utf8').splitlines(),1):
        if file=='main.tex' and i<51:continue
        s=line.strip()
        for inc in re.findall(r'\\input\{([^}]+)\}',s):
            collect(inc+'.tex',section)
        if not s or s.startswith(('%','\\input','\\label','\\begin','\\end','\\centering','\\small','\\setlength','\\midrule','\\toprule','\\bottomrule','\\resizebox','\\includegraphics','\\tabmain','\\tabappendix','\\bibliography')):continue
        if re.match(r'\\(?:sub)?section',s):
            section=s
            continue
        if not re.search('[A-Za-z]{3}|[0-9]',s):continue
        for part in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9\\])',s):
            if len(part)<8:continue
            kind='table row' if '&' in part else 'caption' if 'caption{' in part else 'statistical' if re.search(r'interval|significan|Holm|CI\b|p[=<>]',part) else 'numerical' if re.search(r'\d/\d|\d\.\d',part) else 'prose'
            add(f'{file}:{i}',part,kind,part,section+' | retain original conditions and table headers. Pending semantic audit',ev='source only, requires claim-specific replay or argument')
collect('main.tex','Abstract')
extra=[
(4,21,25,'Wave 2 synthetic stale 114/240 errors, 10 donor matches','Same blocks, later wave, different stale scores','C001'),
(4,33,34,'39/120 vs 91/120 passages with errors','At least one non-correct claim per passage','C001'),
(4,35,36,'5/240 vs 134/240 donor matches','Extracted score equality, not proof of attribution','C001'),
(4,41,44,'3C rank and sign preserved, maximum distance gap 0.019','All 30 published comparisons, decimal score pairs',''),
(45,29,32,'149 vs 120 correct, AUROC .830 vs .591 and 112 vs 93 additional correct','TabFact, 200 tables, 48 previously probed, fixed cutoffs',''),
(34,0,0,'Unseen S1 weighted 1.17/4.54, S2C 2.56/5.26, S3 0/0.65 percent','V5 schema, released decisions and reference labels. FAR among flawed, FRR among clean',''),
(45,4,7,'480 agreed sets, seven differences, four stale flags changed','Published AI readings and parser only','C002'),
(4,33,33,'Wave 1 paired 95% interval [34.20,53.30]','Paired t over 30 blocks, 29 degrees of freedom','C001'),
(4,46,47,'Study 3C interval [6.78,24.06], exact p .00116','Two-sided inclusive sign flips, 30 block means','C002'),
(5,33,35,'Background presence +73.42 points equal article weight','23 eligible articles, checkpoint means, distinct from pooled occurrences','C006')]
for j,(page,start,end,result,scope,dep) in enumerate(extra):
    lines=Path(f'evidence/p{page:02}.txt').read_text(encoding='utf8').splitlines()
    if not start:start=lines.index('V5_schema: Schema gate')+1;end=start+5
    ev='reviews/reviewer_B_evidence/results.json'
    if j==3:ev='evidence/lineage.log'
    if j>=6:ev+=' evidence/replay.log evidence/archive.log'
    add(f'PDF p{page} lines {start}-{end}',' '.join(lines[start-1:end]),'statistical' if j>=7 else 'empirical',result,scope,dep,emp='REPRODUCED',ev=ev,review='OPEN')
extra_loc='legacy_paper/generated_v4/verifier-extension.tex'
extra_line=(src/extra_loc).read_text(encoding='utf8').splitlines()[9]
add(extra_loc+':10',extra_line,'table row','Flawed and clean denominators for three cohorts','S1 unseen, S2C and S3')
from link_checks import enrich
linked=enrich(rows)
from coverage_map import annotate
annotate(rows,src,visited)
for f in sorted(visited):
    assert (src/f).is_file()
for r in rows:
    for dep in r['dependencies'].split():assert dep in {x['ID'] for x in rows}
with open('CLAIM_TRACEABILITY.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
Path('dependencies.dot').write_text('digraph claims {\n'+''.join(r['ID']+';\n'+''.join(d+' -> '+r['ID']+';\n' for d in r['dependencies'].split()) for r in rows)+'}\n')
Path('CLAIM_REGISTRY.md').write_text(f"""# Verification ledger

C001–C016 and C863–C872 are individually scoped obligations. C017-C862 index {len(rows)-27} additional source fragments from {len(visited)} TeX files. See [full ledger](CLAIM_TRACEABILITY.csv) and [dependency graph](dependencies.dot). Source fragments include repetitions, captions, rows and compound claims. The CSV records evidence, section, scope, required evidence and expanded macro values for each row. C873 restores the denominator row that starts with a TeX rule. The table below indexes the first 162 row checks. For further verifier comparisons see [arena](evidence/arena.json) and [paired checks](evidence/paired.json). They are not a count of distinct scientific claims. Graph edges are established dependencies only. Missing edges outside the assessed subset are unknown.

|ID|Location|Scope|Declaration|Proof|Empirical|Review|Evidence|
|---|---|---|---|---|---|---|---|
"""+''.join('|'+ '|'.join(r[k] for k in ('ID','location','conclusion','Lean','PROOF','EMPIRICAL','REVIEW'))+'|'
    +' '.join(f'[{Path(path).stem}]({path})' for path in r['evidence'].split())+'|\n' for r in rows[:16]+rows[862:872]),encoding='utf8')
with Path('CLAIM_REGISTRY.md').open('a',encoding='utf8') as f:
    f.write('\n## Blocked entries\n\n|ID|Location|Additional evidence required|\n|---|---|---|\n')
    for r in rows:
        if r['REVIEW']=='BLOCKED':
            f.write(f"|{r['ID']}|{r['location']}|{r['required_evidence']}|\n")
    f.write('\n## Supplemental table checks\n\n|ID|Source|Replay|Evidence|\n|---|---|---|---|\n')
    for r in rows:
        if r['ID'] in linked:
            path=r['evidence'].split()[0]
            f.write(f"|{r['ID']}|{r['location']}|{r['EMPIRICAL']}|[values]({path})|\n")
print(len(rows),len(visited))

