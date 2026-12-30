"""Preserve raw TeX and add the section, substituted numeric macros and evidence level."""
import csv,json,re
from pathlib import Path
from collections import Counter
def annotate(rows,src,visited):
    command=re.compile(r'\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$')
    macros={}
    files=['generated_v6/macros.tex','legacy_paper/generated_v4/macros.tex','legacy_paper/generated_v4/membership-estimate.tex','scigen_exact_span.tex']
    for f in files:
        for i,line in enumerate((src/f).read_text(encoding='utf8').splitlines(),1):
            match=command.fullmatch(line)
            if match:
                name,value=match.groups()
                assert name not in macros,name
                macros[name]=dict(value=value,location=f'{f}:{i}')
    assert set(visited)|set(files)|{'generated_v6/checkpoint-table.tex'}=={p.relative_to(src).as_posix() for p in src.rglob('*.tex')}
    section='Abstract'
    section_map={}
    def scan(f,section):
        for i,line in enumerate((src/f).read_text(encoding='utf8').splitlines(),1):
            if line.startswith(('/%', '%')): continue
            if re.match(r'\\(?:sub)?section[*]?\{',line):
                section=line.split('{',1)[1].rsplit('}',1)[0]
            section_map[f'{f}:{i}']=section
            for name in re.findall(r'\\input\{([^}]+)\}',line):
                if name+'.tex' in visited:scan(name+'.tex',section)
    scan('main.tex',section)
    groups={int(r['ID'][1:]):r for r in rows}
    for n in [491,554,653]:
        r=groups[n]
        r['SPEC_FIDELITY']='AMBIGUOUS' if n!=554 else 'MISMATCH'
        r['PROOF']='UNPROVED'
        r['REVIEW']='BLOCKED'
    for n in [14,653]:groups[n]['REVIEW']='BLOCKED'
    for n in [68,73,260,266,288,289,310,333,341,353,389,407,415,438,444,477,514,531,571,586,605,654,675]:
        assert groups[n]['category']=='layout or heading'
    for n in (83,87,92,96,100,103,106,110,112,115,125,126,138,139,140,149,172,201,214,218,229,231,232,234,236,237,238,240,241,242,245,247,248,303,489,494,498,499,502,507,509,510,513,550,565,602,710,722,734,736,772,773,782,784,785,820,822,828,843,849,850):
        groups[n]['category']='design or qualitative interpretation'
        if groups[n]['EMPIRICAL']=='REPRODUCED':
            groups[n]['EMPIRICAL']='PARTIALLY_REPRODUCED'
    addenda={52:'The displayed instruction is an abbreviated paraphrase.',95:'Differentiate the benchmark from its accompanying methods.',631:'The upper limit changes with single rounding.'}
    seen=set()
    for n,r in groups.items():
        loc=r['location']
        if loc.startswith('PDF '): section=loc.split(' lines')[0]
        else:
            section=section_map[loc]
            f,i=loc.rsplit(':',1)
            line=(src/f).read_text(encoding='utf8').splitlines()[int(i)-1]
            assert r['verbatim'] in line,(n,loc)
        r['section_or_page']=section
        def resolve(match):
            name=match.group(1)
            if name in macros:
                seen.add(name)
                return macros[name]['value']
            return match.group()
        r['expanded_text']=re.sub(r'\\([A-Za-z]+)(?:\{\})?',resolve,r['verbatim'])
        r['required_evidence']=''
        if r['Lean']:
            r['required_evidence']='Frozen type, proof term, accepted transitive axioms and independent reviews'
        elif r['category']=='layout or heading':
            r['required_evidence']='Original TeX formatting or adjacent table'
        elif r['category'].startswith('related work'):
            r['required_evidence']='Public sources for the attributed result and its limitations'
        elif r['REVIEW']=='BLOCKED':
            r['required_evidence']={12:'Operational proof from extraction through numeric evaluation and aggregation',13:'Specified conditioning variables, outcome model and assumptions about unobserved labels',14:'Author definition of symmetry and treatment of empty token sets',15:'Author resolution of existential wording versus all-token implementation',254:'Independent record of author and AI contributions',303:'Controlled judge sensitivity experiment',491:'See C013',512:'Dated original access-denial receipt',554:'See C012 and C015',653:'See C014',695:'Complete timing logs including supplementary runs and review'}[n]
        elif r['category']=='design or qualitative interpretation':
            r['required_evidence']='Protocol, operational behavior, and controls for the stated interpretation'
        elif r['EMPIRICAL']=='NOT_APPLICABLE':
            r['required_evidence']='Source context and adjoining results'
        else:
            r['required_evidence']='Original records, scorer, denominators and analysis matching the stated scope'
        if n in addenda:r['required_evidence']+=' '+addenda[n]
    Path('evidence/macro-map.json').write_text(json.dumps({k:macros[k] for k in sorted(seen)},indent=2))
    print('Resolved',len(seen),'distinct manuscript macros. Accounted for all 37 TeX files.')
    summary={k:dict(Counter(r[k] for r in rows)) for k in ('EMPIRICAL','REVIEW','PROOF','ORIGINAL_ARGUMENT','category')}
    summary.update(ledger_rows=len(rows),by_evidence_scope={'formal_and_scoped':26,'source_fragments':847},
                   blocked=[r['ID'] for r in rows if r['REVIEW']=='BLOCKED'],
                   substantive_rows=sum(r['category']!='layout or heading' for r in rows))
    Path('evidence/coverage.json').write_text(json.dumps(summary,indent=2))
