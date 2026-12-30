"""Resolve the exact submitted citation set, then export the non-blind evidence."""
from pathlib import Path
import json,sys,shutil,subprocess,tempfile,re
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
if not __debug__:raise RuntimeError
base=Path('evidence/citations')
def entries(p):return json.loads((base/(p+'.json')).read_bytes())['entries']
tex=Path('../tmp/review-v2/toolchain/TinyTeX/bin/windows').resolve()
with tempfile.TemporaryDirectory(dir='.work') as tmp:
    p=Path(tmp)/'src'
    shutil.copytree('../pilot/study/TMLR-submit-v7/source',p)
    for name,args in [('pdflatex',['-no-shell-escape','-interaction=nonstopmode','-halt-on-error','main.tex']),('bibtex',['main'])]:
        result=subprocess.run([str(tex/(name+'.exe')),*args],cwd=p,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (base/(name+'.log')).write_bytes(result.stdout)
        result.check_returncode()
    bbl=(p/'main.bbl').read_text(encoding='utf8')
    (base/'main.bbl').write_text(bbl,encoding='utf8')
keys=re.findall(r'\\bibitem(?:\[.*?\])?\{([^}]+)\}',bbl,flags=re.S)
A=entries('cx_A_ourbib')
assert len(keys)==len(set(keys))==94 and set(keys)=={r['key'] for r in A},len(keys)
B=entries('cx_B_web')
C=entries('cx_C_fielddiff')
gate=entries('cx_gate')
review=json.loads(Path('.work/supp/study/literature/v6/adjudication.json').read_bytes())['entries']
book=Workbook()
summary=book.active
summary.title='Summary'
sheet=book.create_sheet('References')
sheet.append(['#','BibKey','Link','Our BibTeX','Web BibTeX','B source','Verdict','Author check','Year','Detail','Fix'])
flags={'jiang2023mistral7b':'Name particles and order differ in BibTeX serialization. Same displayed author sequence.',
       'honovich2022true':'Doron Kukliansky in manuscript. ACL export spells Kukliansy. Retain paper spelling pending author check.',
       'cameron2015cluster':'A. Colin Cameron serialized as Colin Cameron, A. in Crossref. Apostrophe typography differs.',
       'wilcoxon1945':'Crossref supplies only the first page. The supplied range starts at that page.'}
for a,b,c,g,old in zip(A,B,C,gate,review,strict=True):
    assert a['dedup_key']==b['dedup_key']==c['dedup_key']==g['dedup_key']==old['id']
    assert a['key']==old['key'] and g['verdict']=='ESCALATE' and not g['blind']
    fields=c['fields']
    year,remote=fields.get('year',[None,None])
    detail=flags.get(a['key'],old.get('notes',''))
    if not b['found']:detail='No machine-readable record recovered. '+detail
    diffs=[k for k,v in fields.items() if v[0] and v[1] and v[0]!=v[1]]
    detail+=' Raw differences include '+', '.join(diffs) if diffs else ''
    sheet.append([a['dedup_key'],a['key'],fields.get('url',[None])[0],a['bibtex'],b['bibtex'],b['sources_tried'][0] if b['sources_tried'] else None,'ESCALATE',g['fields'].get('authors','Unresolved'),str(year)+' / '+str(remote or '—'),detail,'No change'])
    sheet.cell(sheet.max_row,7).fill=PatternFill('solid',fgColor='FFE1A6')
    for j in [3,6]:
        cell=sheet.cell(sheet.max_row,j)
        if cell.value and cell.value.startswith('https://'):cell.hyperlink=cell.value
summary.append(['Citation evidence','Scope'])
summary.append(['Rendered references',len(keys)])
summary.append(['Public metadata returned',sum(r['found'] for r in B)])
summary.append(['Review still required',len(keys)])
summary.append(['Blind review','No. The current check has access to both sources. All entries are flagged for review.'])
summary.append(['Original files','Unchanged. Differences in formatting or missing fields do not imply an incorrect citation.'])
summary.append(['Prior review','The archived adjudication matches the submitted bibliography digest. Its verdicts are separate from this run.'])
summary.append(['Manual checks','See APPENDIX_AUDIT.md for claim-level assessment.'])
for table,widths in [(sheet,[10,31,32,55,55,32,16,19,18,52,18]),(summary,[30,88])]:
    table.freeze_panes='C2' if table==sheet else 'A2'
    for i,w in enumerate(widths,1):table.column_dimensions[get_column_letter(i)].width=w
    for i,row in enumerate(table.rows,1):
        for cell in row:
            cell.alignment=Alignment(wrap_text=True,vertical='top')
            if i==1:
                cell.fill=PatternFill('solid',fgColor='173B52')
                cell.font=Font(color='FFFFFF',bold=True)
        table.row_dimensions[i].height=26 if i==1 else 100 if table==sheet else 42
sheet.auto_filter.ref=sheet.dimensions
dest=base/'citation_crosscheck.xlsx'
book.save(dest)
assert load_workbook(dest,read_only=True)['References'].max_row==95
print('94 rendered entries. All unblinded and flagged.')
