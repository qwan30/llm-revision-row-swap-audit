"""Public metadata checks only. No manuscript text or private files leave the workspace."""
import hashlib,json,sys,subprocess,re,datetime
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
skill=Path('../.agents/skills/aris-citation-crosscheck/scripts')
sys.path.insert(0,str(skill.resolve()))
import cx_verify as cx
base=Path('evidence/citations')
base.mkdir(exist_ok=True)
bib=Path('../pilot/study/TMLR-submit-v7/source/references.bib')
existing=json.loads(Path('.work/supp/study/literature/v6/adjudication.json').read_bytes())
assert existing['reviewed_bib_sha256']==hashlib.sha256(bib.read_bytes()).hexdigest()
records=dict(cx.iter_bib_entries(bib.read_text(encoding='utf8')))
assert len(records)==len(existing['entries'])==94
A=[dict(key=r['key'],dedup_key=r['id'],bibtex=records[r['key']]) for r in existing['entries']]
def save(filename,data):
    (base/filename).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
def field(name,value):
    return ', '+name+'={'+value+'}' if value else ''
def fetch(r):
    local=cx.parse_bibtex(r['bibtex'])
    url=local.get('url','')
    host=urlparse(url).hostname
    result=dict(dedup_key=r['dedup_key'],found=False,source_url=None,bibtex=None,sources_tried=[],blind=False)
    if host=='aclanthology.org': url=url.rstrip('/')+'.bib'
    elif host=='arxiv.org': url=url.replace('/abs/','/bibtex/')
    elif host=='doi.org': url='https://api.crossref.org/works/'+url.split('doi.org/')[1]+'/transform/application/x-bibtex'
    elif host=='openreview.net': url='https://api2.openreview.net/notes?id='+url.split('id=')[1]
    elif host in ['proceedings.neurips.cc','datasets-benchmarks-proceedings.neurips.cc','proceedings.colm.cc']:
        url=url.replace('/file/','/hash/').replace('-Paper-','-Abstract-').replace('.pdf','.html')
    elif host in ['proceedings.mlr.press','jmlr.org','www.nist.gov','www.preprints.org','www.jstor.org','link.springer.com','github.com','quoradata.quora.com','trec.nist.gov']:pass
    else: return result
    result['sources_tried'].append(url)
    try:
        response=requests.get(url,timeout=(10,20))
        result['status']=response.status_code
        response.raise_for_status()
        result['source_url']=url
        result['retrieved_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
        result['sha256']=hashlib.sha256(response.content).hexdigest()
        if response.content.startswith(b'%PDF'):return result
        text=response.content.decode('utf8',errors='replace').strip()
        if host=='openreview.net':
            note=response.json()['notes'][0]['content']
            text=note.get('_bibtex',{}).get('value','')
            if not text:
                text='@misc{remote'+field('title',note['title']['value'])+field('author',' and '.join(note['authors']['value']))+'}'
        if not text.startswith('@'):
            soup=BeautifulSoup(text,'html.parser')
            tags=soup.select('meta[name^=citation_]')
            fields={}
            for tag in tags:
                fields.setdefault(tag['name'][9:],[]).append(tag.get('content',''))
            if 'title' not in fields: return result
            text='@misc{remote'+field('title',fields['title'][0])+field('author',' and '.join(fields.get('author',[])))+field('year',fields.get('publication_date',fields.get('date',['']))[0][:4])+field('doi',fields.get('doi',[''])[0])+'}'
        if cx.parse_bibtex(text).get('title'):
            result.update(bibtex=text,found=True)
    except (requests.RequestException,KeyError,IndexError,ValueError) as e:
        result['error']=type(e).__name__
    return result
save('cx_A_ourbib.json',dict(entries=A))
(base/'keymap.tsv').write_text(''.join(r['dedup_key']+chr(9)+r['key']+chr(10) for r in A))
if '--online' in sys.argv:
    with ThreadPoolExecutor(3) as executor:
        B=list(executor.map(fetch,A))
    save('cx_B_web.json',dict(blind=False,entries=B))
B=json.loads((base/'cx_B_web.json').read_bytes())['entries']
if '--retry' in sys.argv:
    todo=[i for i,r in enumerate(B) if not r['found'] and r.get('status') in [None,503]]
    with ThreadPoolExecutor(2) as executor:
        for i,r in zip(todo,executor.map(fetch,[A[i] for i in todo])):
            B[i]=r
    save('cx_B_web.json',dict(blind=False,entries=B))
C=[]
for a,b in zip(A,B,strict=True):
    assert a['dedup_key']==b['dedup_key']
    one=cx.parse_bibtex(a['bibtex'])
    two=cx.parse_bibtex(b['bibtex']) if b['found'] else {}
    C.append(dict(dedup_key=a['dedup_key'],key=a['key'],flags=[],fields={k:[one.get(k),two.get(k)] for k in sorted(one.keys()|two.keys())}))
save('cx_C_fielddiff.json',dict(entries=C))
cmd=[sys.executable,str(skill/'cx_verify.py')]
subprocess.run(cmd+['--build-manifest','--bib',str(bib),'--keymap',str(base/'keymap.tsv'),'--out-manifest',str(base/'cx_manifest.json')],check=True)
subprocess.run(cmd+['--a',str(base/'cx_A_ourbib.json'),'--b',str(base/'cx_B_web.json'),'--c',str(base/'cx_C_fielddiff.json'),'--expect','94','--expect-manifest',str(base/'cx_manifest.json'),'--json',str(base/'cx_gate.json')],check=True)
print('Public records with metadata',sum(b['found'] for b in B))

