"""Collect public citation context by identifier for the remaining comparison rows."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, json, re,requests,hashlib
from bs4 import BeautifulSoup
base=Path('evidence/citations')
with open('CLAIM_TRACEABILITY.csv',encoding='utf-8-sig') as f:
    ledger=list(csv.DictReader(f))
selected=[89,104,105,107,108,*range(267,277),486,487,525,526,527]
keys={key for row in ledger if int(row['ID'][1:]) in selected for group in re.findall(r'cite[pt][{]([^}]+)',row['verbatim']) for key in group.split(',')}
info=json.loads((base/'cx_C_fielddiff.json').read_bytes())['entries']
result=json.loads((base/'abstracts.json').read_bytes())
if (base/'contexts.json').exists(): result.update(json.loads((base/'contexts.json').read_bytes()))
def fetch(r):
    url=r['fields']['url'][0]
    record=dict(url=url)
    if not url.startswith(('https://aclanthology.org/','https://arxiv.org/abs/','https://proceedings.colm.cc/','https://www.preprints.org/','https://proceedings.mlr.press/','https://openreview.net/forum','https://proceedings.neurips.cc/','https://datasets-benchmarks-proceedings.neurips.cc/')):
        return r['key'],record
    url=url.replace('/file/','/hash/').replace('-Paper-','-Abstract-').replace('.pdf','.html')
    record['url']=url
    try:
        response=requests.get(url,timeout=(10,18))
        record['status']=response.status_code
        if response.ok:
            record['digest']=hashlib.sha256(response.content).hexdigest()
            doc=BeautifulSoup(response.content,'html.parser')
            el=doc.select_one('.acl-abstract,blockquote.abstract,div.abstract,#abstract')
            if el:record['abstract']=el.get_text(' ',strip=True)[:3600]
            else:
                tag=doc.select_one('meta[name=description],meta[property="og:description"]')
                if tag:record['description']=tag.get('content','')[:2600]
                for header in doc.select('h2,h3,h4,h5,strong,b'):
                    if header.get_text(strip=True).lower().strip(':')=='abstract':
                        para=header.find_next('p')
                        if para and len(para.get_text())>120: record['abstract']=para.get_text(' ',strip=True)[:3600]
                if 'openreview.net' in url:
                    for span in doc.select('.note-content-value, .note_content_value'):
                        if len(span.get_text())>330:
                            record['candidate_text']=span.get_text(' ',strip=True)[:3600]
                            break
    except requests.RequestException as err:record['error']=type(err).__name__
    return r['key'],record
with ThreadPoolExecutor(3) as pool:
    for k,r in pool.map(fetch,[r for r in info if r['key'] in keys and not result.get(r['key'],{}).get('abstract') and result.get(r['key'],{}).get('status')!=403]):
        result[k]=r
        (base/'contexts.json').write_text(json.dumps(result,indent=2))
assert keys<=result.keys()
print(len(keys),'context records requested,',sum('abstract' in result[k] for k in keys),'abstracts')

