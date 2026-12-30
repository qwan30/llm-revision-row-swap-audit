"""Manual review inputs from public ACL Anthology abstract pages."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from bs4 import BeautifulSoup
import requests, json, hashlib
base=Path('evidence/citations')
d=json.loads((base/'cx_C_fielddiff.json').read_bytes())['entries']
def capture(row):
    url=row['fields']['url'][0]
    item={'url':url}
    try:
        r=requests.get(url,timeout=(8,15))
        item['status']=r.status_code
        if r.ok:
            item['digest']=hashlib.sha256(r.content).hexdigest()
            doc=BeautifulSoup(r.content,'html.parser')
            abstract=doc.select_one('.acl-abstract')
            if abstract: item['abstract']=abstract.get_text(' ',strip=True)
    except requests.RequestException as err:
        item['error']=type(err).__name__
    return row['key'],item
keys=['bukkapatnam2026tabfaith','ho2026sciclaimeval','fan2026claimlocked','zou2026detect','yang2026carelessly','ho2025scitabalign','aly2024tabver']
with ThreadPoolExecutor(2) as ex:
    records=dict(ex.map(capture,[r for r in d if r['key'] in keys]))
print([(k,len(v.get('abstract',''))) for k,v in records.items()])
(base/'abstracts.json').write_text(json.dumps(records,indent=2))

