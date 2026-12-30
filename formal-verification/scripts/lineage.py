from pathlib import Path
from decimal import Decimal as D
import json,csv,sys,hashlib,platform,shutil,importlib.metadata as md
if not __debug__:raise RuntimeError
root=Path('.work/supp/study')
for pkg in ('numpy','scipy','scikit-learn','pymupdf','matplotlib','pyarrow'):
    print(pkg,md.version(pkg))
print(platform.platform(),sys.version)
for exe in ['lean','lake','comparator','bwrap']:
    print(exe,shutil.which(exe))
for f in ['lean','lake']:
    print(f,hashlib.sha256(Path(shutil.which(f)).read_bytes()).hexdigest())
groups=[]
for f in ['evidence/v5_prospective/lineage_v5.tsv','tmlr_upgrade/study3c/lineage.tsv','tmlr_upgrade/external_prose/lineage.tsv']:
    units={}
    for r in csv.DictReader((root/f).open(encoding='utf8'),delimiter='\t'):
        if r['usage_role']!='unit':continue
        key=r['source_group_id'].removeprefix('cqadupstack_').replace('::',':')
        pair=r['split'],r['block_id']
        assert units.setdefault(key,pair)==pair
    print(f,len(units),'units',len(set(units.values())),'split-blocks')
    groups.append(set(units))
print('Wave 1 / 3C common IDs',len(groups[0]&groups[1]))
assert not groups[0]&groups[1]
gaps=[]
for b in json.loads((root/'tmlr_upgrade/study3c/cases.json').read_bytes()):
    if b['split']!='sealed_heldout':continue
    t,a,c=[list(map(D,r['scores'])) for r in [b['rows'][b['target_slot']],b['rows'][b['replacement_slot']],b['replacement']]]
    assert (a[0]-a[1])*(c[0]-c[1])>0 and all((x-z)*(y-z)>0 for x,y,z in zip(a,c,t))
    gaps.append(abs(sum(abs(x-z)-abs(y-z) for x,y,z in zip(a,c,t)))/2)
print('3C distance gaps',len(gaps),max(gaps))
assert len(gaps)==30 and max(gaps)<=D('.019')
src=Path('../pilot/study/TMLR-submit-v7/source')
tex=list(src.rglob('*.tex'))
for p in tex:
    q=root/'paper_v6'/p.relative_to(src).as_posix().replace('legacy_paper/','../paper/')
    assert q.read_text(encoding='utf8').replace('../paper/','legacy_paper/')==p.read_text(encoding='utf8'),p
print('TeX matched after legacy path and newline normalization',len(tex))
