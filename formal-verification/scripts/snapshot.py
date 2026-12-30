from pathlib import Path
import hashlib, zipfile, fitz, subprocess, sys, json
root=Path('../pilot/study/TMLR-submit-v7')
digest=lambda b: hashlib.sha256(b).hexdigest()
files={p.relative_to(root).as_posix():digest(p.read_bytes()) for p in root.rglob('*') if p.is_file()}
for line in (root/'SHA256SUMS.txt').read_text().splitlines():
    sha,path=line.split()
    assert files[path]==sha
z=zipfile.ZipFile(next((root/'anonymous').glob('*.zip')))
for n in z.namelist():
    assert not Path(n).is_absolute() and '..' not in Path(n).parts
    files['supp/'+n]=digest(z.read(n))
snap=json.dumps(dict(commit=subprocess.check_output(['git','log','-1','--format=%H','--',str(root)],text=True).strip(),files=files),indent=2,sort_keys=True)
f=Path('evidence/inputs.json')
if f.exists(): assert f.read_text()==snap
else: f.write_text(snap)
z.extractall('.work/supp')
pdf=fitz.open(next((root/'anonymous').glob('*.pdf')))
for page in pdf:
    page.get_pixmap(matrix=fitz.Matrix(.6,.6))
    Path(f'evidence/p{page.number+1:02}.txt').write_text(page.get_text(),encoding='utf8')
print(len(pdf),len(z.namelist()),len(files),sys.version,fitz.VersionBind)
