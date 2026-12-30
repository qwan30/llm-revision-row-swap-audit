"""Compare legacy tables against a clean offline re-render."""
import hashlib, json, subprocess, sys, tempfile, zipfile
from pathlib import Path
if not __debug__: raise RuntimeError('Enable assertions')
results={}
with tempfile.TemporaryDirectory(dir='.work') as tmp:
    with zipfile.ZipFile(next(Path('../pilot/study/TMLR-submit-v7/anonymous').glob('*.zip'))) as z:
        z.extractall(tmp)
    study=Path(tmp)/'study'
    subprocess.run([sys.executable,'render_v4.py','--out','review-output'],cwd=study,check=True)
    for f in sorted((study/'paper/generated_v4').glob('*.tex')):
        g=study/'review-output'/f.name
        if g.exists():
            results[f.stem]=[hashlib.sha256(x.read_bytes()).hexdigest() for x in (f,g)]
            print(f.name,results[f.stem][0]==results[f.stem][1])
Path('evidence/render-legacy.json').write_text(json.dumps(results,indent=2))
