"""Re-run the released amendment comparison in isolation and compare all fields."""
import json, subprocess, sys, tempfile, zipfile
from pathlib import Path
if not __debug__: raise RuntimeError('Enable assertions')
with tempfile.TemporaryDirectory(dir='.work') as tmp:
    with zipfile.ZipFile(next(Path('../pilot/study/TMLR-submit-v7/anonymous').glob('*.zip'))) as z:
        z.extractall(tmp)
    study=Path(tmp)/'study'
    original=json.loads((study/'evidence/amendment-impact-v2.json').read_bytes())
    subprocess.run([sys.executable,'audit_amendment_impact.py','--out','audit-output.json'],cwd=study,check=True)
    rerun=json.loads((study/'audit-output.json').read_bytes())
    diff=[k for k in original.keys()|rerun.keys() if original.get(k)!=rerun.get(k)]
    print('Changed sections',diff)
    Path('evidence/amendment.json').write_text(json.dumps(rerun,indent=2))
    assert not diff and rerun==original
