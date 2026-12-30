from pathlib import Path
import tempfile, shutil, subprocess,sys,json,hashlib
root=Path.cwd()
def lock():
    assert hashlib.sha256(Path('SPEC_LOCK.json').read_bytes()).hexdigest()=='f1751c2db46198daafa7faa88227e1ad784722a4f451d1626d9550eda902845d'
    for f,h in json.loads(Path('SPEC_LOCK.json').read_text())['files'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h
lock()
with tempfile.TemporaryDirectory(dir='.work') as d:
    tmp=Path(d)
    (tmp/'.work').mkdir()
    for f in [*json.loads(Path('SPEC_LOCK.json').read_text())['files'],'SPEC_LOCK.json','Solution/Claims.lean']:
        (tmp/f).parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(f,tmp/f)
    r=subprocess.run([sys.executable,'scripts/gate.py'],cwd=tmp,capture_output=True)
    Path('evidence/run.log').write_bytes(r.stdout+r.stderr)
    for f in (tmp/'evidence').glob('*.log'): shutil.copyfile(f,Path('evidence')/f.name)
    print((r.stdout+r.stderr).decode(errors='replace')[-800:])
    r.check_returncode()
lock()
