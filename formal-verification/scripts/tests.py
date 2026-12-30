from pathlib import Path
import tempfile,subprocess,sys,zipfile
with tempfile.TemporaryDirectory(dir='.work') as tmp:
    with zipfile.ZipFile(next(Path('../pilot/study/TMLR-submit-v7/anonymous').glob('*.zip'))) as z:z.extractall(tmp)
    cmd=[sys.executable,'-X','utf8','-m','unittest','-v','test_package_release_v6','test_render_v6','test_sync_analysis_v6','test_mechanistic_v6','test_study3','test_verifier']
    result=subprocess.run(cmd,cwd=Path(tmp)/'study',capture_output=True)
    Path('evidence/tests.log').write_bytes(result.stdout+result.stderr+f'exit={result.returncode}'.encode())
    result.check_returncode()
