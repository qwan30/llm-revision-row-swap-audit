$ErrorActionPreference='Stop'
$env:PATH="$PWD/../tmp/review-v2/toolchain/TinyTeX/bin/windows;"+$env:PATH
$dest='.work/supp/study/deliverables_v6'
New-Item -ItemType Directory -Force $dest | Out-Null
Copy-Item ../pilot/study/TMLR-submit-v7/anonymous/* $dest
& ../paper-orchestra/.venv/Scripts/python.exe .work/supp/study/verify_replay_v6.py *> evidence/archive.log
$code=$LASTEXITCODE
Add-Content evidence/archive.log "exit=$code"
if ($code -eq 0) {Copy-Item "$dest/cleanroom_replay.json" evidence}
exit $code
