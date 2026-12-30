# TMLR v7 verification

Read [the audit report](FINAL_VERIFICATION_REPORT.md), [claim ledger](CLAIM_REGISTRY.md) and [proposed corrections](PAPER_CORRECTIONS.md). Run from D:/projects/research-paper/formal-verification in PowerShell. The commands use the existing local Python environment, project-local Lean 4.19.0 Windows distribution and the portable TinyTeX found under tmp/review-v2/toolchain. The Lean installation and extracted submission in .work are ignored. A fresh environment must restore the same Windows Lean distribution under .work/lean-4.19.0-windows and the pinned Python packages from the supplement README plus PyMuPDF 1.27.2.3. See evidence/lineage.log for measured versions.

~~~powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PATH="$PWD/.work/lean-4.19.0-windows/bin;"+$env:PATH
$py='../paper-orchestra/.venv/Scripts/python.exe'
foreach ($task in 'snapshot','lineage','fit','rebuild','replay','inference','bridge','tests','decisions','retrieval','study2','verifier_tables','prompts') {
    & $py "scripts/$task.py"
    if ($LASTEXITCODE -ne 0) { throw "$task failed" }
}
& $py scripts/replay.py > evidence/replay-repeat.log
if ($LASTEXITCODE -ne 0) { throw "replay failed" }
& $py scripts/study1_tables.py
$strictResult=$LASTEXITCODE
foreach ($check in 'ratings','postfreeze','extensions','overlap','secondary','figures','walkthrough','legacy','arena','paired','gold','amendment','diagnostics','decoding','provenance','citations','citation_report') {
    & $py "scripts/$check.py"
    if ($LASTEXITCODE -ne 0) { throw "$check failed" }
}
& $py scripts/registry.py
if ($LASTEXITCODE -ne 0) { throw 'registry failed' }
& $py reviews/reviewer_B_evidence/independent.py .work/supp/study > evidence/independent-repeat.json
if ($LASTEXITCODE -ne 0) { throw 'independent replay failed' }
./scripts/archive.ps1
if ($LASTEXITCODE -ne 0) { throw 'archive replay failed' }
& $py scripts/receipts.py
if ($LASTEXITCODE -ne 0) { throw 'receipt mismatch' }
if ($strictResult -ne 0) { throw 'Study 1 strict check failed. Inspect the four rounding differences in APPENDIX_AUDIT.md.' }
~~~

Use normal Python with assertions enabled. Run rebuild.py from this directory, not the gate directly on the read-only tree. It copies locked inputs to a temporary workspace for clean build and mutation tests. The actual commands are lake clean, lake build and lake env lean Audit.lean. Keep the original lock and hash pins. The archive replay uses the two released anonymous files, offline. The scripts regenerate derived outputs and logs in this directory. The console-only calculations can be redirected to new logs for comparison. Audit receipts are local evidence, not a signed external attestation.



The first 162 row checks and the later verifier checks have separate outputs. The strict Study 1 command reports four disagreements and exits 1. The arena check preserves the additional Table 24 discrepancy under direct_cp_differences. The [receipt checks](scripts/receipts.py) test whether that exact pattern of differences is recorded. They cannot override the strict failure. See [correction addendum](SUPPLEMENTAL_FINDINGS.md).

For a shorter offline check in this workspace, run the following from the audit directory with the extracted .work tree and archived evidence in place. The full run above also uses the supplied CSV to find source rows before regenerating it.

~~~powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PATH="$PWD/.work/lean-4.19.0-windows/bin;"+$env:PATH
$py='../paper-orchestra/.venv/Scripts/python.exe'
foreach ($task in 'rebuild','diagnostics','figures','registry','receipts') {
    & $py "scripts/$task.py"
    if ($LASTEXITCODE -ne 0) { throw "$task failed" }
}
~~~

The citation check uses the saved public metadata by default and the project citation-crosscheck gate. It requires openpyxl, requests and BeautifulSoup. The workbook script runs one TeX pass and BibTeX in a temporary copy solely for the reference key list. The authoritative 48-page comparison is the separate complete replay. The optional commands below refresh public metadata using public reference URLs only. Refreshed service responses may differ from the audit snapshot. Preserve the evidence directory before refreshing.

~~~powershell
& $py scripts/citations.py --online
& $py scripts/citations.py --retry
& $py scripts/abstracts.py
& $py scripts/contexts.py
& $py scripts/citation_report.py
~~~
