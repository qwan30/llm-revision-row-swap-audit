$checkout = Join-Path $PSScriptRoot 'paper-orchestra'
$python = Join-Path $checkout '.venv/Scripts/python.exe'
$texBin = Join-Path $checkout '.venv/TinyTeX/bin/windows'

if (!(Test-Path -LiteralPath $python) -or !(Test-Path -LiteralPath (Join-Path $texBin 'pdflatex.exe')) -or !(Test-Path -LiteralPath (Join-Path $texBin 'bibtex.exe'))) {
    throw 'PaperOrchestra requires its Python environment and portable TinyTeX in paper-orchestra/.venv.'
}

$originalPath = $env:Path
$originalPythonUtf8 = $env:PYTHONUTF8
try {
    $env:Path = "$texBin;$originalPath"
    $env:PYTHONUTF8 = '1'
    & $python (Join-Path $checkout 'paper_writing_cli.py') @args
    $cliExitCode = $LASTEXITCODE
} finally {
    $env:Path = $originalPath
    $env:PYTHONUTF8 = $originalPythonUtf8
}
exit $cliExitCode
