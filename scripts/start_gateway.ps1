$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python environment not found at $python. Create .venv and install requirements first."
}

$env:PYTHONUTF8 = "1"
Push-Location $projectRoot
try {
    & $python -m vision.gateway_server
    if ($LASTEXITCODE -ne 0) {
        throw "Gateway startup failed with exit code $LASTEXITCODE."
    }
}
finally {
    Pop-Location
}
