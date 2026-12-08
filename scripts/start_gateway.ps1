$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$python = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "Python environment not found at $python. Create .venv and install requirements first."
}

$env:PYTHONUTF8 = "1"
$gatewayExitCode = 0
Push-Location $projectRoot
try {
    & $python -m vision.gateway_server
    $gatewayExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}

if ($gatewayExitCode -ne 0) {
    Write-Host "Gateway startup failed with exit code $gatewayExitCode." -ForegroundColor Red
    exit $gatewayExitCode
}
