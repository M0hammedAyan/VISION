$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $PSScriptRoot
$voiceDirectory = Join-Path $projectRoot "data\voices"
$voices = @("lessac", "ryan", "amy", "hfc_female", "hfc_male", "joe", "kristin")
$previousProgressPreference = $ProgressPreference
$ProgressPreference = "SilentlyContinue"

try {
    New-Item -ItemType Directory -Force -Path $voiceDirectory | Out-Null
    foreach ($voice in $voices) {
        $name = "en_US-$voice-medium"
        $baseUri = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/en/en_US/$voice/medium/$name"
        Invoke-WebRequest -Uri "$baseUri.onnx?download=true" `
            -OutFile (Join-Path $voiceDirectory "$name.onnx")
        Invoke-WebRequest -Uri "$baseUri.onnx.json?download=true" `
            -OutFile (Join-Path $voiceDirectory "$name.onnx.json")
        Write-Output "Downloaded $name"
    }
}
finally {
    $ProgressPreference = $previousProgressPreference
}
