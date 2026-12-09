param(
    [ValidateRange(1, 65535)][int]$ApiPort = 8000,
    [ValidateRange(1, 65535)][int]$Port = 5173,
    [switch]$Preview
)

$ErrorActionPreference = 'Stop'
$previous = $env:TRAFFIC_API_ORIGIN
Push-Location -LiteralPath $PSScriptRoot
try {
    $env:TRAFFIC_API_ORIGIN = "http://127.0.0.1:$ApiPort"
    $mode = if ($Preview) { 'preview' } else { 'dev' }
    & npm.cmd run $mode -- --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Vite exited with code $LASTEXITCODE." }
}
finally {
    $env:TRAFFIC_API_ORIGIN = $previous
    Pop-Location
}
