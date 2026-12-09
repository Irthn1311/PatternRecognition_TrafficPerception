param(
    [ValidateSet('m2', 'm2r', 'm2h', 'm2f')][string]$Profile = 'm2f',
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda',
    [ValidateSet('fp32', 'fp32-lookup')][string]$ExecutionPolicy = 'fp32',
    [ValidateRange(1, 65535)][int]$Port = 8000,
    [string]$Python
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
if (-not $Python) { $Python = Join-Path $repo '.venv-ml\Scripts\python.exe' }
$vars = @('TRAFFIC_PERCEPTION_PROFILE', 'TRAFFIC_M2_DEVICE', 'TRAFFIC_M2F_EXECUTION')
$previous = @{}
foreach ($name in $vars) { $previous[$name] = [Environment]::GetEnvironmentVariable($name, 'Process') }
Push-Location -LiteralPath $repo
try {
    $env:TRAFFIC_PERCEPTION_PROFILE = $Profile
    $env:TRAFFIC_M2_DEVICE = $Device
    $env:TRAFFIC_M2F_EXECUTION = $ExecutionPolicy
    & $Python -m uvicorn project1_api.app:app --host 127.0.0.1 --port $Port --workers 1
    if ($LASTEXITCODE -ne 0) { throw "Uvicorn exited with code $LASTEXITCODE." }
}
finally {
    foreach ($name in $vars) { [Environment]::SetEnvironmentVariable($name, $previous[$name], 'Process') }
    Pop-Location
}
