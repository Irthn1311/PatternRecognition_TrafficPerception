param(
    [ValidateRange(1024, 65535)][int]$ApiPort = 8043,
    [ValidateRange(1024, 65535)][int]$BridgePort = 8091,
    [ValidateRange(1024, 65535)][int]$PreviewPort = 4195,
    [ValidateRange(3, 10)][int]$StepHz = 6,
    [ValidateRange(2, 10)][int]$CaptureHz = 5,
    [string]$WorldPython,
    [string]$MlPython,
    [ValidateSet('fp32', 'fp32-lookup')][string]$ExecutionPolicy = 'fp32',
    [switch]$ReuseApi
)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$frontend = Join-Path $PSScriptRoot 'frontend'
if (-not $WorldPython) { $WorldPython = Join-Path $repo '.venv-world\Scripts\python.exe' }
if (-not $MlPython) { $MlPython = Join-Path $repo '.venv-ml\Scripts\python.exe' }
$WorldPython = (Resolve-Path -LiteralPath $WorldPython).Path
if (!$ReuseApi) { $MlPython = (Resolve-Path -LiteralPath $MlPython).Path }
$node = (Get-Command node -CommandType Application).Source
$ports = @($ApiPort, $BridgePort, $PreviewPort)
if (($ports | Sort-Object -Unique).Count -ne 3) { throw 'Choose three distinct ports.' }
if (!(Test-Path -LiteralPath (Join-Path $frontend 'dist\index.html') -PathType Leaf)) {
    throw 'Build the frontend in project2_ui/frontend with npm run build first.'
}
foreach ($port in $ports) {
    $inUse = [Net.NetworkInformation.IPGlobalProperties]::GetIPGlobalProperties().GetActiveTcpListeners() |
        Where-Object Port -eq $port
    if ($inUse -and !($ReuseApi -and $port -eq $ApiPort)) { throw "Port $port is already in use." }
    if ($ReuseApi -and $port -eq $ApiPort -and !$inUse) { throw "ReuseApi needs an existing API on port $ApiPort." }
}
$logs = Join-Path $repo ("runs\m4\launcher\" + [guid]::NewGuid().ToString('N'))
New-Item -Path $logs -ItemType Directory | Out-Null
$saved = @{}
$variables = @{
    TRAFFIC_PERCEPTION_PROFILE = 'm2f'
    TRAFFIC_M2_DEVICE = 'cuda'
    TRAFFIC_M2F_EXECUTION = $ExecutionPolicy
    TRAFFIC_API_ORIGIN = "http://127.0.0.1:$ApiPort"
    TRAFFIC_SIM_ORIGIN = "http://127.0.0.1:$BridgePort"
}
$owned = @()
function Wait-LocalService($Uri, $Process, [int]$TimeoutSeconds = 45) {
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSeconds)
    do {
        if ($Process -and $Process.HasExited) { throw "Service exited early. See $logs" }
        try { return Invoke-RestMethod -Uri $Uri -TimeoutSec 2 } catch { Start-Sleep -Milliseconds 300 }
    } while ([DateTime]::UtcNow -lt $deadline)
    throw "Service failed to respond at $Uri. See $logs"
}
Push-Location -LiteralPath $repo
try {
    foreach ($key in $variables.Keys) {
        $saved[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $variables[$key], 'Process')
    }
    if (!$ReuseApi) {
        $api = @{
            FilePath = $MlPython
            ArgumentList = @('-m','uvicorn','project1_api.app:app','--host','127.0.0.1','--port',"$ApiPort",'--workers','1')
            WorkingDirectory = $repo
            RedirectStandardOutput = (Join-Path $logs 'api.log')
            RedirectStandardError = (Join-Path $logs 'api.err.log')
        }
        $startedApi = Start-Process @api -WindowStyle Hidden -PassThru
        $owned += $startedApi
    }
    $registry = Wait-LocalService "http://127.0.0.1:$ApiPort/models" $startedApi
    $reportedPolicy = if ($registry.full_frame.execution) { $registry.full_frame.execution.policy } else { 'fp32' }
    if (!$registry.instance_id -or $registry.full_frame.status -ne 'ready' -or
        $registry.full_frame.device -ne 'cuda' -or $registry.full_frame.profile -ne 'm2f' -or
        $registry.full_frame.precision -ne 'FP32' -or $reportedPolicy -ne $ExecutionPolicy) {
        throw "The M4 launcher requires a ready M2-F CUDA API with policy $ExecutionPolicy. See $logs"
    }
    $studio = @{
        FilePath = $node
        ArgumentList = @('node_modules/vite/bin/vite.js','preview','--port',"$PreviewPort")
        WorkingDirectory = $frontend
        RedirectStandardOutput = (Join-Path $logs 'studio.log')
        RedirectStandardError = (Join-Path $logs 'studio.err.log')
    }
    $startedStudio = Start-Process @studio -WindowStyle Hidden -PassThru
    $owned += $startedStudio
    $null = Wait-LocalService "http://127.0.0.1:$PreviewPort/health" $startedStudio 20
    Write-Host "Simulation Lab http://127.0.0.1:$PreviewPort/#simulation"
    Write-Host "Logs $logs"
    $bridgeArgs = @('-m','project2_ui.simulator.m4_live','--api-port',"$ApiPort",'--port',"$BridgePort",
                    '--execution-policy',"$ExecutionPolicy",'--step-hz',"$StepHz",'--capture-hz',"$CaptureHz",'--receipt',(Join-Path $logs 'bridge_receipt.json'))
    & $WorldPython @bridgeArgs
    if ($LASTEXITCODE -ne 0) { throw "MetaDrive bridge exited with code $LASTEXITCODE." }
}
finally {
    foreach ($process in $owned) {
        if (!$process.HasExited) {
            # A Windows venv shim owns the actual Python child. Restrict cleanup to our process tree.
            taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
            $process.WaitForExit(5000) | Out-Null
        }
    }
    foreach ($key in $saved.Keys) { [Environment]::SetEnvironmentVariable($key, $saved[$key], 'Process') }
    Pop-Location
}
