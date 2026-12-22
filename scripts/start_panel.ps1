[CmdletBinding()]
param(
    [string]$BindHost = '127.0.0.1',
    [int]$Port = 18588,
    [string]$PythonExe = '',
    [switch]$NoLocalizer,
    [switch]$Foreground
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

$cfgPath = Join-Path $root 'local\bin\panel\panel.config.json'
if (-not $PythonExe -and (Test-Path -LiteralPath $cfgPath)) {
    try {
        $cfg = Get-Content -Raw -Encoding UTF8 $cfgPath | ConvertFrom-Json
        if ($cfg.python_exe -and (Test-Path -LiteralPath $cfg.python_exe)) {
            $PythonExe = [string]$cfg.python_exe
        }
    } catch {}
}
if (-not $PythonExe -and $env:EBO_BRAIN_PYTHON) { $PythonExe = $env:EBO_BRAIN_PYTHON }
if (-not $PythonExe) {
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pyCmd) { $PythonExe = $pyCmd.Source }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe)) {
    throw 'Python executable not found. Run scripts/install_panel.ps1 first or pass -PythonExe.'
}

$argList = @('-m', 'panel.server', '--host', $BindHost, '--port', "$Port")
if ($NoLocalizer) { $argList += '--no-localizer' }

if ($Foreground) {
    Push-Location $root
    try { & $PythonExe @argList } finally { Pop-Location }
    exit $LASTEXITCODE
}

$runtimeDir = Join-Path $root 'local\runtime'
New-Item -ItemType Directory -Force -Path $runtimeDir | Out-Null
$outLog = Join-Path $runtimeDir 'brain-panel.out.log'
$errLog = Join-Path $runtimeDir 'brain-panel.err.log'
$pidFile = Join-Path $runtimeDir 'brain-panel.pid'

$launcherCode = "import subprocess, sys; flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW; fout = open(sys.argv[1], 'wb'); ferr = open(sys.argv[2], 'wb'); p = subprocess.Popen(sys.argv[4:], cwd=sys.argv[3], stdin=subprocess.DEVNULL, stdout=fout, stderr=ferr, close_fds=True, creationflags=flags); print(p.pid)"

$spawnRaw = & $PythonExe -c $launcherCode $outLog $errLog $root $PythonExe @argList
if ($LASTEXITCODE -ne 0 -or -not $spawnRaw) {
    throw "Failed to launch EBO Brain panel server."
}
$spawnPid = [int](($spawnRaw | Select-Object -Last 1).Trim())
Set-Content -LiteralPath $pidFile -Value "$spawnPid" -Encoding ASCII

Start-Sleep -Milliseconds 900
$alive = Get-Process -Id $spawnPid -ErrorAction SilentlyContinue
if (-not $alive) {
    $errText = if (Test-Path -LiteralPath $errLog) { Get-Content -Raw -Encoding UTF8 $errLog } else { '' }
    throw "EBO Brain panel server exited early: $errText"
}

[ordered]@{
    ok = $true
    pid = $spawnPid
    url = "http://${BindHost}:${Port}/"
    stdout = $outLog
    stderr = $errLog
} | ConvertTo-Json -Depth 3
