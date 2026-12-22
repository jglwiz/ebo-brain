[CmdletBinding()]
param([int]$Port = 18588)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$pidFile = Join-Path $root 'local\runtime\brain-panel.pid'
$stopped = @()

if (Test-Path -LiteralPath $pidFile) {
    $rawPid = (Get-Content -Raw -LiteralPath $pidFile).Trim()
    if ($rawPid -match '^\d+$') {
        $p = Get-Process -Id ([int]$rawPid) -ErrorAction SilentlyContinue
        if ($p) {
            Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue
            $stopped += $p.Id
        }
    }
    Remove-Item -LiteralPath $pidFile -ErrorAction SilentlyContinue
}

$listeners = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
foreach ($l in $listeners) {
    $proc = Get-Process -Id $l.OwningProcess -ErrorAction SilentlyContinue
    if ($proc -and $proc.ProcessName -like 'python*') {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        $stopped += $proc.Id
    }
}

[ordered]@{
    ok = $true
    port = $Port
    stopped_pids = @($stopped | Select-Object -Unique)
} | ConvertTo-Json -Depth 3
