param(
    [ValidateSet("local", "global", "all")]
    [string]$Scope = "local",
    [string[]]$Targets = @(),
    [string]$PythonExe = ""
)

$ErrorActionPreference = 'Stop'
$BrainRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$SkillSrc = Join-Path $BrainRoot 'skill\SKILL.md'

if (-not (Test-Path -LiteralPath $SkillSrc)) {
    throw "Skill template missing: $SkillSrc"
}

if (-not $PythonExe) {
    $candidates = @()
    if ($env:EBO_BRAIN_PYTHON) { $candidates += $env:EBO_BRAIN_PYTHON }
    if ($env:VIRTUAL_ENV) {
        $candidates += (Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe')
        $candidates += (Join-Path $env:VIRTUAL_ENV 'python.exe')
    }
    if ($env:CONDA_PREFIX) {
        $candidates += (Join-Path $env:CONDA_PREFIX 'python.exe')
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }

    $existing = @()
    foreach ($c in ($candidates | Select-Object -Unique)) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            $existing += $c
        }
    }
    foreach ($c in $existing) {
        & $c -c "import cv2, numpy" 2>$null
        if ($LASTEXITCODE -eq 0) {
            $PythonExe = $c
            break
        }
    }
    if (-not $PythonExe -and $existing.Count -gt 0) {
        $PythonExe = $existing[0]
    }
}
if (-not $PythonExe -or -not (Test-Path -LiteralPath $PythonExe)) {
    throw "Python executable not found. Pass -PythonExe or set EBO_BRAIN_PYTHON."
}

# Resolve install targets by scope (strictly independent of ebo_body):
#   local  -> workspace .agents/skills/ebo_brain (fallback: <repo>/.agents/skills/ebo_brain)
#   global -> Codex (~/.codex/skills/ebo_brain + workspace codex/skills/ebo_brain if present)
#             + AGY CLI / T3 (~/.gemini/config/skills/ebo_brain)
#   all    -> both local and global
if ($Targets.Count -eq 0) {
    $resolved = @()
    $parentDir = Split-Path -Parent $BrainRoot
    if ($Scope -eq "local" -or $Scope -eq "all") {
        $parentAgents = Join-Path $parentDir '.agents\skills'
        if (Test-Path -LiteralPath $parentAgents -PathType Container) {
            $resolved += (Join-Path $parentAgents 'ebo_brain')
        } else {
            $resolved += (Join-Path $BrainRoot '.agents\skills\ebo_brain')
        }
    }
    if ($Scope -eq "global" -or $Scope -eq "all") {
        $resolved += (Join-Path $env:USERPROFILE '.codex\skills\ebo_brain')
        $parentCodex = Join-Path $parentDir 'codex\skills'
        if (Test-Path -LiteralPath $parentCodex -PathType Container) {
            $resolved += (Join-Path $parentCodex 'ebo_brain')
        }
        $resolved += (Join-Path $env:USERPROFILE '.gemini\config\skills\ebo_brain')
    }
    $Targets = $resolved | Select-Object -Unique
}

$launcherContent = @'
$ErrorActionPreference = 'Stop'
$cfgPath = Join-Path $PSScriptRoot 'brain.config.json'
if (-not (Test-Path -LiteralPath $cfgPath)) {
    throw "Missing ebo_brain config: $cfgPath"
}
$cfg = Get-Content -LiteralPath $cfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
$brainRoot = $cfg.brain_root
$pyExe = $cfg.python_exe
if (-not (Test-Path -LiteralPath $pyExe)) {
    throw "Configured python_exe not found: $pyExe"
}
$prevPythonPath = $env:PYTHONPATH
$env:PYTHONPATH = if ($prevPythonPath) { "$brainRoot;$prevPythonPath" } else { "$brainRoot" }
try {
    & $pyExe -m brain.cli @args
    exit $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $prevPythonPath
}
'@

$skillHash = (Get-FileHash -LiteralPath $SkillSrc -Algorithm SHA256).Hash
$utf8NoBom = New-Object System.Text.UTF8Encoding $false

foreach ($target in $Targets) {
    $binDir = Join-Path $target 'bin'
    New-Item -ItemType Directory -Force -Path $binDir | Out-Null

    $dstSkill = Join-Path $target 'SKILL.md'
    $dstLauncher = Join-Path $binDir 'ebo_brain.ps1'
    $dstCfg = Join-Path $binDir 'brain.config.json'

    Copy-Item -LiteralPath $SkillSrc -Destination $dstSkill -Force
    [System.IO.File]::WriteAllText($dstLauncher, $launcherContent + "`n", $utf8NoBom)

    $cfgJson = @{
        brain_root = $BrainRoot
        python_exe = $PythonExe
    } | ConvertTo-Json -Depth 2
    [System.IO.File]::WriteAllText($dstCfg, $cfgJson + "`n", $utf8NoBom)

    if ((Get-FileHash -LiteralPath $dstSkill -Algorithm SHA256).Hash -ne $skillHash) {
        throw "SHA-256 mismatch for installed SKILL.md: $dstSkill"
    }
    Write-Output "Installed and verified ebo_brain skill: $target"
}
