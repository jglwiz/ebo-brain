[CmdletBinding()]
param(
    [string]$PythonExe = '',
    [int]$Port = 18588,
    [switch]$NoShortcut
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path

function Resolve-BrainPython {
    param([string]$Explicit)
    $candidates = @()
    if ($Explicit) { $candidates += $Explicit }
    if ($env:EBO_BRAIN_PYTHON) { $candidates += $env:EBO_BRAIN_PYTHON }
    if ($env:VIRTUAL_ENV) {
        $candidates += (Join-Path $env:VIRTUAL_ENV 'Scripts\python.exe')
        $candidates += (Join-Path $env:VIRTUAL_ENV 'python.exe')
    }
    if ($env:CONDA_PREFIX) {
        $candidates += (Join-Path $env:CONDA_PREFIX 'python.exe')
    }
    $pyCmd = Get-Command python -ErrorAction SilentlyContinue
    if ($pyCmd) { $candidates += $pyCmd.Source }

    foreach ($c in ($candidates | Select-Object -Unique)) {
        if ($c -and (Test-Path -LiteralPath $c)) {
            try {
                & $c -c "import cv2, numpy" 2>$null | Out-Null
                if ($LASTEXITCODE -eq 0) { return (Resolve-Path $c).Path }
            } catch {}
        }
    }
    throw "Could not find a Python interpreter with OpenCV and NumPy. Activate your venv/conda env, pass -PythonExe <path>, or set EBO_BRAIN_PYTHON."
}

$resolvedPy = Resolve-BrainPython -Explicit $PythonExe
$output = Join-Path $root 'local\bin\panel'
$program = Join-Path $output 'EboBrainPanel.exe'

dotnet publish (Join-Path $PSScriptRoot 'panel\EboBrainPanel.csproj') -c Release --no-self-contained -o $output --artifacts-path (Join-Path $root 'local\panel-build')
if ($LASTEXITCODE -ne 0) { throw 'EboBrainPanel build failed.' }

$cfgObj = [ordered]@{
    python_exe = $resolvedPy
    port = $Port
}
$cfgPath = Join-Path $output 'panel.config.json'
$cfgJson = $cfgObj | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText($cfgPath, $cfgJson, (New-Object System.Text.UTF8Encoding($false)))

$shortcutPath = ''
if (-not $NoShortcut) {
    $desktop = [Environment]::GetFolderPath('DesktopDirectory')
    $shortcutPath = Join-Path $desktop 'EBO Brain 遥控.lnk'
    $shell = New-Object -ComObject WScript.Shell
    $shortcut = $shell.CreateShortcut($shortcutPath)
    if ((Test-Path -LiteralPath $shortcutPath) -and $shortcut.TargetPath -ne $program) {
        throw "A desktop shortcut named 'EBO Brain 遥控.lnk' already points to another program: $($shortcut.TargetPath)"
    }
    $shortcut.TargetPath = $program
    $shortcut.WorkingDirectory = $root
    $shortcut.Arguments = ''
    $shortcut.IconLocation = "$program,0"
    $shortcut.Description = '打开 EBO Brain 空间感知遥控网页 (含右下角参考位置小地图)'
    $shortcut.Save()
}

[ordered]@{
    ok = $true
    program = $program
    config = $cfgPath
    python_exe = $resolvedPy
    port = $Port
    shortcut = $shortcutPath
} | ConvertTo-Json -Depth 4
