# Start NEON Astro Console with the first Python that can import numpy, scipy and astropy.
# Override the search with:  $env:NEON_PYTHON = "C:\path\to\python.exe"
$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$env:PYTHONPATH = Join-Path $projectRoot "src"

function Test-NeonPython([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate -PathType Leaf)) { return $false }
    try {
        & $Candidate -c "import numpy, scipy, astropy" *> $null
        return $LASTEXITCODE -eq 0
    } catch {
        return $false
    }
}

$candidates = @()
if ($env:NEON_PYTHON) { $candidates += $env:NEON_PYTHON }
$candidates += "D:\Code\Anaconda3\python.exe"
if ($env:CONDA_PREFIX) { $candidates += (Join-Path $env:CONDA_PREFIX "python.exe") }
foreach ($base in @("$env:USERPROFILE\anaconda3", "$env:USERPROFILE\miniconda3", "$env:LOCALAPPDATA\anaconda3",
                    "$env:LOCALAPPDATA\miniconda3", "$env:ProgramData\anaconda3", "$env:ProgramData\miniconda3")) {
    $candidates += (Join-Path $base "envs\neon-astro\python.exe")
    $candidates += (Join-Path $base "python.exe")
}
$pyLauncher = Get-Command py -ErrorAction SilentlyContinue
if ($pyLauncher) {
    try { $candidates += (& $pyLauncher.Source -3 -c "import sys; print(sys.executable)" 2> $null) } catch { }
}
$candidates += @(Get-Command python -All -ErrorAction SilentlyContinue | ForEach-Object { $_.Source })

$python = $null
foreach ($candidate in $candidates) {
    if (Test-NeonPython $candidate) { $python = $candidate; break }
}

if (-not $python) {
    Write-Host ""
    Write-Host "NEON Astro Console could not find a Python with numpy, scipy and astropy installed." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "Fix it one of these ways, then run this script again:"
    Write-Host "  1. Conda (recommended):  conda env create -f `"$projectRoot\environment.yml`""
    Write-Host "                           conda activate neon-astro"
    Write-Host "  2. Existing Python:      py -3 -m pip install -r `"$projectRoot\requirements.txt`""
    Write-Host "  3. Point at a Python that already has them:"
    Write-Host "                           `$env:NEON_PYTHON = 'C:\path\to\python.exe'"
    Write-Host ""
    exit 1
}

Write-Host "Using Python: $python"
& $python -m neon_photometry serve @args
exit $LASTEXITCODE
