<#
.SYNOPSIS
  Reproduce the whole DINO-MAC Lite (Fast) pipeline from a clean checkout (Windows 11, PowerShell).

.DESCRIPTION
  Creates .venv, installs the CUDA build of torch and requirements.txt, then runs every phase with its
  gate (a pytest selection or a built-in check), committing after each phase. It stops at the first
  failure: nothing is skipped silently. Per-phase logs go to logs/, stage timings to
  logs/stage_times.jsonl.

  Before the first run: `huggingface-cli login` (or `hf auth login`), accept the DINOv3 licence on the
  model pages, and put the dataset under Dataset/ (Dataset/{Train,Validation,Test}/{Real,Fake}).

.PARAMETER SkipInstall  Do not touch the venv or install packages.
.PARAMETER From         First step to run (see -List). Default: first.
.PARAMETER To           Last step to run. Default: last.
.PARAMETER CacheDir     Large-array cache (default: $env:DINOMAC_CACHE or C:/MSA2_cache).
.PARAMETER TorchIndex   PyTorch wheel index matching `nvidia-smi` (default: cu126).
.PARAMETER NoCommit     Do not run git commit after phases.
.PARAMETER List         Print the step names and exit.

.EXAMPLE
  .\run_all.ps1                       # everything
  .\run_all.ps1 -From probe -To tier0 # resume a part
#>
[CmdletBinding()]
param(
    [switch]$SkipInstall,
    [string]$From = "",
    [string]$To = "",
    [string]$CacheDir = "",
    [string]$TorchIndex = "https://download.pytorch.org/whl/cu126",
    [switch]$NoCommit,
    [switch]$List
)

$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

# Environment contract
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
if ($CacheDir) { $env:DINOMAC_CACHE = $CacheDir }
elseif (-not $env:DINOMAC_CACHE) { $env:DINOMAC_CACHE = "C:/MSA2_cache" }

$Py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

function Invoke-Native {
    param([Parameter(Mandatory)][string]$File, [string[]]$Arguments = @())
    Write-Host ">> $File $($Arguments -join ' ')" -ForegroundColor Cyan
    & $File @Arguments
    if ($LASTEXITCODE -ne 0) { throw "command failed with exit code ${LASTEXITCODE}: $File $($Arguments -join ' ')" }
}

function Invoke-Dinomac { param([string[]]$Arguments) Invoke-Native $Py (@("-m", "dinomac") + $Arguments) }
function Invoke-Gate    { param([string[]]$Tests)     Invoke-Native $Py (@("-m", "pytest", "-q") + $Tests) }

function Save-Phase {
    param([string]$Message)
    if ($NoCommit) { return }
    if (-not (Test-Path .git)) { Invoke-Native git @("init") }
    if (-not (git config user.email)) { $env:GIT_AUTHOR_NAME = "dinomac"; $env:GIT_COMMITTER_NAME = "dinomac"
                                        $env:GIT_AUTHOR_EMAIL = "dinomac@localhost"; $env:GIT_COMMITTER_EMAIL = "dinomac@localhost" }
    git add -A | Out-Null
    git diff --cached --quiet
    if ($LASTEXITCODE -ne 0) { Invoke-Native git @("commit", "-q", "-m", $Message) }
}

# Ordered steps. Each: name, scriptblock. A step succeeds only if every command and gate in it succeeds.
$Steps = [ordered]@{
    "install"      = {
        if ($SkipInstall) { Write-Host "install skipped"; return }
        if (-not (Test-Path $Py)) {
            if (Get-Command py -ErrorAction SilentlyContinue) { Invoke-Native py @("-3.12", "-m", "venv", ".venv") }
            else { Invoke-Native python @("-m", "venv", ".venv") }
        }
        Invoke-Native $Py @("-m", "pip", "install", "--upgrade", "pip")
        Invoke-Native $Py @("-m", "pip", "install", "torch", "--index-url", $TorchIndex)
        Invoke-Native $Py @("-m", "pip", "install", "-r", "requirements.txt")
    }
    "doctor"       = { Invoke-Dinomac @("doctor"); Invoke-Gate @("tests/test_env.py"); Save-Phase "P0 environment" }
    "audit"        = { Invoke-Dinomac @("audit", "--figures"); Invoke-Gate @("tests/test_data.py"); Save-Phase "P1 data audit" }
    "corruptions"  = { Invoke-Gate @("tests/test_corruptions.py"); Save-Phase "P2 corruptions" }
    "materialize"  = { Invoke-Dinomac @("materialize", "--figures"); Save-Phase "P3 materialize" }
    "model"        = { Invoke-Gate @("tests/test_model.py", "tests/test_losses.py"); Save-Phase "P4 model" }
    "probe"        = { Invoke-Dinomac @("probe", "--figures"); Save-Phase "P5 probe" }
    "tier0"        = {
        Invoke-Gate @("tests/test_metrics.py")
        Invoke-Dinomac @("extract"); Invoke-Dinomac @("tier0", "--figures"); Save-Phase "P6 tier 0"
    }
    "smoke"        = {
        Invoke-Gate @("tests/test_engine.py")
        Invoke-Dinomac @("train", "--exp", "f2_mac", "--smoke"); Invoke-Dinomac @("train", "--exp", "f1_cls", "--smoke")
        Save-Phase "P7 tier 1 smoke"
    }
    "train"        = {
        Invoke-Dinomac @("train", "--exp", "f2_mac", "--supervise", "--figures")
        Invoke-Dinomac @("train", "--exp", "f1_cls", "--supervise", "--figures")
        Save-Phase "P8 tier 1 full"
    }
    "evaluate"     = {
        Invoke-Dinomac @("evaluate", "--figures"); Invoke-Dinomac @("benchmark", "--figures"); Save-Phase "P9 final evaluation"
    }
    "report"       = { Invoke-Dinomac @("report"); Invoke-Gate @(); Save-Phase "P10 plots and report" }
}

if ($List) { $Steps.Keys; return }

$names = @($Steps.Keys)
$start = if ($From) { $names.IndexOf($From) } else { 0 }
$stop  = if ($To)   { $names.IndexOf($To) }   else { $names.Count - 1 }
if ($start -lt 0 -or $stop -lt 0) { throw "unknown step; valid: $($names -join ', ')" }

$t0 = Get-Date
for ($i = $start; $i -le $stop; $i++) {
    $name = $names[$i]
    Write-Host "`n=== step $($i + 1)/$($names.Count): $name ===" -ForegroundColor Green
    $s0 = Get-Date
    & $Steps[$name]
    Write-Host ("=== {0} done in {1:N1} min ===" -f $name, ((Get-Date) - $s0).TotalMinutes) -ForegroundColor Green
}
Write-Host ("`nall requested steps finished in {0:N1} min" -f ((Get-Date) - $t0).TotalMinutes) -ForegroundColor Green
