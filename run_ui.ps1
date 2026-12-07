$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
$env:PYTHONUNBUFFERED = "1"
$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path (Join-Path $PSScriptRoot "ui\dist\index.html"))) {
    Push-Location (Join-Path $PSScriptRoot "ui")
    npm install
    npm run build
    Pop-Location
}
$proc = Start-Process -FilePath $python -ArgumentList "-m","app.main","--port","8000" -PassThru -WindowStyle Hidden -RedirectStandardOutput (Join-Path $PSScriptRoot "logs\ui_server.out") -RedirectStandardError (Join-Path $PSScriptRoot "logs\ui_server.err")
$ready = $false
for ($i = 0; $i -lt 60; $i++) {
    Start-Sleep -Seconds 2
    $line = Get-Content (Join-Path $PSScriptRoot "logs\ui_server.out") -ErrorAction SilentlyContinue | Select-Object -Last 1
    if ($line -match "http://127\.0\.0\.1:(\d+)/") {
        $url = $Matches[0]
        try {
            $health = Invoke-WebRequest -Uri ($url + "api/health") -UseBasicParsing -TimeoutSec 5
            if ($health.StatusCode -eq 200) {
                Start-Process $url
                Write-Host "DINO-MAC Detector is open at $url (PID $($proc.Id))"
                $ready = $true
                break
            }
        } catch {
            continue
        }
    }
}
if (-not $ready) {
    Write-Error "The detector did not become ready. See logs\ui_server.err"
}
