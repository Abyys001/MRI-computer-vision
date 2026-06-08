# Run web dashboard
# Usage: .\scripts\run_server.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$VenvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Error "venv not found. Run .\scripts\install_local.ps1 first."
}

Write-Host ""
Write-Host "Starting server..." -ForegroundColor Cyan
Write-Host "Open in browser:" -ForegroundColor Green
Write-Host "  http://localhost:8000" -ForegroundColor Yellow
Write-Host "  http://localhost:8000/presentation" -ForegroundColor Yellow
Write-Host ""
Write-Host "Stop server: Ctrl+C" -ForegroundColor DarkGray
Write-Host ""

& $VenvPython scripts\run_server.py
