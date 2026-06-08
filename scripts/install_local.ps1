# نصب محلی پروژه بدون Docker — روی هر مسیر و سیستم
# اجرا: .\scripts\install_local.ps1

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot

Set-Location $ProjectRoot
Write-Host "پوشه پروژه: $ProjectRoot" -ForegroundColor Cyan

function Get-PythonCommand {
    $candidates = @("python", "py", "python3")
    foreach ($name in $candidates) {
        if (Get-Command $name -ErrorAction SilentlyContinue) {
            return $name
        }
    }
    return $null
}

function Test-VenvHealthy {
    param([string]$VenvPython)
    if (-not (Test-Path $VenvPython)) {
        return $false
    }
    & $VenvPython -c "import sys; sys.exit(0)" 2>$null
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    & $VenvPython -m pip --version 2>$null
    return $LASTEXITCODE -eq 0
}

$PythonCmd = Get-PythonCommand
if (-not $PythonCmd) {
    Write-Error "Python نصب نیست. از https://www.python.org/downloads/ نصب کنید."
}

$VenvPython = Join-Path $ProjectRoot "venv\Scripts\python.exe"

if (-not (Test-Path "database\training")) {
    Write-Warning "پوشه database\training پیدا نشد. دیتاست ACDC را در database/ قرار دهید."
}

if ((Test-Path "venv") -and -not (Test-VenvHealthy $VenvPython)) {
    Write-Host "محیط مجازی قدیمی یا خراب است (معمولاً بعد از جابه‌جایی پوشه). در حال ساخت دوباره..." -ForegroundColor Yellow
    Remove-Item -Recurse -Force "venv"
}

if (-not (Test-Path "venv")) {
    Write-Host "ساخت محیط مجازی..." -ForegroundColor Yellow
    & $PythonCmd -m venv venv
    if ($LASTEXITCODE -ne 0) {
        Write-Error "ساخت venv ناموفق بود."
    }
}

if (-not (Test-VenvHealthy $VenvPython)) {
    Write-Error "محیط مجازی ساخته شد ولی سالم نیست. نسخه Python را بررسی کنید."
}

Write-Host "نصب کتابخانه‌ها (ممکن است چند دقیقه طول بکشد)..." -ForegroundColor Yellow
& $VenvPython -m pip install --upgrade pip

$PyVersion = & $VenvPython -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
if ($PyVersion -match '^3\.(11|12)$') {
    Write-Host "تلاش برای نصب PyTorch + DirectML (GPUهای AMD/Intel روی ویندوز)..." -ForegroundColor Yellow
    & $VenvPython -m pip install torch-directml
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "DirectML نصب نشد؛ نسخه CPU نصب می‌شود."
        & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
    }
} else {
    Write-Host "Python $PyVersion: نصب PyTorch CPU (برای GPU AMD از Python 3.11 یا 3.12 استفاده کنید)" -ForegroundColor Yellow
    & $VenvPython -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
}
& $VenvPython -m pip install -r requirements.txt

Write-Host ""
Write-Host "نصب تمام شد." -ForegroundColor Green
Write-Host ""
Write-Host "مراحل بعدی:" -ForegroundColor Cyan
Write-Host "  1. فعال‌سازی:  .\venv\Scripts\Activate.ps1"
Write-Host "  2. دیتاست در database/training/ و database/testing/ است"
Write-Host "  3. آموزش:  python -m src.train --config configs/config.yaml"
Write-Host "  4. اجرای وب:  .\scripts\run_server.ps1"
Write-Host "     (یا:       python scripts/run_server.py)"
Write-Host "  5. مرورگر:    http://localhost:8000"
Write-Host "     ارائه:     http://localhost:8000/presentation"
Write-Host "  6. فایل نمونه: sample_mri.nii.gz (در پوشه پروژه)"
