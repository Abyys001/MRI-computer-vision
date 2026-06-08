#!/usr/bin/env bash
# نصب محلی پروژه بدون Docker — لینوکس / مک
# اجرا: bash scripts/install_local.sh

set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"
echo "پوشه پروژه: $PROJECT_ROOT"

get_python() {
    for cmd in python3 python py; do
        if command -v "$cmd" >/dev/null 2>&1; then
            echo "$cmd"
            return 0
        fi
    done
    return 1
}

venv_healthy() {
    local venv_python="$1"
    [[ -x "$venv_python" ]] || return 1
    "$venv_python" -c "import sys; sys.exit(0)" >/dev/null 2>&1 || return 1
    "$venv_python" -m pip --version >/dev/null 2>&1
}

PYTHON_CMD="$(get_python)" || {
    echo "Python نصب نیست. از https://www.python.org/downloads/ نصب کنید." >&2
    exit 1
}

VENV_PYTHON="$PROJECT_ROOT/venv/bin/python"

if [[ ! -d database/training ]]; then
    echo "هشدار: پوشه database/training پیدا نشد. دیتاست ACDC را در database/ قرار دهید." >&2
fi

if [[ -d venv ]] && ! venv_healthy "$VENV_PYTHON"; then
    echo "محیط مجازی قدیمی یا خراب است (معمولاً بعد از جابه‌جایی پوشه). در حال ساخت دوباره..."
    rm -rf venv
fi

if [[ ! -d venv ]]; then
    echo "ساخت محیط مجازی..."
    "$PYTHON_CMD" -m venv venv
fi

if ! venv_healthy "$VENV_PYTHON"; then
    echo "محیط مجازی ساخته شد ولی سالم نیست. نسخه Python را بررسی کنید." >&2
    exit 1
fi

echo "نصب کتابخانه‌ها (ممکن است چند دقیقه طول بکشد)..."
"$VENV_PYTHON" -m pip install --upgrade pip
"$VENV_PYTHON" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
"$VENV_PYTHON" -m pip install -r requirements.txt

echo ""
echo "نصب تمام شد."
echo ""
echo "مراحل بعدی:"
echo "  1. فعال‌سازی:  source venv/bin/activate"
echo "  2. دیتاست در database/training/ و database/testing/ است"
echo "  3. آموزش:  python -m src.train --config configs/config.yaml"
echo "  4. اجرای وب: bash scripts/run_server.sh"
echo "  5. مرورگر:  http://localhost:8000"
