#!/usr/bin/env bash
# اجرای داشبورد وب — لینوکس / مک
# اجرا: bash scripts/run_server.sh

set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if [[ ! -d venv ]]; then
  echo "venv پیدا نشد. اول bash scripts/install_local.sh را اجرا کنید." >&2
  exit 1
fi

echo ""
echo "سرور در حال اجرا..."
echo "در مرورگر باز کنید:"
echo "  http://localhost:8000"
echo ""
echo "توقف سرور: Ctrl+C"
echo ""

exec "$PROJECT_ROOT/venv/bin/python" scripts/run_server.py
