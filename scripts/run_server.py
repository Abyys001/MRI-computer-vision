"""Run the web dashboard with safe reload settings for Windows."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import uvicorn  # noqa: E402


def main() -> None:
    uvicorn.run(
        "api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        reload_dirs=[
            str(PROJECT_ROOT / "api"),
            str(PROJECT_ROOT / "src"),
            str(PROJECT_ROOT / "configs"),
        ],
        reload_excludes=[
            "*.pdf",
            "outputs/*",
            "checkpoints/*",
            "database/*",
            "venv/*",
            "docs/*",
            "scripts/*",
            "tests/*",
        ],
        reload_delay=2.0,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
