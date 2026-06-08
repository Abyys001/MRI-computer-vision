"""Generate Persian code presentation PDF (source code vs article mapping)."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pdf_utils import markdown_to_pdf

SOURCE_PATH = PROJECT_ROOT / "docs" / "ارائه-کد.md"
OUTPUT_PATH = PROJECT_ROOT / "ارائه-کد.pdf"


def build_pdf() -> None:
    if not SOURCE_PATH.exists():
        raise FileNotFoundError(f"Source markdown not found: {SOURCE_PATH}")
    markdown_to_pdf(SOURCE_PATH, OUTPUT_PATH)
    print("PDF saved successfully.")


if __name__ == "__main__":
    build_pdf()
