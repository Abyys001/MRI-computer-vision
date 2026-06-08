"""Generate Persian installation guide PDF from README content."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.pdf_utils import markdown_to_pdf

README_PATH = PROJECT_ROOT / "README.md"
OUTPUT_PATH = PROJECT_ROOT / "اموزش نصب.pdf"


def build_pdf() -> None:
    markdown_to_pdf(README_PATH, OUTPUT_PATH)
    print("PDF saved successfully.")


if __name__ == "__main__":
    build_pdf()
