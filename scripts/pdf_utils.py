"""Shared utilities for generating Persian PDF documents."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import arabic_reshaper
from bidi.algorithm import get_display
from fpdf import FPDF

FONT_PATH = Path(r"C:\Windows\Fonts\tahoma.ttf")


def rtl(text: str) -> str:
    return get_display(arabic_reshaper.reshape(text))


def strip_markdown(line: str) -> str:
    line = re.sub(r"^#+\s*", "", line)
    line = re.sub(r"\*\*(.+?)\*\*", r"\1", line)
    line = re.sub(r"`(.+?)`", r"\1", line)
    line = re.sub(r"\[(.+?)\]\((.+?)\)", r"\1", line)
    return line.strip()


def heading_level(line: str) -> int:
    if line.startswith("#### "):
        return 4
    if line.startswith("### "):
        return 3
    if line.startswith("## "):
        return 2
    if line.startswith("# "):
        return 1
    return 0


def safe_chunks(text: str, width: int) -> list[str]:
    text = text.replace("\t", " ")
    if not text.strip():
        return []
    wrapped = textwrap.wrap(text, width=width, break_long_words=True, replace_whitespace=False)
    return wrapped or [text]


class PersianPDF(FPDF):
    def __init__(self) -> None:
        super().__init__(orientation="P", unit="mm", format="A4")
        if not FONT_PATH.exists():
            raise FileNotFoundError("Tahoma font not found for Persian PDF.")
        self.add_font("Tahoma", "", str(FONT_PATH))
        self.set_auto_page_break(auto=True, margin=15)
        self.set_margins(15, 15, 15)

    def content_width(self) -> float:
        return self.w - self.l_margin - self.r_margin

    def write_line(self, text: str, size: int = 10, use_rtl: bool = True) -> None:
        self.set_font("Tahoma", size=size)
        width = self.content_width()
        chunks = safe_chunks(text, 80 if size >= 13 else 90)
        for chunk in chunks:
            if self.get_y() > 280:
                self.add_page()
            display = rtl(chunk) if use_rtl and re.search(r"[\u0600-\u06FF]", chunk) else chunk
            display = display.replace("\u200c", " ")
            self.set_x(self.l_margin)
            self.multi_cell(width, 6, display, align="R")

    def write_code(self, lines: list[str]) -> None:
        self.set_font("Tahoma", size=7)
        width = self.content_width()
        self.set_fill_color(242, 242, 242)
        for line in lines:
            for chunk in safe_chunks(line or " ", 115):
                if self.get_y() > 280:
                    self.add_page()
                self.set_x(self.l_margin)
                self.multi_cell(width, 4.5, chunk, align="L", fill=True)
        self.ln(2)


def markdown_to_pdf(markdown_path: Path, output_path: Path) -> None:
    pdf = PersianPDF()
    pdf.add_page()

    lines = markdown_path.read_text(encoding="utf-8").splitlines()
    code_lines: list[str] = []
    in_code = False

    for raw in lines:
        line = raw.rstrip()

        if line.startswith("```"):
            if in_code:
                pdf.write_code(code_lines)
                code_lines = []
                in_code = False
            else:
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not line.strip():
            pdf.ln(2)
            continue

        if line.strip() == "---":
            pdf.ln(2)
            continue

        if line.startswith("|"):
            if set(line.replace("|", "").replace("-", "").strip()) == set():
                continue
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) >= 2:
                pdf.write_line(f"{cells[1]} — {cells[0]}", size=9)
            continue

        level = heading_level(line)
        clean = strip_markdown(line)
        has_fa = bool(re.search(r"[\u0600-\u06FF]", clean))

        if level == 1:
            pdf.ln(2)
            pdf.write_line(clean, size=15, use_rtl=True)
            pdf.ln(2)
        elif level == 2:
            pdf.ln(2)
            pdf.write_line(clean, size=12, use_rtl=True)
            pdf.ln(1)
        elif level == 3:
            pdf.write_line(clean, size=11, use_rtl=True)
        elif line.startswith(("- ", "* ")):
            pdf.write_line("• " + strip_markdown(line[2:]), size=10, use_rtl=True)
        elif re.match(r"^\d+\.\s", line):
            pdf.write_line(strip_markdown(line), size=10, use_rtl=True)
        else:
            pdf.write_line(clean, size=10, use_rtl=has_fa)

    pdf.output(str(output_path))
