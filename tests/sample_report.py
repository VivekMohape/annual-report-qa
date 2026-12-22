"""Builds a small fictional annual report with the layouts that break naive text extraction.

Run directly to write the PDF somewhere: python tests/sample_report.py sample.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

import pymupdf

WIDTH, HEIGHT = 595, 842
RIGHT_EDGES = (400, 540)

CONSOLIDATED_BALANCE_SHEET = [
    ("Assets", "", "", ""),
    ("Non-current assets", "", "", ""),
    ("Property, plant and equipment", "3", "4,215.60", "3,980.25"),
    ("Goodwill", "4", "812.00", "812.00"),
    ("Current assets", "", "", ""),
    ("Inventories", "7", "1,146.35", "1,020.10"),
    ("Trade receivables", "8", "986.40", "1,102.75"),
    ("Cash and cash equivalents", "9", "655.65", "-"),
    ("Total assets", "", "7,816.00", "6,915.10"),
]
STANDALONE_BALANCE_SHEET = [
    ("Property, plant and equipment", "3", "3,105.20", "2,990.00"),
    ("Trade receivables", "8", "701.15", "820.45"),
    ("Total assets", "", "5,204.90", "4,811.30"),
]
PROFIT_AND_LOSS = [
    ("Revenue from operations", "21", "9,440.80", "8,512.35"),
    ("Other income", "22", "112.45", "98.70"),
    ("Total income", "", "9,553.25", "8,611.05"),
    ("Finance costs", "26", "(210.30)", "(245.90)"),
    ("Profit for the year", "", "1,038.55", "902.40"),
    ("Earnings per share (Rs.) - basic", "31", "24.15", "20.98"),
]
SPLIT_TABLE = [
    ("Term loan A", "", "310.00", "360.00"),
    ("Term loan B", "", "95.50", "120.00"),
    ("Term loan C", "", "44.25", "60.75"),
    ("Working capital", "", "18.00", "22.40"),
]
LETTER = (
    "Dear shareholders, the year tested our supply chain and our people responded with care. We "
    "commissioned the Chakan plant in August, ahead of schedule, and moved two product lines into "
    "it without interrupting deliveries. Demand from commercial vehicle makers stayed firm. "
)


def build(path: Path) -> Path:
    document = pymupdf.open()
    _cover(_page(document, 1))
    _letter(_page(document, 2))
    _statement(_page(document, 3), "Consolidated Balance Sheet", CONSOLIDATED_BALANCE_SHEET)
    _statement(_page(document, 4), "Standalone Balance Sheet", STANDALONE_BALANCE_SHEET)
    title = "Consolidated Statement of Profit and Loss"
    _statement(_page(document, 5), title, PROFIT_AND_LOSS)
    _attendance(_page(document, 6))
    _sideways(_page(document, 7, furniture=False))
    _split_table_start(_page(document, 8))
    _rows(_page(document, 9), SPLIT_TABLE[2:], 60)
    document.save(path)
    return path


def _page(document: pymupdf.Document, number: int, furniture: bool = True) -> pymupdf.Page:
    page = document.new_page(width=WIDTH, height=HEIGHT)
    if furniture:
        page.insert_text((50, 30), "Meridian Components Limited Annual Report 2024-25", fontsize=8)
        page.insert_text((400, 30), "(Amounts in Rs. crore, unless stated otherwise)", fontsize=8)
        page.insert_text((290, 820), str(number + 110), fontsize=8)
    return page


def _right(page: pymupdf.Page, edge: float, y: float, text: str, font: str = "helv") -> None:
    width = pymupdf.get_text_length(text, fontname=font, fontsize=9)
    page.insert_text((edge - width, y), text, fontsize=9, fontname=font)


def _cover(page: pymupdf.Page) -> None:
    page.insert_text((50, 300), "Meridian Components Limited", fontsize=26, fontname="hebo")
    page.insert_text((50, 340), "A fictional company for software tests", fontsize=12)


def _letter(page: pymupdf.Page) -> None:
    page.insert_text((50, 70), "Letter to shareholders", fontsize=16, fontname="hebo")
    left = pymupdf.Rect(50, 90, 285, 500)
    right = pymupdf.Rect(310, 90, 545, 500)
    page.insert_textbox(left, "LEFTSTART " + LETTER * 2 + "LEFTEND", fontsize=10)
    page.insert_textbox(right, "RIGHTSTART " + LETTER * 2 + "RIGHTEND", fontsize=10)


def _statement(page: pymupdf.Page, title: str, rows: list[tuple[str, ...]]) -> None:
    page.insert_text((50, 70), title, fontsize=14, fontname="hebo")
    page.insert_text((50, 100), "Particulars", fontsize=9, fontname="hebo")
    _right(page, 300, 100, "Note", "hebo")
    for edge, year in zip(RIGHT_EDGES, ("2025", "2024"), strict=True):
        _right(page, edge, 100, "As at", "hebo")
        _right(page, edge, 112, f"March 31, {year}", "hebo")
    _rows(page, rows, 134)


def _rows(page: pymupdf.Page, rows: list[tuple[str, ...]], y: float) -> None:
    for label, note, current, previous in rows:
        page.insert_text((50, y), label, fontsize=9)
        if note:
            _right(page, 300, y, note)
        for edge, value in zip(RIGHT_EDGES, (current, previous), strict=True):
            if value:
                _right(page, edge, y, value)
        y += 16


def _attendance(page: pymupdf.Page) -> None:
    page.insert_text((50, 70), "Board meetings and attendance", fontsize=14, fontname="hebo")
    cells = [
        ("Director", "Committees", "Attended"),
        ("Asha Verma", "Audit; Nomination\nand Remuneration", "6 of 6"),
        ("Rohan Iyer", "Risk Management;\nStakeholders", "5 of 6"),
        ("Leela Nair", "Audit; Risk\nManagement", "4 of 6"),
    ]
    edges = (50, 200, 400, 545)
    for row, texts in enumerate(cells):
        top = 90 + row * 34
        for column, text in enumerate(texts):
            page.draw_rect(pymupdf.Rect(edges[column], top, edges[column + 1], top + 34))
            page.insert_text((edges[column] + 5, top + 14), text, fontsize=9)


def _sideways(page: pymupdf.Page) -> None:
    """A landscape table printed on a portrait page, reading upwards."""
    rows = [
        ("Segment revenue", "2025", "2024"),
        ("Powertrain", "5,120.40", "4,700.15"),
        ("Braking systems", "2,890.10", "2,610.20"),
        ("Aftermarket", "1,430.30", "1,202.00"),
    ]
    for number, (label, current, previous) in enumerate(rows):
        x = 120 + number * 18
        page.insert_text((x, 700), label, fontsize=9, rotate=90)
        for right_edge, value in ((350, current), (200, previous)):
            width = pymupdf.get_text_length(value, fontsize=9)
            page.insert_text((x, right_edge + width), value, fontsize=9, rotate=90)


def _split_table_start(page: pymupdf.Page) -> None:
    """The first half of a table that ends on the next page, where its headers are not repeated."""
    page.insert_text((50, 700), "Note 14. Borrowings by lender", fontsize=12, fontname="hebo")
    for edge, year in zip(RIGHT_EDGES, ("2025", "2024"), strict=True):
        _right(page, edge, 725, year, "hebo")
    _rows(page, SPLIT_TABLE[:2], 745)


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
