"""Checks that extraction neither loses nor invents figures.

    python evaluation/figure_integrity.py report.pdf [more.pdf ...]

Counts every decimal or comma-grouped number PyMuPDF reports as a word on each page, and compares
that with the extracted lines. Differences are listed so that each can be explained: the expected
ones are running headers such as "Exhibit 31.1", and headers repeated onto a continuation page.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).parents[1]))

from annual_report_qa.extraction import extract_pages

_FIGURE = re.compile(r"\d[\d,]*\.\d+|\d{1,3}(?:,\d{2,3})+")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reports", type=Path, nargs="+")
    for path in parser.parse_args().reports:
        total = missing = added = 0
        pages = extract_pages(path)
        with pymupdf.open(path) as document:
            for source, page in zip(document, pages, strict=True):
                words = " ".join(word[4] for word in source.get_text("words"))
                expected = Counter(_FIGURE.findall(words))
                actual = Counter(_FIGURE.findall("\n".join(line.text for line in page.lines)))
                total += expected.total()
                missing += (expected - actual).total()
                added += (actual - expected).total()
                if expected != actual:
                    lost, extra = list(expected - actual), list(actual - expected)
                    print(f"  page {page.number}: missing {lost}, added {extra}")
        print(f"{path.name}: {total} figures, {missing} missing, {added} added")


if __name__ == "__main__":
    main()
