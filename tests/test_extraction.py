import re
from collections import Counter

import pymupdf
import pytest

from annual_report_qa.extraction import ExtractionError, extract_pages, render_page
from annual_report_qa.extraction.layout import is_amount


def rows(page):
    return {
        cells[0]: cells[1:]
        for line in page.lines
        if line.kind == "table_row"
        for cells in [line.text.split(" | ")]
    }


def headers(page):
    return [line.text.split(" | ") for line in page.lines if line.kind == "table_header"]


def test_figures_stay_with_their_label_note_and_year(pages):
    balance_sheet = pages[2]
    assert headers(balance_sheet) == [
        ["Particulars", "Note", "As at March 31, 2025", "As at March 31, 2024"]
    ]
    assert rows(balance_sheet)["Trade receivables"] == ["8", "986.40", "1,102.75"]
    assert rows(balance_sheet)["Total assets"] == ["", "7,816.00", "6,915.10"]


def test_label_only_rows_do_not_hide_the_column_headers(pages):
    """ "Assets" and "Non-current assets" sit between the dates and the first figure."""
    assert rows(pages[2])["Assets"] == ["", "", ""]
    assert "March 31, 2025" in headers(pages[2])[0][2]


def test_two_column_prose_is_read_down_each_column(pages):
    text = " ".join(line.text for line in pages[1].lines)
    markers = ["LEFTSTART", "LEFTEND", "RIGHTSTART", "RIGHTEND"]
    positions = [text.index(marker) for marker in markers]
    assert positions == sorted(positions)


def test_wrapped_cells_in_a_ruled_grid_stay_in_their_cell(pages):
    assert rows(pages[5])["Asha Verma"] == ["Audit; Nomination and Remuneration", "6 of 6"]


def test_sideways_table(pages):
    assert headers(pages[6]) == [["Segment revenue", "2025", "2024"]]
    assert rows(pages[6])["Braking systems"] == ["2,890.10", "2,610.20"]


def test_table_continued_on_the_next_page_inherits_its_headers(pages):
    assert headers(pages[8]) == [["", "2025", "2024"]]
    assert rows(pages[8])["Term loan C"] == ["44.25", "60.75"]


def test_running_headers_are_dropped_but_their_units_are_kept(pages):
    for page in pages[1:6]:
        assert not any("Annual Report 2024-25" in line.text for line in page.lines)
        assert page.units.startswith("Amounts in Rs. crore")


def test_printed_page_numbers(pages):
    assert [page.printed_label for page in pages[1:6]] == ["112", "113", "114", "115", "116"]


def test_no_figure_is_lost_or_invented(report_path, pages):
    """Every number PyMuPDF sees in the body must come out exactly once."""
    number = re.compile(r"\d[\d,]*\.\d+")
    with pymupdf.open(report_path) as document:
        for source, page in zip(document, pages, strict=True):
            expected = Counter(number.findall(source.get_text()))
            assert Counter(number.findall("\n".join(line.text for line in page.lines))) == expected


@pytest.mark.parametrize(
    "text",
    ["1,234", "(1,234.5)", "$ 5,647", "₹12,34,567.89", "—", "-", "12.5%", "(94) %", "6.80 - 7.88"],
)
def test_amounts(text):
    assert is_amount(text)


@pytest.mark.parametrize("text", ["Note 14", "10-K", "2.1 Basis", "FY 2024", "Q1", "1,234 units"])
def test_not_amounts(text):
    assert not is_amount(text)


def test_scanned_pdf_is_refused_with_a_remedy(tmp_path):
    path = tmp_path / "scan.pdf"
    document = pymupdf.open()
    document.new_page()
    document.save(path)
    with pytest.raises(ExtractionError, match="OCR"):
        extract_pages(path)


def test_password_protected_pdf_is_refused(tmp_path):
    path = tmp_path / "locked.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((50, 50), "secret")
    document.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="a", owner_pw="b")
    with pytest.raises(ExtractionError, match="password"):
        extract_pages(path)


@pytest.mark.parametrize("name", ["missing.pdf", "broken.pdf"])
def test_unreadable_files(tmp_path, name):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.7 not really")
    with pytest.raises(ExtractionError):
        extract_pages(tmp_path / name)


def test_highlighting_changes_the_rendered_page_but_not_the_file(report_path, pages):
    before = report_path.read_bytes()
    plain = render_page(report_path, 3)
    marked = render_page(report_path, 3, [pages[2].lines[5].bbox])
    assert plain.startswith(b"\x89PNG") and plain != marked
    assert report_path.read_bytes() == before
