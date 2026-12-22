import pytest

from annual_report_qa.chunking import build_chunks
from annual_report_qa.models import Line, Page, ReportIndex
from annual_report_qa.retrieval import Bm25Index, tokenize

BOX = (0.0, 0.0, 1.0, 1.0)


def page(lines, number=1):
    return Page(number, None, None, tuple(Line(text, kind, BOX) for kind, text in lines))


def test_long_table_is_never_split():
    rows = [
        ("table_row", f"Item number {i} with a long label | {i},000 | {i},500") for i in range(200)
    ]
    lines = [("text", "word " * 200), ("table_header", " | 2025 | 2024"), *rows, ("text", "after")]
    holding_rows = [chunk for chunk in build_chunks([page(lines)]) if chunk.has_table]
    assert len(holding_rows) == 1
    assert sum(line.kind == "table_row" for line in holding_rows[0].lines) == 200


def test_caption_travels_with_its_table():
    filler = [("text", "word " * 20)] * 13
    table = [("table_header", " | 2025"), *[("table_row", f"Row {i} | {i}") for i in range(30)]]
    chunks = build_chunks([page([*filler, ("heading", "Revenue by segment"), *table])])
    [holder] = [chunk for chunk in chunks if chunk.has_table]
    assert "Revenue by segment" in holder.text


def test_every_line_lands_in_exactly_one_chunk(pages):
    chunks = build_chunks(pages)
    for source in pages:
        chunked = [line for chunk in chunks if chunk.page == source.number for line in chunk.lines]
        assert chunked == list(source.lines)


def test_chunks_carry_section_page_and_units(report):
    chunk = next(c for c in report.chunks if "Trade receivables | 8 | 701.15" in c.text)
    assert chunk.section == "Standalone Balance Sheet"
    assert (chunk.page, chunk.printed_label) == (4, "114")
    assert "Rs. crore" in chunk.units


def test_section_carries_over_to_the_next_page():
    first = page([("heading", "Note 14. Borrowings"), ("text", "Opening text")], 1)
    second = page([("text", "Continued text")], 2)
    assert build_chunks([first, second])[1].section == "Note 14. Borrowings"


def test_statement_is_not_filed_under_the_previous_one():
    """Regression: the company name above a title used to hide the title from the section."""
    first = page([("heading", "Consolidated Balance Sheets"), ("table_row", "Cash | 1")], 1)
    second = page(
        [
            ("text", "Example Industries, Inc."),
            ("heading", "Consolidated Statements of Operations"),
            ("table_row", "Revenue | 9"),
            ("table_row", "Net income | 2"),
        ],
        2,
    )
    sections = [chunk.section for chunk in build_chunks([first, second])]
    assert sections == ["Consolidated Balance Sheets", "Consolidated Statements of Operations"]


def test_index_survives_serialisation(report):
    assert ReportIndex.from_dict(report.to_dict()) == report


@pytest.mark.parametrize(
    ("question", "expected_page"),
    [
        ("What was the consolidated revenue from operations?", 5),
        ("How many board meetings did Rohan Iyer attend?", 6),
        ("standalone total assets", 4),
        ("What is the EPS?", 5),
        ("When was the Chakan plant commissioned?", 2),
        ("What is the PAT?", 5),
    ],
)
def test_the_right_page_ranks_first(report, question, expected_page):
    assert Bm25Index(report.chunks).search([question], 3)[0].chunk.page == expected_page


def test_planned_queries_bridge_vocabulary(report):
    index = Bm25Index(report.chunks)
    question = "Where does the money mostly come from?"
    assert 7 not in {hit.chunk.page for hit in index.search([question], 3)}
    planned = [question, "segment revenue powertrain braking aftermarket"]
    assert 7 in {hit.chunk.page for hit in index.search(planned, 3)}


def test_ratio_question_retrieves_the_balance_sheet(report):
    hits = Bm25Index(report.chunks).search(["What is the current ratio?"], 3)
    assert 3 in {hit.chunk.page for hit in hits}


def test_unrelated_question_finds_nothing(report):
    assert Bm25Index(report.chunks).search(["zebra xylophone"], 5) == []


def test_plural_and_singular_match():
    assert tokenize("Inventories receivables") == tokenize("inventory receivable")
