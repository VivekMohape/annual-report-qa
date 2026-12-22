"""Column geometry that real filings contain and the sample report does not."""

from annual_report_qa.extraction.layout import Cell, Row, Word, reading_regions
from annual_report_qa.extraction.tables import _assign, _Column, find_tables


def word(text, x0, x1, row, height=10.0):
    top = 100 + row * 14
    box = (x0, top, x1, top + height)
    return Word(text, box, box)


def table_from(words):
    [region] = reading_regions(words)
    [table] = find_tables(region)
    return table


def body(table):
    return [cells for cells, _ in table.rows]


def test_one_wide_figure_does_not_fuse_two_columns():
    words = [
        *(word("Sales", 50, 80, 0), word("900", 300, 318, 0), word("800", 330, 348, 0)),
        *(word("Costs", 50, 80, 1), word("700", 300, 318, 1), word("600", 330, 348, 1)),
        *(word("Total", 50, 80, 2), word("1,234,567,890", 285, 334, 2), word("9", 344, 348, 2)),
    ]
    assert body(table_from(words)) == [
        ("Sales", "900", "800"),
        ("Costs", "700", "600"),
        ("Total", "1,234,567,890", "9"),
    ]


def test_two_figures_claiming_one_column_are_spread_apart():
    columns = [_Column(300, 310), _Column(350, 390)]
    row = Row(
        (
            Cell((word("Gamma", 50, 80, 0),)),
            Cell((word("12", 340, 352, 0),)),
            Cell((word("22", 360, 372, 0),)),
        )
    )
    assert _assign(row, columns) == ("Gamma", "12", "22")


def test_currency_sign_touching_the_previous_figure_starts_the_next_column():
    words = [
        *(word("Net", 50, 70, 0), word("$", 280, 285, 0), word("(6.9)", 300, 320, 0)),
        *(word("$", 321, 326, 0), word("73.5", 350, 370, 0)),
        *(word("Gross", 50, 75, 1), word("7.1", 304, 320, 1), word("80.0", 350, 370, 1)),
    ]
    assert body(table_from(words))[0] == ("Net", "$(6.9)", "$73.5")


def test_superscript_footnote_stays_with_its_figure():
    words = [
        *(word("Rate", 50, 70, 0), word("10.45", 300, 322, 0), word("%", 322, 328, 0)),
        *(word("(1)", 330, 338, 0, height=6.0), word("7.53", 380, 398, 0)),
        *(word("Yield", 50, 72, 1), word("3.10", 304, 322, 1), word("2.90", 380, 398, 1)),
    ]
    assert body(table_from(words))[0] == ("Rate", "10.45% (1)", "7.53")


def test_maturity_years_are_labels_not_figures():
    words = [
        *(word("2026", 50, 72, 0), word("295", 300, 318, 0)),
        *(word("2027", 50, 72, 1), word("310", 300, 318, 1)),
    ]
    assert body(table_from(words)) == [("2026", "295"), ("2027", "310")]


def test_unlabelled_total_closes_the_table():
    words = [
        *(word("Loans", 50, 80, 0), word("40", 300, 312, 0), word("30", 360, 372, 0)),
        *(word("Bonds", 50, 80, 1), word("60", 300, 312, 1), word("50", 360, 372, 1)),
        *(word("100", 294, 312, 2), word("80", 360, 372, 2)),
    ]
    assert body(table_from(words))[-1] == ("", "100", "80")
