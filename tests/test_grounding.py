import pytest

from annual_report_qa.grounding import Calculation, audit_reply, evaluate, figures_in
from annual_report_qa.models import Chunk, Line

BOX = (0.0, 0.0, 1.0, 1.0)
CHUNK = Chunk(
    id="E1",
    page=76,
    printed_label="74",
    section="Consolidated Balance Sheets",
    units="In millions",
    lines=(
        Line("Consolidated Balance Sheets", "heading", BOX),
        Line("Assets | 2025 | 2024", "table_header", BOX),
        Line("Goodwill | 8,420 | 6,109", "table_row", BOX),
        Line("Other assets | 397 | 124", "table_row", BOX),
        Line("Total assets | 38,774 | 33,252", "table_row", BOX),
        Line("Net loss | (496) | (6,768)", "table_row", BOX),
    ),
)


def audit(answer, lines=((5, 5),), calculations=(), question="What are total assets?"):
    references = [("E1", first, last) for first, last in lines]
    return audit_reply(answer, references, calculations, {"E1": CHUNK}, question)


@pytest.mark.parametrize(
    "answer",
    [
        "Total assets were $38,774 million as of December 31, 2025.",
        "Total assets were $38.8 billion in FY2025, up from $33.3 billion.",
        "See Note 14 and Item 8. Total assets were 38,774.",
    ],
)
def test_supported_figures_pass(answer):
    assert audit(answer).passed


@pytest.mark.parametrize(
    "answer",
    [
        "Total assets were $39,774 million.",  # one digit wrong
        "Total assets were $38,774 million and goodwill was 8,420.",  # goodwill row not cited
        "Total assets were $38.8 million.",  # wrong scale for a table in millions
        "Total assets grew 16.6%.",  # computed without showing the calculation
    ],
)
def test_unsupported_figures_fail(answer):
    assert not audit(answer).passed


def test_excerpt_is_taken_from_the_report_with_its_column_header():
    [citation] = audit("Total assets were 38,774.").citations
    assert citation.excerpt == "Assets | 2025 | 2024\nTotal assets | 38,774 | 33,252"
    assert citation.chunk.page == 76


def test_overlapping_references_merge_into_one_excerpt():
    [citation] = audit("Total assets were 38,774.", lines=((3, 4), (4, 5))).citations
    assert [line.text.split(" | ")[0] for line in citation.lines] == [
        "Goodwill",
        "Other assets",
        "Total assets",
    ]


def test_negative_figures_match_their_magnitude():
    assert audit("The net loss was $496 million.", lines=((6, 6),)).passed


def test_declared_calculation_is_recomputed():
    growth = Calculation("Growth", "(38774 - 33252) / 33252 * 100", 16.6)
    assert audit("Total assets grew 16.6%.", calculations=[growth]).passed
    wrong = Calculation("Growth", "(38774 - 33252) / 33252 * 100", 18.2)
    assert not audit("Total assets grew 18.2%.", calculations=[wrong]).passed


def test_calculation_with_an_operand_from_nowhere_fails():
    invented = Calculation("Growth", "(38774 - 30000) / 30000 * 100", 29.2)
    assert not audit("Total assets grew 29.2%.", calculations=[invented]).passed


@pytest.mark.parametrize("reference", [("E9", 1, 1), ("E1", 0, 1), ("E1", 5, 99), ("E1", 3, 2)])
def test_citation_that_does_not_exist_fails(reference):
    assert not audit_reply("38,774", [reference], [], {"E1": CHUNK}, "?").passed


def test_answer_without_citations_fails():
    assert not audit("Assets rose.", lines=()).passed


def test_figures_ignore_dates_and_references():
    text = "On 31 March 2025 (FY2024-25, Q4), Note 14 shows Rs. 1,23,456.70 crore, or 12.5%."
    assert [figure.text for figure in figures_in(text)] == ["1,23,456.70 crore", "12.5%"]


@pytest.mark.parametrize(
    "expression", ["__import__('os')", "2 ** 99", "a + 1", "1 / 0", "", "(1", "True + 1", "[1][0]"]
)
def test_only_plain_arithmetic_is_evaluated(expression):
    with pytest.raises(ValueError):
        evaluate(expression)


def test_evaluate_handles_grouped_digits_and_signs():
    value, operands = evaluate("-(1,234.5 - 234.5) / 2")
    assert value == -500
    assert operands == [1234.5, 234.5, 2]
