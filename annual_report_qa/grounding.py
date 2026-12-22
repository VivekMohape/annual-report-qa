"""Audits a model's reply against the source before anyone sees it.

The model never writes a quotation or a page number. It points at line numbers, and the excerpt and
page are looked up here, so a citation is either genuine or rejected. Each figure in the answer
must then appear in a cited line or be the result of arithmetic that this module recomputes.
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from .models import Chunk, Line

_MAX_CITED_LINES = 40
_NUMBER = re.compile(
    r"(?<![\w.])(?P<number>\d[\d,]*(?:\.\d+)?|\.\d+)(?P<percent>\s?%)?"
    r"(?:\s?(?P<scale>thousand|million|billion|trillion|lakh crore|lakhs?|lacs?"
    r"|crores?|mn|bn|cr)\b)?",
    re.IGNORECASE,
)
_SCALES = {
    "thousand": 1e3,
    "lakh": 1e5,
    "lac": 1e5,
    "million": 1e6,
    "mn": 1e6,
    "crore": 1e7,
    "cr": 1e7,
    "billion": 1e9,
    "bn": 1e9,
    "trillion": 1e12,
    "lakh crore": 1e12,
}
_REFERENCES = re.compile(
    r"\b(?:notes?|items?|parts?|pages?|sections?|levels?|tiers?|schedules?|forms?"
    r"|ind as|ifrs|ias|asc|asu)"
    r"\s+[\dA-Z]+(?:[.\-(]\w+\)?)*",
    re.IGNORECASE,
)
_DATES = re.compile(
    r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+)?(?:january|february|march|april|may|june|july|august"
    r"|september|october|november|december|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec)\.?"
    r"(?:\s+\d{1,2}(?:st|nd|rd|th)?)?(?:,?\s+\d{4})?\b"
    r"|\b(?:fy|cy)\s?'?\d{2,4}(?:\s?[-–/]\s?\d{2,4})?\b"
    r"|\b(?:19|20)\d{2}\s?[-–/]\s?(?:\d{2}|\d{4})\b"
    r"|\b(?:19|20)\d{2}\b(?![,.]\d)(?!\s?%)"
    r"|\bq[1-4]\b|\bh[12]\b",
    re.IGNORECASE,
)
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


@dataclass(frozen=True)
class Citation:
    chunk: Chunk
    lines: tuple[Line, ...]
    header: Line | None  # column header of the cited rows, for context

    @property
    def excerpt(self) -> str:
        shown = (self.header, *self.lines) if self.header else self.lines
        return "\n".join(line.text for line in shown)

    @property
    def scales(self) -> frozenset[float]:
        """Reporting scales ("in millions") declared around the cited lines."""
        captions = [line.text for line in self.chunk.lines if line.kind != "table_row"]
        return scales_in("\n".join([self.chunk.units or "", *captions]))


@dataclass(frozen=True)
class Calculation:
    description: str
    expression: str
    result: float


@dataclass(frozen=True)
class Figure:
    text: str
    value: float
    tolerance: float
    scale: float | None


@dataclass(frozen=True)
class SourceFigure:
    value: float
    scales: frozenset[float]  # scales the figure may be reported in; empty if undeclared


@dataclass(frozen=True)
class Audit:
    citations: tuple[Citation, ...]
    problems: tuple[str, ...]

    @property
    def passed(self) -> bool:
        return not self.problems


def audit_reply(
    answer: str,
    references: Iterable[tuple[str, int, int]],
    calculations: Iterable[Calculation],
    chunks: Mapping[str, Chunk],
    question: str,
) -> Audit:
    citations, problems = _resolve(references, chunks)
    if not citations and not problems:
        problems.append("The answer cites no lines.")

    source = [figure for citation in citations for figure in _source_figures(citation)]
    computed: list[float] = []
    for calculation in calculations:
        problem = _check_calculation(calculation, {figure.value for figure in source})
        if problem:
            problems.append(problem)
        else:
            computed.append(calculation.result)

    asked = {figure.value for figure in figures_in(question)}
    for figure in figures_in(answer):
        if figure.value in asked or _is_small_count(figure):
            continue
        if not _is_supported(figure, source, computed):
            problems.append(
                f'The figure "{figure.text}" is not in any cited line and is not a declared '
                "calculation result."
            )
    return Audit(tuple(citations), tuple(problems))


def _resolve(
    references: Iterable[tuple[str, int, int]], chunks: Mapping[str, Chunk]
) -> tuple[list[Citation], list[str]]:
    """Look up cited lines, merging references that overlap or touch within one excerpt."""
    cited: dict[str, set[int]] = {}
    problems = []
    for excerpt_id, first, last in references:
        chunk = chunks.get(excerpt_id)
        if chunk is None:
            problems.append(f"Citation to {excerpt_id!r}, which is not one of the excerpts.")
        elif not 1 <= first <= last <= len(chunk.lines):
            problems.append(f"{excerpt_id} has no lines {first} to {last}.")
        elif last - first >= _MAX_CITED_LINES:
            problems.append(f"The range {first} to {last} in {excerpt_id} is too broad to audit.")
        else:
            cited.setdefault(excerpt_id, set()).update(range(first - 1, last))

    citations = []
    for excerpt_id, positions in cited.items():
        chunk = chunks[excerpt_id]
        for run in _consecutive(sorted(positions)):
            lines = tuple(chunk.lines[position] for position in run)
            citations.append(Citation(chunk, lines, _header_above(chunk, run[0])))
    return citations, problems


def _consecutive(positions: list[int]) -> list[list[int]]:
    runs: list[list[int]] = []
    for position in positions:
        if runs and position == runs[-1][-1] + 1:
            runs[-1].append(position)
        else:
            runs.append([position])
    return runs


def _header_above(chunk: Chunk, position: int) -> Line | None:
    if chunk.lines[position].kind != "table_row":
        return None
    for line in reversed(chunk.lines[:position]):
        if line.kind == "table_header":
            return line
        if line.kind != "table_row":
            return None
    return None


def figures_in(text: str, keep_dates: bool = False) -> list[Figure]:
    """Numbers that make a factual claim, leaving out dates and references such as "Note 14"."""
    if not keep_dates:
        text = _DATES.sub(" ", _REFERENCES.sub(" ", text))
    figures = []
    for match in _NUMBER.finditer(text):
        digits = match["number"].replace(",", "")
        decimals = len(digits.partition(".")[2])
        scale_name = (match["scale"] or "").lower()
        scale = _SCALES.get(scale_name) or _SCALES.get(scale_name.rstrip("s"))
        figures.append(
            Figure(
                text=match.group().strip(),
                value=float(digits),
                tolerance=0.5 * 10**-decimals,
                scale=scale,
            )
        )
    return figures


def _is_small_count(figure: Figure) -> bool:
    """ "Three segments" may be written as "3 segments"; that is prose, not a reported amount."""
    is_plain = figure.text.isdigit()
    return is_plain and figure.value < 10


def scales_in(text: str) -> frozenset[float]:
    names = re.findall(
        r"\b(thousand|million|billion|trillion|lakh|lac|crore)s?\b", text, re.IGNORECASE
    )
    return frozenset(_SCALES[name.lower()] for name in names)


def _source_figures(citation: Citation) -> list[SourceFigure]:
    declared = citation.scales
    return [
        SourceFigure(figure.value, frozenset({figure.scale}) if figure.scale else declared)
        for figure in figures_in(citation.excerpt, keep_dates=True)
    ]


def _is_supported(figure: Figure, source: list[SourceFigure], computed: list[float]) -> bool:
    """True if the figure matches a source or computed value at the precision it is written with.

    A figure with a scale word may be a conversion, such as "31.9 billion" for 31,877 in a table
    in millions. The conversion is checked against the scale the report declares; only when it
    declares none are the common reporting scales all accepted.
    """
    margin = figure.tolerance * 1.0001

    def matches(value: float, scales: frozenset[float]) -> bool:
        if figure.scale is None:
            return abs(abs(value) - figure.value) <= margin
        candidates = scales or {1.0, *_SCALES.values()}
        return any(
            abs(abs(value) * scale / figure.scale - figure.value) <= margin for scale in candidates
        )

    context = frozenset(scale for item in source for scale in item.scales)
    return any(matches(item.value, item.scales) for item in source) or any(
        matches(value, context) or matches(value, frozenset({figure.scale or 1.0}))
        for value in computed
    )


def _check_calculation(calculation: Calculation, available: set[float]) -> str | None:
    try:
        value, operands = evaluate(calculation.expression)
    except ValueError as error:
        return f'Calculation "{calculation.expression}": {error}.'
    unsupported = [n for n in operands if n not in _CONSTANTS and n not in available]
    if unsupported:
        shown = ", ".join(f"{n:,.10g}" for n in unsupported)
        return f'Calculation "{calculation.expression}" uses {shown}, not found in a cited line.'
    # Accept rounding of the result, but only to a sensible precision.
    if abs(value - calculation.result) > max(0.051, abs(value) * 0.005):
        stated = f"{calculation.result:,}"
        return f'Calculation "{calculation.expression}" gives {value:,.4g}, not {stated}.'
    return None


# Averages over a few periods, percentages, basis points, days in a year and scale conversions.
_CONSTANTS = frozenset(
    {*map(float, range(1, 13)), 100.0, 360.0, 365.0, 366.0, 1000.0, 1e4, 1e5, 1e6, 1e7, 1e9}
)


def evaluate(expression: str) -> tuple[float, list[float]]:
    """Evaluate + - * / arithmetic without eval(). Returns the value and the numbers used."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", expression)
    if len(cleaned) > 500:
        raise ValueError("is too long")
    try:
        tree = ast.parse(cleaned.strip(), mode="eval")
    except (SyntaxError, RecursionError) as error:
        raise ValueError("is not valid arithmetic") from error
    operands: list[float] = []

    def visit(node: ast.expr) -> float:
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            operands.append(float(node.value))
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = visit(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
            left, right = visit(node.left), visit(node.right)
            try:
                return _OPERATORS[type(node.op)](left, right)
            except ZeroDivisionError as error:
                raise ValueError("divides by zero") from error
        raise ValueError("may contain only numbers and + - * / ( )")

    return visit(tree.body), operands
