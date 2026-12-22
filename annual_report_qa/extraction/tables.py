"""Finds financial tables in visual rows and binds each figure to its label and column header.

PyMuPDF's find_tables() is used only where a page draws a real grid (see document.py). Most
financial statements are borderless; on those it duplicates figures across neighbouring cells and
detaches currency symbols, and it costs about a second per page.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from statistics import median

from ..models import BBox
from .layout import Cell, Row, union

_DATE = re.compile(
    r"^(?:as (?:at|of|on)|(?:year|quarter|period|(?:three|six|nine|twelve) months)s? ended|fy)?\s*"
    r"(?:\d{1,2}(?:st|nd|rd|th)?[\s.-])?\s*(?:[a-z]{3,9}\.?|\d{1,2})?[\s.,-]*(?:\d{1,2}(?:st|nd|rd|th)?,?)?"
    r"\s*(?:19|20)\d{2}(?:\s?[-–/]\s?\d{2,4})?\s*(?:\(\w+\)|\*)?$",
    re.IGNORECASE,
)
_YEAR = re.compile(r"^(?:FY\s?)?(?:19|20)\d{2}(?:\s?[-–/]\s?\d{2,4})?\*?$")
_PERIOD = re.compile(r"\b(?:ended|ending|as (?:at|of|on))\b", re.IGNORECASE)
_DOT_LEADER = re.compile(r"\s*(?:\.\s?){4,}$")
_MAX_LABEL_ROWS_BETWEEN = 4
_MAX_HEADER_ROWS = 8
_MAX_STUB_ROWS = 4
_MAX_HEADER_GAP = 32  # points
_PROSE_WORDS = 14
_CONTINUES = re.compile(
    r"(?:,|\b(?:and|or|of|to|the|for|in|by|from|on|net|with|a))$", re.IGNORECASE
)


@dataclass(frozen=True)
class Table:
    first_row: int
    last_row: int  # inclusive index into the region's rows
    header: tuple[str, ...]  # label column first
    header_bbox: BBox | None
    rows: tuple[tuple[tuple[str, ...], BBox], ...]

    @property
    def has_header(self) -> bool:
        return any(self.header[1:])

    def with_header(self, header: tuple[str, ...]) -> Table:
        return replace(self, header=header)


@dataclass(frozen=True)
class _Column:
    x0: float
    x1: float

    def overlap(self, cell: Cell) -> float:
        return min(self.x1, cell.x1) - max(self.x0, cell.x0)

    def distance(self, cell: Cell) -> float:
        return max(0.0, -self.overlap(cell))


def find_tables(rows: list[Row]) -> list[Table]:
    tables: list[Table] = []
    floor = 0  # header search must not reach back into the previous table
    for start, end in _row_groups(rows):
        columns = _columns(rows[start : end + 1])
        if not columns:
            continue
        header_start, header_end = _header_rows(rows, start, floor, columns)
        header_rows = rows[header_start:header_end]
        body = _body(rows[header_end if header_rows else start : end + 1], columns)
        tables.append(
            Table(
                first_row=header_start if header_rows else start,
                last_row=end,
                header=_header(header_rows, columns),
                header_bbox=union(row.source_bbox for row in header_rows) if header_rows else None,
                rows=tuple(body),
            )
        )
        floor = end + 1
    return tables


def format_cells(cells: tuple[str, ...]) -> str:
    return " | ".join(cells)


def _is_period(cell: Cell) -> bool:
    return bool(_YEAR.match(cell.text) or _DATE.match(cell.text))


def is_period_row(row: Row) -> bool:
    """A column-header row such as "(In millions)  March 31, 2024  March 31, 2023  % change"."""
    periods = [cell for cell in row.cells if _is_period(cell)]
    if any(cell.is_amount and not _is_period(cell) for cell in row.cells[1:]):
        return False
    if len(row.cells) == 1:
        return bool(periods) and bool(_YEAR.match(row.cells[0].text))
    return any(cell is not row.cells[0] for cell in periods)


def _is_data_row(row: Row) -> bool:
    if is_period_row(row) or not any(cell.is_amount for cell in row.cells[1:]):
        return False
    return len(row.cells[0].words) < 2 * _PROSE_WORDS


def _is_prose(row: Row, figures_from: float) -> bool:
    """A long line that runs into the figure columns. A long line that stops short is a label."""
    return len(row.cells) == 1 and len(row.words) >= _PROSE_WORDS and row.cells[0].x1 > figures_from


def _first_figure_x(row: Row) -> float:
    return min(cell.x0 for cell in row.cells[1:] if cell.is_amount)


def _row_groups(rows: list[Row]) -> list[tuple[int, int]]:
    """Runs of data rows, allowing the unnumbered sub-headings that sit between them."""
    groups: list[tuple[int, int]] = []
    start = last = None
    for index, row in enumerate(rows):
        if _is_data_row(row):
            if start is None:
                start = index
            last = index
        elif start is not None and (
            _is_prose(row, _first_figure_x(rows[last]))
            or is_period_row(row)
            or index - last > _MAX_LABEL_ROWS_BETWEEN
        ):
            groups.append((start, last))
            start = last = None
    if start is not None:
        groups.append((start, last))
    # A subtotal with no label can close a table: "    1,234    1,100".
    return [_extend_over_unlabelled_total(rows, group) for group in groups]


def _extend_over_unlabelled_total(rows: list[Row], group: tuple[int, int]) -> tuple[int, int]:
    start, end = group
    following = rows[end + 1] if end + 1 < len(rows) else None
    if following and all(cell.is_amount for cell in following.cells):
        if not is_period_row(following) and following.top - rows[end].bottom < 12:
            return start, end + 1
    return group


def _columns(rows: list[Row]) -> list[_Column]:
    """Group amounts into columns by horizontal overlap, since figures in one column overlap.

    Overlap alone lets one unusually wide figure bridge two columns. A row can hold only one figure
    per column, so any group where rows contribute two figures is cut apart again.
    """
    data = [row for row in rows if _is_data_row(row)]
    amounts = [[c for c in row.cells[1:] if c.is_amount] for row in data]
    groups: list[list[Cell]] = []
    edge = float("-inf")
    for cell in sorted((c for row in amounts for c in row), key=lambda c: c.x0):
        if groups and cell.x0 < edge:
            groups[-1].append(cell)
            edge = max(edge, cell.x1)
        else:
            groups.append([cell])
            edge = cell.x1
    groups = [part for group in groups for part in _separate(group, amounts)]
    if len(data) < 2 or max((len(group) for group in groups), default=0) < 2:
        return []
    return [_Column(min(c.x0 for c in g), max(c.x1 for c in g)) for g in groups]


def _separate(group: list[Cell], rows: list[list[Cell]]) -> list[list[Cell]]:
    members = {id(cell) for cell in group}
    cuts = []
    for row in rows:
        shared = [cell for cell in row if id(cell) in members]
        if len(shared) > 1:
            cuts.append((shared[0].x1 + shared[1].x0) / 2)
    if not cuts:
        return [group]
    cut = median(cuts)
    left = [cell for cell in group if _middle(cell) < cut]
    right = [cell for cell in group if _middle(cell) >= cut]
    if not left or not right:
        return [group]
    return [*_separate(left, rows), *_separate(right, rows)]


def _middle(cell: Cell) -> float:
    return (cell.x0 + cell.x1) / 2


def _header_rows(
    rows: list[Row], start: int, floor: int, columns: list[_Column]
) -> tuple[int, int]:
    """Return the half-open range of header rows above the first data row.

    Statements often put stubs such as "Assets" and "Current assets" between the years and the
    first figure. The search passes over those; they stay in the table as label-only rows.
    """
    left_limit = columns[0].x0 - 60
    first = last = start
    stubs = 0
    for index in range(start - 1, max(floor, start - _MAX_HEADER_ROWS) - 1, -1):
        row = rows[index]
        if rows[index + 1].top - row.bottom > _MAX_HEADER_GAP or _is_prose(row, columns[0].x0):
            break
        if any(cell.is_amount and not _is_period(cell) for cell in row.cells[1:]):
            break
        starts_left = row.cells[0].x0 < left_limit
        if is_period_row(row) or (_above_columns(row, columns) and not _is_lone(row, starts_left)):
            if first == last:
                last = index + 1
            first = index
        elif len(row.cells) == 1 and len(row.words) <= 10:
            stubs += 1
            if first != last or stubs > _MAX_STUB_ROWS:
                break
        else:
            break
    return first, last


def _is_lone(row: Row, starts_left: bool) -> bool:
    return len(row.cells) == 1 and starts_left


def _above_columns(row: Row, columns: list[_Column]) -> bool:
    return any(_targets(cell, columns) for cell in row.cells)


def _targets(cell: Cell, columns: list[_Column]) -> list[int]:
    return [i for i, column in enumerate(columns) if column.overlap(cell) > 0]


def _header(rows: list[Row], columns: list[_Column]) -> tuple[str, ...]:
    parts: list[list[str]] = [[] for _ in range(len(columns) + 1)]
    for row in rows:
        for position, cell in enumerate(row.cells):
            targets = _targets(cell, columns)
            if not targets:
                near = min(range(len(columns)), key=lambda i: columns[i].distance(cell))
                is_near = columns[near].distance(cell) < 25
                targets = [near] if is_near and position > 0 else []
            if len(row.cells) == 1 and _PERIOD.search(cell.text):
                targets = list(range(len(columns)))  # "Years ended May 31," centred over all
            for target in targets:
                parts[target + 1].append(cell.text)
            if not targets:
                parts[0].append(cell.text)
    return tuple(" ".join(part) for part in parts)


def _body(rows: list[Row], columns: list[_Column]) -> list[tuple[tuple[str, ...], BBox]]:
    body: list[tuple[tuple[str, ...], BBox]] = []
    for row in rows:
        cells = _assign(row, columns)
        if body and _is_wrapped_label(body[-1][0], cells):
            previous, bbox = body.pop()
            cells = (f"{previous[0]} {cells[0]}", *cells[1:])
            body.append((cells, union([bbox, row.source_bbox])))
        else:
            body.append((cells, row.source_bbox))
    return body


def _assign(row: Row, columns: list[_Column]) -> tuple[str, ...]:
    label: list[str] = []
    placed: list[tuple[int, Cell]] = []
    for position, cell in enumerate(row.cells):
        is_row_label = position == 0 and (
            not cell.is_amount
            or cell.x1 < columns[0].x0
            or (len(row.cells) > 1 and _YEAR.match(cell.text))  # maturity tables: "2027   1,250"
        )
        if is_row_label or (not cell.is_amount and cell.x1 < columns[0].x0):
            label.append(_DOT_LEADER.sub("", cell.text))
        else:
            nearest = min(range(len(columns)), key=lambda i: _mismatch(columns[i], cell))
            placed.append((nearest, cell))
    _spread_collisions(placed, columns)
    values: list[list[str]] = [[] for _ in columns]
    for index, cell in placed:
        values[index].append(cell.text)
    return (" ".join(label), *(" ".join(value) for value in values))


def _spread_collisions(placed: list[tuple[int, Cell]], columns: list[_Column]) -> None:
    """Two figures in one row cannot share a column: move one into an empty neighbour."""
    for i in range(len(placed) - 1):
        (index, left), (following, right) = placed[i], placed[i + 1]
        if index != following or not (left.is_amount and right.is_amount):
            continue
        before = placed[i - 1][0] if i else -1
        after = placed[i + 2][0] if i + 2 < len(placed) else len(columns)
        moves = []
        if index - 1 > before:
            moves.append((_mismatch(columns[index - 1], left), i, index - 1, left))
        if index + 1 < after:
            moves.append((_mismatch(columns[index + 1], right), i + 1, index + 1, right))
        if moves:
            _, position, target, cell = min(moves, key=lambda move: move[0])
            placed[position] = (target, cell)


def _mismatch(column: _Column, cell: Cell) -> tuple[float, float]:
    overlap = max(0.0, column.overlap(cell))
    return -overlap, column.distance(cell) + abs((column.x0 + column.x1) / 2 - _middle(cell)) / 100


def _is_wrapped_label(previous: tuple[str, ...], current: tuple[str, ...]) -> bool:
    """A label with no figures whose sentence plainly runs on into the next row."""
    label, following = previous[0], current[0]
    if any(previous[1:]) or not label or not following or label.endswith(":"):
        return False
    return following[0].islower() or bool(_CONTINUES.search(label))
