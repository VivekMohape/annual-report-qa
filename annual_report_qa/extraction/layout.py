"""Page geometry: words into visual rows, rows into cells, and columns into reading order.

PDF text arrives in drawing order, which for a financial statement usually means figures detached
from their labels. Everything here works from word coordinates instead.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from statistics import median

from ..models import BBox

_MIN_GUTTER = 8.0
_MIN_COLUMN_ROWS = 6
_AMOUNT = re.compile(
    r"""^[-–—(]?\s*(?:US)?[$₹€£¥`]?\s*[-–—(]?\s*
        (?:\d[\d,]*(?:\.\d+)?|\.\d+)
        (?:\s*%?\s*[-–—]\s*\d[\d,]*(?:\.\d+)?)?   # ranges: 6.80 - 7.88, 2023 - 2057
        \s*%?\s*\)?\s*%?(?:\s*\(\w{1,2}\)|\*{1,3})?$""",
    re.VERBOSE,
)
_EMPTY_AMOUNT = re.compile(r"^(?:[$₹€£`]?\s*[-–—]+\s*%?|nil|n/?m|n/?a|n\.a\.|\*)$", re.IGNORECASE)
_CURRENCY = frozenset(["$", "₹", "€", "£", "¥", "`", "US$", "Rs", "Rs.", "($", "$(", "(₹"])
_FOOTNOTE_MARK = re.compile(r"^\(\w{1,2}\)$")
_CLOSERS = frozenset([")", "%", ")%", "%)", ")."])


@dataclass(frozen=True)
class Word:
    text: str
    bbox: BBox  # reading orientation, used for layout
    source: BBox  # original page coordinates, used for highlighting

    @property
    def x0(self) -> float:
        return self.bbox[0]

    @property
    def x1(self) -> float:
        return self.bbox[2]

    @property
    def centre(self) -> float:
        return (self.bbox[1] + self.bbox[3]) / 2

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]


@dataclass(frozen=True)
class Cell:
    words: tuple[Word, ...]

    @property
    def text(self) -> str:
        text = " ".join(word.text for word in self.words)
        text = re.sub(r"([$₹€£(])\s+(?=[\d(.])", r"\1", text)
        return re.sub(r"(?<=\d)\s+(?=[)%])", "", text)

    @property
    def x0(self) -> float:
        return self.words[0].x0

    @property
    def x1(self) -> float:
        return self.words[-1].x1

    @property
    def is_amount(self) -> bool:
        return is_amount(self.text)


@dataclass(frozen=True)
class Row:
    cells: tuple[Cell, ...]

    @property
    def words(self) -> list[Word]:
        return [word for cell in self.cells for word in cell.words]

    @property
    def text(self) -> str:
        return " ".join(cell.text for cell in self.cells)

    @property
    def top(self) -> float:
        return min(word.bbox[1] for word in self.words)

    @property
    def bottom(self) -> float:
        return max(word.bbox[3] for word in self.words)

    @property
    def source_bbox(self) -> BBox:
        return union(word.source for word in self.words)


def is_amount(text: str) -> bool:
    text = text.strip()
    return bool(_AMOUNT.match(text) or _EMPTY_AMOUNT.match(text))


def union(boxes: Iterable[BBox]) -> BBox:
    x0s, y0s, x1s, y1s = zip(*boxes, strict=True)
    return (min(x0s), min(y0s), max(x1s), max(y1s))


def page_regions(words: list[Word], top: float, bottom: float) -> list[list[Row]]:
    """Regions of a page whose header and footer bands are kept apart from its columns.

    Otherwise a gutter between two text columns would also cut the running header in half.
    """
    header = [word for word in words if word.bbox[3] < top]
    footer = [word for word in words if word.bbox[1] > bottom]
    body = [word for word in words if word.bbox[3] >= top and word.bbox[1] <= bottom]
    outer = [_to_rows(_cluster_rows(band)) for band in (header, footer)]
    bands = [outer[0], *reading_regions(body), outer[1]]
    return [region for region in bands if region]


def reading_regions(words: list[Word]) -> list[list[Row]]:
    """Rows grouped into regions, in reading order, with side-by-side columns separated."""
    rows = _cluster_rows(words)
    split = _find_gutter(rows)
    if split is None:
        return [_to_rows(rows)] if rows else []

    gutter, start, end = split
    band = [word for row in rows[start:end] for word in row]
    left = [word for word in band if word.x1 <= gutter]
    right = [word for word in band if word.x0 >= gutter]
    above = [word for row in rows[:start] for word in row]
    below = [word for row in rows[end:] for word in row]
    return [region for part in (above, left, right, below) for region in reading_regions(part)]


def _to_rows(rows: list[list[Word]]) -> list[Row]:
    return [Row(tuple(_split_cells(row))) for row in rows]


def _cluster_rows(words: list[Word]) -> list[list[Word]]:
    if not words:
        return []
    tolerance = median(word.height for word in words) * 0.4
    rows: list[list[Word]] = []
    anchor = 0.0
    for word in sorted(words, key=lambda w: w.centre):
        if rows and word.centre - anchor <= tolerance:
            rows[-1].append(word)
        else:
            rows.append([word])
            anchor = word.centre
    return [sorted(row, key=lambda w: w.x0) for row in rows]


def _split_cells(words: list[Word]) -> list[Cell]:
    """Split a row where the gap is too wide to be a word space.

    Two adjacent amounts are separated at a much smaller gap, because tightly set year columns can
    sit only a few points apart.
    """
    groups: list[list[Word]] = [[words[0]]]
    for previous, word in pairwise(words):
        if _starts_new_cell(groups[-1], previous, word):
            groups.append([word])
        else:
            groups[-1].append(word)
    return [Cell(tuple(group)) for group in groups]


def _starts_new_cell(current: list[Word], previous: Word, word: Word) -> bool:
    gap = word.x0 - previous.x1
    wide = max(7.0, 0.85 * max(word.height, previous.height))
    after_amount = is_amount(Cell(tuple(current)).text)
    if after_amount and word.text in _CURRENCY:
        return True  # the currency sign of the next column, however close it sits
    if _FOOTNOTE_MARK.match(word.text) and word.height < 0.85 * previous.height:
        return gap >= wide  # superscript "(1)" belongs to the figure before it
    if previous.text in _CURRENCY and is_amount(word.text):
        return False  # signs are often set at the far left of their column
    if word.text in _CLOSERS:
        return gap >= 3 * wide
    if after_amount and is_amount(word.text):
        return gap > 0.4 * word.height
    return gap > wide


def _find_gutter(rows: list[list[Word]]) -> tuple[float, int, int] | None:
    """Find a vertical gutter between two columns of content, and the rows it spans.

    The gap between a table's labels and its figures is also a tall vertical strip of white, so a
    candidate only counts when both sides read as independent text.
    """
    if len(rows) < _MIN_COLUMN_ROWS:
        return None
    left_edge = min(row[0].x0 for row in rows)
    right_edge = max(word.x1 for row in rows for word in row)
    width = right_edge - left_edge
    if width < 200:
        return None

    best: tuple[int, float, int, int] | None = None
    steps = [left_edge + width * fraction / 60 for fraction in range(15, 46)]
    for gutter in steps:
        for start, end, two_sided in _uncrossed_runs(rows, gutter):
            if two_sided < _MIN_COLUMN_ROWS or (best and two_sided <= best[0]):
                continue
            if _reads_as_columns(rows[start:end], gutter):
                best = (two_sided, gutter, start, end)
    return best[1:] if best else None


def _uncrossed_runs(rows: list[list[Word]], gutter: float) -> Iterable[tuple[int, int, int]]:
    start, two_sided = 0, 0
    for index, row in enumerate([*rows, None]):
        clear = row is not None and not any(
            word.x0 < gutter + _MIN_GUTTER / 2 and word.x1 > gutter - _MIN_GUTTER / 2
            for word in row
        )
        if clear:
            two_sided += row[0].x0 < gutter < row[-1].x1
            continue
        if two_sided:
            yield start, index, two_sided
        start, two_sided = index + 1, 0


def _reads_as_columns(rows: list[list[Word]], gutter: float) -> bool:
    lefts = [side for row in rows if (side := [w for w in row if w.x1 <= gutter])]
    rights = [side for row in rows if (side := [w for w in row if w.x0 >= gutter])]
    return _reads_as_text(lefts) and _reads_as_text(rights)


def _reads_as_text(sides: list[list[Word]]) -> bool:
    if len(sides) < _MIN_COLUMN_ROWS:
        return False
    starts_with_letter = sum(side[0].text[:1].isalpha() for side in sides) / len(sides)
    alphabetic = [sum(w.text[:1].isalpha() for w in side) for side in sides]
    return starts_with_letter >= 0.6 and median(alphabetic) >= 4
