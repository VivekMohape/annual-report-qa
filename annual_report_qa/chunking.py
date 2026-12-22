"""Packs extracted lines into retrieval units.

Rules, in order of priority:
1. A table is atomic. It is never split, however long it is.
2. A chunk never crosses a page, so a chunk always has exactly one source page.
3. A table keeps its lead-in (caption, units) and, when they fit, its footnotes.
4. Otherwise lines are packed up to a target size.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator

from .models import Chunk, Line, Page

TARGET_WORDS = 280
_LEAD_IN_LINES = 3
_MAX_SECTION_DEPTH = 2
_MAJOR_HEADING = re.compile(
    r"^(?:(?:note|item|part|section|schedule|annexure)\s+[\dIVX]|(?:consolidated|standalone)\b)"
    r"|\b(?:balance sheets?|cash flows?|statements? of|profit and loss|auditor"
    r"|discussion and analysis|directors.? report|board.?s report|corporate governance)\b",
    re.IGNORECASE,
)


def build_chunks(pages: list[Page]) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = _SectionTracker()
    for page in pages:
        for lines in _pack(_blocks(page.lines)):
            path = section.advance(lines)
            chunks.append(
                Chunk(
                    id=f"E{len(chunks) + 1}",
                    page=page.number,
                    printed_label=page.printed_label,
                    section=path,
                    units=page.units,
                    lines=tuple(lines),
                )
            )
    return chunks


class _SectionTracker:
    """Remembers the enclosing headings, which carry over from page to page.

    A major heading (a statement, a note, an Item) opens a new section; any other heading is kept
    as the sub-section beneath it.
    """

    def __init__(self) -> None:
        self._path: list[str] = []

    def advance(self, lines: list[Line]) -> str:
        """Update with the headings in a chunk and return the section most of its lines are in.

        Counting lines matters where a statement's title is not the first thing on the page: a
        company name above it must not leave the chunk filed under the previous statement.
        """
        lines_under: Counter[str] = Counter()
        for line in lines:
            if line.kind == "heading":
                if _MAJOR_HEADING.search(line.text):
                    self._path = [line.text]
                else:
                    self._path = [*self._path[: _MAX_SECTION_DEPTH - 1], line.text]
            else:
                lines_under[" > ".join(self._path)] += 1
        if not lines_under:
            return " > ".join(self._path)
        return lines_under.most_common(1)[0][0]


def _blocks(lines: tuple[Line, ...]) -> Iterator[list[Line]]:
    """Single prose lines, or whole tables."""
    table: list[Line] = []
    for line in lines:
        starts_table = line.kind == "table_header"
        if table and (starts_table or line.kind not in ("table_header", "table_row")):
            yield table
            table = []
        if line.kind in ("table_header", "table_row"):
            table.append(line)
        else:
            yield [line]
    if table:
        yield table


def _pack(blocks: Iterator[list[Line]]) -> Iterator[list[Line]]:
    current: list[Line] = []
    size = 0
    for block in blocks:
        block_size = sum(len(line.text.split()) for line in block)
        is_table = len(block) > 1 or block[0].kind == "table_row"
        breaks_at_heading = block[0].kind == "heading" and size > TARGET_WORDS / 2
        if current and (size + block_size > TARGET_WORDS or breaks_at_heading):
            lead_in = _lead_in(current) if is_table else _trailing_headings(current)
            remaining = current[: len(current) - len(lead_in)]
            if remaining:
                yield remaining
                current = lead_in
                size = sum(len(line.text.split()) for line in current)
        current.extend(block)
        size += block_size
    if current:
        yield current


def _lead_in(lines: list[Line]) -> list[Line]:
    """The few lines just above a table: its caption, period and units."""
    tail = lines[-_LEAD_IN_LINES:]
    for index in range(len(tail) - 1, -1, -1):
        if tail[index].kind in ("table_row", "table_header"):
            return tail[index + 1 :]
    return tail


def _trailing_headings(lines: list[Line]) -> list[Line]:
    """Never leave a heading stranded at the end of the chunk before its text."""
    index = len(lines)
    while index and lines[index - 1].kind == "heading":
        index -= 1
    return lines[index:]
