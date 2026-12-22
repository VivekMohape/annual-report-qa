"""Extracts a whole report: per-page layout, headings, running headers and printed page numbers."""

from __future__ import annotations

import re
import threading
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from statistics import median

import pymupdf

from ..models import BBox, Line, Page
from .layout import Row, Word, page_regions, reading_regions, union
from .tables import Table, find_tables, format_cells, is_period_row

# PyMuPDF is not thread-safe. Indexing holds this lock one page at a time so that page images can
# still be served while a report is being processed.
PYMUPDF_LOCK = threading.Lock()

_MARGIN_SHARE = 0.08  # where running headers and footers are looked for
_BAND_SHARE = 0.06  # margin band kept out of column detection
_LIGATURES = str.maketrans({"ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl", "\u00a0": " "})
_UNITS = re.compile(
    r"(?:\(|\b)((?:all\s+)?(?:amounts?\s+)?(?:are\s+)?(?:expressed\s+|stated\s+)?(?:in\s+)?"
    r"(?:u\.?s\.?\s*)?(?:dollars|rupees|euros?|₹|rs\.?|inr|usd|`|\$)?\s*(?:in\s+)?"
    r"(?:millions?|billions?|thousands?|crores?|lakhs?|lacs?)\b[^)\n]{0,90})",
    re.IGNORECASE,
)
_PRINTED_NUMBER = re.compile(
    r"^(?:page\s*)?[-–|]?\s*(\d{1,3})\s*[-–|]?$|^(\d{1,3})\s+\D|\D\s+(\d{1,3})$", re.I
)


class ExtractionError(Exception):
    """The file cannot be processed; the message is safe to show to the user."""


@dataclass(frozen=True)
class _Style:
    size: float
    bold: bool


@dataclass(frozen=True)
class _RawPage:
    number: int
    height: float
    regions: list[list[Row]]
    styles: dict[tuple[int, int], _Style]
    grids: list[tuple[BBox, list[tuple[tuple[str, ...], BBox]]]]


def extract_pages(path: Path, on_progress: Callable[[int, int], None] | None = None) -> list[Page]:
    raw_pages = _read(path, on_progress)
    if not any(page.regions for page in raw_pages):
        raise ExtractionError(
            "This PDF has no text layer; it is probably a scan. Run OCR on it first."
        )
    body_size = _body_size(raw_pages)
    furniture = _running_text(raw_pages)
    labels = _printed_labels(raw_pages)
    pages: list[Page] = []
    last_table: Table | None = None
    for raw in raw_pages:
        label = labels.get(raw.number)
        lines, last_table = _page_lines(raw, label, body_size, furniture, last_table)
        pages.append(Page(raw.number, label, _units(raw), tuple(lines)))
    return pages


def _read(path: Path, on_progress: Callable[[int, int], None] | None) -> list[_RawPage]:
    if not path.is_file():
        raise ExtractionError(f"There is no file at {path}.")
    try:
        with PYMUPDF_LOCK:
            document = pymupdf.open(path, filetype="pdf")
    except (pymupdf.FileDataError, pymupdf.EmptyFileError) as error:
        raise ExtractionError("This file could not be read as a PDF.") from error
    try:
        if document.needs_pass:
            raise ExtractionError("This PDF is password protected. Remove the password first.")
        pages = []
        total = document.page_count
        for index in range(total):
            with PYMUPDF_LOCK:
                pages.append(_read_page(document[index]))
            if on_progress:
                on_progress(index + 1, total)
        return pages
    finally:
        with PYMUPDF_LOCK:
            document.close()


def _read_page(page: pymupdf.Page) -> _RawPage:
    flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
    lines = [
        line
        for block in page.get_text("dict", flags=flags)["blocks"]
        for line in block.get("lines", [])
    ]
    direction = _dominant_direction(lines)
    height = page.cropbox.width if direction in ("up", "down") else page.cropbox.height
    words = [
        Word(text.translate(_LIGATURES), _reorient((x0, y0, x1, y1), direction), (x0, y0, x1, y1))
        for x0, y0, x1, y1, text, *_ in page.get_text("words")
    ]
    styles = {}
    for line in lines:
        spans = [span for span in line["spans"] if span["text"].strip()]
        if spans:
            main = max(spans, key=lambda span: len(span["text"]))
            bold = bool(main["flags"] & pymupdf.TEXT_FONT_BOLD) or "bold" in main["font"].lower()
            styles[_position(line["bbox"])] = _Style(round(main["size"], 1), bold)
    if direction == "right":
        regions = page_regions(words, height * _BAND_SHARE, height * (1 - _BAND_SHARE))
    else:
        regions = reading_regions(words)
    return _RawPage(
        number=page.number + 1,
        height=height,
        regions=regions,
        styles=styles,
        grids=_ruled_tables(page) if direction == "right" else [],
    )


def _dominant_direction(lines: list[dict]) -> str:
    """Landscape statements are often set sideways on a portrait page."""
    weights: Counter[str] = Counter()
    for line in lines:
        _, sin = line["dir"]
        name = "up" if sin < -0.9 else "down" if sin > 0.9 else "right"
        weights[name] += sum(len(span["text"]) for span in line["spans"])
    return weights.most_common(1)[0][0] if weights else "right"


def _reorient(box: BBox, direction: str) -> BBox:
    x0, y0, x1, y1 = box
    if direction == "up":
        return (-y1, x0, -y0, x1)
    if direction == "down":
        return (y0, -x1, y1, -x0)
    return box


def _position(box: BBox) -> tuple[int, int]:
    return round(box[0]), round((box[1] + box[3]) / 2)


def _ruled_tables(page: pymupdf.Page) -> list[tuple[BBox, list[tuple[tuple[str, ...], BBox]]]]:
    """Fully ruled grids, where cells may wrap over several lines and only the rules say so."""
    vertical = horizontal = 0
    for drawing in page.get_cdrawings():
        x0, y0, x1, y1 = drawing["rect"]
        vertical += x1 - x0 < 2 and y1 - y0 > 15
        horizontal += y1 - y0 < 2 and x1 - x0 > 15
        if len(drawing["items"]) == 1 and drawing["items"][0][0] == "re" and "s" in drawing["type"]:
            vertical += 1
            horizontal += 1
    if vertical < 6 or horizontal < 6:
        return []

    accepted = []
    for table in page.find_tables(strategy="lines_strict").tables:
        contents = table.extract()
        if len(contents) < 2 or table.col_count < 2 or not _is_true_grid(contents):
            continue
        rows = [
            (tuple(" ".join((cell or "").split()) for cell in cells), tuple(row.bbox))
            for cells, row in zip(contents, table.rows, strict=True)
            if any(cells)
        ]
        accepted.append((tuple(table.bbox), rows))
    return accepted


def _is_true_grid(contents: list[list[str | None]]) -> bool:
    """Reject frames drawn around a borderless table, where one cell holds a stack of figures."""
    cells = [cell for row in contents for cell in row]
    filled = [cell for cell in cells if cell and cell.strip()]
    stacked = sum(len(re.findall(r"^[\d,.()%$₹\s-]+$", cell, re.M)) >= 3 for cell in filled)
    return len(filled) >= 0.5 * len(cells) and stacked == 0


def _units(page: _RawPage) -> str | None:
    """The scale declared on the page. Read before running headers are dropped, because Indian
    reports usually state it there ("Amount in ₹ crore, except where otherwise stated")."""
    for region in page.regions:
        for row in region:
            for cell in row.cells:
                match = _UNITS.search(cell.text)
                if match and not re.search(r"\d", cell.text) and len(cell.words) <= 25:
                    return match.group(1).strip()
    return None


def _body_size(pages: list[_RawPage]) -> float:
    sizes = [style.size for page in pages for style in page.styles.values()]
    return median(sizes) if sizes else 10.0


def _margin_rows(page: _RawPage) -> list[Row]:
    """Rows that could be a running header or footer: page margins plus the outermost rows.

    The outermost rows matter because some producers place the footer directly under the text.
    """
    rows = sorted((row for region in page.regions for row in region), key=lambda row: row.top)
    if not rows or rows[0].top < 0:
        return []  # empty, or a sideways page whose margins are not where this expects them
    top, bottom = page.height * _MARGIN_SHARE, page.height * (1 - _MARGIN_SHARE)
    outer = {id(row) for row in (*rows[:2], *rows[-2:])}
    return [row for row in rows if row.bottom < top or row.top > bottom or id(row) in outer]


def _running_key(text: str) -> str:
    return re.sub(r"\d+", "#", text).strip().lower()


def _running_text(pages: list[_RawPage]) -> set[str]:
    """Margin text that recurs across the report, ignoring any page number inside it."""
    seen: Counter[str] = Counter()
    for page in pages:
        seen.update({_running_key(row.text) for row in _margin_rows(page)})
    threshold = max(3, len(pages) * 0.04)
    return {key for key, count in seen.items() if count >= threshold and key != "#"}


def _printed_labels(pages: list[_RawPage]) -> dict[int, str]:
    """Trust a printed number only if nearby pages share its offset from the PDF position."""
    candidates: dict[int, set[int]] = {}
    for page in pages:
        found = set()
        for row in _margin_rows(page):
            if match := _PRINTED_NUMBER.search(row.text):
                found.add(int(next(group for group in match.groups() if group)))
        candidates[page.number] = {page.number - number for number in found}
    labels = {}
    for number, offsets in candidates.items():
        nearby = Counter(
            offset
            for other in range(number - 3, number + 4)
            for offset in candidates.get(other, ())
        )
        supported = [offset for offset in offsets if nearby[offset] >= 3]
        if supported:
            labels[number] = str(number - max(supported, key=lambda offset: nearby[offset]))
    return labels


def _page_lines(
    page: _RawPage,
    label: str | None,
    body_size: float,
    furniture: set[str],
    carried: Table | None,
) -> tuple[list[Line], Table | None]:
    margin = {
        id(row)
        for row in _margin_rows(page)
        if row.text.strip() == label
        or (_running_key(row.text) in furniture and not is_period_row(row))
    }
    lines: list[Line] = []
    emitted_grids: set[int] = set()
    last_table: Table | None = None

    for region in page.regions:
        rows = [row for row in region if id(row) not in margin]
        grid_of = [_containing_grid(row, page.grids) for row in rows]
        free = [row for row, grid in zip(rows, grid_of, strict=True) if grid is None]
        tables = {table.first_row: table for table in find_tables(free)}
        free_index = 0
        skip_until = -1
        for row, grid in zip(rows, grid_of, strict=True):
            if grid is not None:
                if grid not in emitted_grids:
                    emitted_grids.add(grid)
                    lines.extend(_grid_lines(page.grids[grid][1]))
                continue
            index, free_index = free_index, free_index + 1
            if index <= skip_until:
                continue
            table = tables.get(index)
            if table is None:
                lines.append(_text_line(row, page.styles, body_size))
                last_table = None
                continue
            is_first = not any(line.kind != "heading" for line in lines)
            if not table.has_header and is_first and carried and _same_shape(table, carried):
                table = table.with_header(carried.header)
            lines.extend(_table_lines(table))
            last_table = table
            skip_until = table.last_row
    return lines, last_table


def _containing_grid(row: Row, grids: list) -> int | None:
    x0, y0, x1, y1 = row.source_bbox
    for index, (box, _) in enumerate(grids):
        inside_x = box[0] - 2 <= x0 and x1 <= box[2] + 2
        if inside_x and box[1] - 2 <= (y0 + y1) / 2 <= box[3] + 2:
            return index
    return None


def _same_shape(table: Table, other: Table) -> bool:
    return other.has_header and len(table.header) == len(other.header)


def _grid_lines(rows: list[tuple[tuple[str, ...], BBox]]) -> list[Line]:
    return [
        Line(format_cells(cells), "table_header" if index == 0 else "table_row", bbox)
        for index, (cells, bbox) in enumerate(rows)
    ]


def _table_lines(table: Table) -> list[Line]:
    lines = []
    if any(table.header):
        bbox = table.header_bbox or union(bbox for _, bbox in table.rows[:1])
        lines.append(Line(format_cells(table.header), "table_header", bbox))
    lines.extend(Line(format_cells(cells), "table_row", bbox) for cells, bbox in table.rows)
    return lines


def _text_line(row: Row, styles: dict[tuple[int, int], _Style], body_size: float) -> Line:
    kind = "heading" if _is_heading(row, styles, body_size) else "text"
    return Line(row.text, kind, row.source_bbox)


def _is_heading(row: Row, styles: dict[tuple[int, int], _Style], body_size: float) -> bool:
    text = row.text.strip()
    letters = [character for character in text if character.isalpha()]
    if not 4 <= len(text) <= 120 or len(letters) < 0.5 * len(text) or text[-1] in ".,;":
        return False
    if text[0].islower() or text[0] in "•-–(":
        return False
    style = _style_of(row, styles)
    if style is None:
        return False
    larger = style.size >= body_size * 1.12
    return larger or style.bold or (text.isupper() and len(text.split()) > 1)


def _style_of(row: Row, styles: dict[tuple[int, int], _Style]) -> _Style | None:
    x, y = _position(row.source_bbox)
    for dy in (0, -1, 1, -2, 2):
        for dx in (0, -1, 1):
            if style := styles.get((x + dx, y + dy)):
                return style
    return None
