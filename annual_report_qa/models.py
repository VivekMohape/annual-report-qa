"""Document model shared by extraction, retrieval, the answer engine and the web layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

BBox = tuple[float, float, float, float]
LineKind = Literal["text", "heading", "table_header", "table_row"]


@dataclass(frozen=True)
class Line:
    """The smallest citable unit: one line of prose or one whole table row.

    `bbox` is in PDF page coordinates, which lets the interface highlight the source.
    """

    text: str
    kind: LineKind
    bbox: BBox


@dataclass(frozen=True)
class Page:
    number: int  # 1-based position in the PDF file
    printed_label: str | None  # page number printed on the page, when it can be established
    units: str | None  # scale declared on the page, such as "in millions"
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class Chunk:
    """A retrieval unit. It never crosses a page and never contains part of a table."""

    id: str
    page: int
    printed_label: str | None
    section: str
    units: str | None
    lines: tuple[Line, ...]

    @property
    def has_table(self) -> bool:
        return any(line.kind == "table_row" for line in self.lines)

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines)


@dataclass(frozen=True)
class ReportIndex:
    document_id: str
    filename: str
    page_count: int
    pages_without_text: tuple[int, ...]
    chunks: tuple[Chunk, ...] = field(repr=False)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> ReportIndex:
        chunks = tuple(
            Chunk(
                **{
                    **chunk,
                    "lines": tuple(
                        Line(line["text"], line["kind"], tuple(line["bbox"]))
                        for line in chunk["lines"]
                    ),
                }
            )
            for chunk in data["chunks"]
        )
        without_text = tuple(data["pages_without_text"])
        return cls(**{**data, "pages_without_text": without_text, "chunks": chunks})
