"""Page images with the cited lines marked, so a reader can check an answer at its source."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import pymupdf

from ..models import BBox
from .document import PYMUPDF_LOCK

_HIGHLIGHT = (1.0, 0.86, 0.25)
_OUTLINE = (0.78, 0.55, 0.0)  # keeps the mark visible over shaded table rows


def render_page(
    path: Path, number: int, highlights: Iterable[BBox] = (), zoom: float = 2.0
) -> bytes:
    with PYMUPDF_LOCK, pymupdf.open(path) as document:
        page = document[number - 1]
        shape = page.new_shape()
        for x0, y0, x1, y1 in highlights:
            shape.draw_rect(pymupdf.Rect(x0 - 3, y0 - 1, x1 + 3, y1 + 1))
        if highlights:
            shape.finish(color=_OUTLINE, width=0.8, fill=_HIGHLIGHT, fill_opacity=0.4)
            shape.commit()
        return page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("png")
