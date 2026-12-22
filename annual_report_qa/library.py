"""Stores uploaded reports and their indexes, and processes new ones in the background."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from .chunking import build_chunks
from .extraction import ExtractionError, extract_pages
from .models import ReportIndex

log = logging.getLogger(__name__)

# Part of the index filename. Raise it when extraction or chunking changes, so that reports are
# processed again instead of being served from a stale index.
INDEX_VERSION = 1
_CACHED_INDEXES = 4
_DOCUMENT_ID = re.compile(r"[0-9a-f]{16}")


class UnknownReportError(LookupError):
    """No such report, or it is not ready yet."""


@dataclass(frozen=True)
class ReportStatus:
    document_id: str
    filename: str
    state: str  # "processing", "ready" or "failed"
    pages_done: int = 0
    page_count: int = 0
    pages_without_text: tuple[int, ...] = ()
    error: str | None = None


def build_index(
    path: Path, filename: str, on_progress: Callable[[int, int], None] | None = None
) -> ReportIndex:
    pages = extract_pages(path, on_progress)
    return ReportIndex(
        document_id=document_id(path.read_bytes()),
        filename=filename,
        page_count=len(pages),
        pages_without_text=tuple(page.number for page in pages if not page.lines),
        chunks=tuple(build_chunks(pages)),
    )


def document_id(content: bytes) -> str:
    """Content hash, so uploading the same file twice reuses the existing index."""
    return hashlib.sha256(content).hexdigest()[:16]


class ReportLibrary:
    def __init__(self, directory: Path) -> None:
        self._directory = directory
        directory.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._statuses: dict[str, ReportStatus] = {}
        self._cache: OrderedDict[str, ReportIndex] = OrderedDict()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="indexer")
        self._restore()

    def add(self, content: bytes, filename: str) -> ReportStatus:
        if not content.startswith(b"%PDF-"):
            raise ExtractionError("This file is not a PDF.")
        identifier = document_id(content)
        with self._lock:
            existing = self._statuses.get(identifier)
            if existing and existing.state != "failed":
                return existing
            status = ReportStatus(identifier, Path(filename).name or "report.pdf", "processing")
            self._statuses[identifier] = status
        self.pdf_path(identifier).write_bytes(content)
        self._worker.submit(self._process, status)
        return status

    def statuses(self) -> list[ReportStatus]:
        with self._lock:
            return sorted(self._statuses.values(), key=lambda status: status.filename.lower())

    def status(self, identifier: str) -> ReportStatus:
        with self._lock:
            if identifier not in self._statuses:
                raise UnknownReportError("This report is not in the library.")
            return self._statuses[identifier]

    def load(self, identifier: str) -> ReportIndex:
        if self.status(identifier).state != "ready":
            raise UnknownReportError("This report is still being processed.")
        with self._lock:
            if identifier in self._cache:
                self._cache.move_to_end(identifier)
                return self._cache[identifier]
        data = json.loads(self._index_path(identifier).read_text(encoding="utf-8"))
        return self._remember(ReportIndex.from_dict(data))

    def pdf_path(self, identifier: str) -> Path:
        if not _DOCUMENT_ID.fullmatch(identifier):
            raise UnknownReportError("This report is not in the library.")
        return self._directory / f"{identifier}.pdf"

    def close(self) -> None:
        self._worker.shutdown(wait=False, cancel_futures=True)

    def _index_path(self, identifier: str) -> Path:
        return self._directory / f"{identifier}.v{INDEX_VERSION}.json"

    def _process(self, status: ReportStatus) -> None:
        identifier = status.document_id

        def report_progress(done: int, total: int) -> None:
            self._set(replace(status, pages_done=done, page_count=total))

        try:
            index = build_index(self.pdf_path(identifier), status.filename, report_progress)
            target = self._index_path(identifier)
            temporary = target.with_suffix(".tmp")
            temporary.write_text(json.dumps(index.to_dict()), encoding="utf-8")
            temporary.replace(target)  # a crash mid-write never leaves a partial index behind
        except ExtractionError as error:
            self._set(replace(status, state="failed", error=str(error)))
        except Exception:
            log.exception("Processing %s failed", identifier)
            message = "This report could not be processed; see the server log."
            self._set(replace(status, state="failed", error=message))
        else:
            self._remember(index)
            self._set(_ready(index))

    def _set(self, status: ReportStatus) -> None:
        with self._lock:
            self._statuses[status.document_id] = status

    def _remember(self, index: ReportIndex) -> ReportIndex:
        with self._lock:
            self._cache[index.document_id] = index
            self._cache.move_to_end(index.document_id)
            while len(self._cache) > _CACHED_INDEXES:
                self._cache.popitem(last=False)
        return index

    def _restore(self) -> None:
        for path in self._directory.glob(f"*.v{INDEX_VERSION}.json"):
            try:
                index = ReportIndex.from_dict(json.loads(path.read_text(encoding="utf-8")))
            except (ValueError, KeyError, TypeError):
                log.warning("Ignoring unreadable index %s", path.name)
                continue
            if self.pdf_path(index.document_id).exists():
                self._statuses[index.document_id] = _ready(index)


def _ready(index: ReportIndex) -> ReportStatus:
    return ReportStatus(
        document_id=index.document_id,
        filename=index.filename,
        state="ready",
        pages_done=index.page_count,
        page_count=index.page_count,
        pages_without_text=index.pages_without_text,
    )
