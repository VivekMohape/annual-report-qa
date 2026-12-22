"""HTTP layer: upload reports, ask questions, view cited pages."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Query, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from .config import ConfigurationError, Settings
from .engine import Answer, QuestionEngine
from .extraction import ExtractionError, render_page
from .library import ReportLibrary, UnknownReportError
from .llm import LLMError, LLMProvider, create_provider

_PACKAGE = Path(__file__).parent


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


def create_app(settings: Settings, provider: LLMProvider | None = None) -> FastAPI:
    library = ReportLibrary(settings.data_dir)
    templates = Jinja2Templates(directory=_PACKAGE / "templates")

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        library.close()

    app = FastAPI(title="Annual report Q&A", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=_PACKAGE / "static"), name="static")

    def llm() -> LLMProvider:
        # Built on first use: the library and page viewer work without an API key.
        nonlocal provider
        if provider is None:
            provider = create_provider(settings)
        return provider

    @app.exception_handler(UnknownReportError)
    def unknown_report(_: Request, error: UnknownReportError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=404)

    @app.exception_handler(LLMError)
    def llm_failed(_: Request, error: LLMError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=502)

    @app.exception_handler(ConfigurationError)
    def misconfigured(_: Request, error: ConfigurationError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=503)

    @app.get("/", response_class=HTMLResponse)
    def index(request: Request) -> HTMLResponse:
        context = {"provider": settings.provider, "model": settings.model}
        return templates.TemplateResponse(request, "index.html", context)

    @app.get("/api/reports")
    def list_reports() -> list[dict]:
        return [asdict(status) for status in library.statuses()]

    @app.post("/api/reports", status_code=202)
    def upload_report(file: Annotated[UploadFile, File()]) -> dict:
        limit = settings.max_upload_mb * 1024 * 1024
        content = file.file.read(limit + 1)
        if len(content) > limit:
            raise HTTPException(413, f"The file is larger than {settings.max_upload_mb} MB.")
        try:
            return asdict(library.add(content, file.filename or "report.pdf"))
        except ExtractionError as error:
            raise HTTPException(415, str(error)) from error

    @app.get("/api/reports/{report_id}")
    def report_status(report_id: str) -> dict:
        return asdict(library.status(report_id))

    @app.post("/api/reports/{report_id}/questions")
    def ask(report_id: str, body: QuestionRequest) -> dict:
        engine = QuestionEngine(
            library.load(report_id),
            llm(),
            context_chunks=settings.context_chunks,
            plan_queries=settings.plan_queries,
        )
        return serialise(engine.ask(body.question.strip()))

    @app.get("/api/reports/{report_id}/pages/{number}.png")
    def page_image(
        report_id: str, number: int, mark: Annotated[list[str] | None, Query()] = None
    ) -> Response:
        """Render a page. Each `mark` is "x0,y0,x1,y1" in page coordinates."""
        if not 1 <= number <= library.status(report_id).page_count:
            raise HTTPException(404, "The report has no such page.")
        try:
            boxes = [tuple(float(part) for part in item.split(",")) for item in (mark or [])[:80]]
        except ValueError as error:
            raise HTTPException(422, "Invalid mark.") from error
        if any(len(box) != 4 for box in boxes):
            raise HTTPException(422, "Invalid mark.")
        image = render_page(library.pdf_path(report_id), number, boxes)
        headers = {"Cache-Control": "private, max-age=3600"}
        return Response(image, media_type="image/png", headers=headers)

    return app


def serialise(answer: Answer) -> dict:
    return {
        "found": answer.found,
        "answer": answer.text,
        "note": answer.note,
        "calculations": [asdict(calculation) for calculation in answer.calculations],
        "citations": [
            {
                "page": citation.chunk.page,
                "printed_label": citation.chunk.printed_label,
                "section": citation.chunk.section,
                "units": citation.chunk.units,
                "header": citation.header.text if citation.header else None,
                "lines": [{"text": line.text, "kind": line.kind} for line in citation.lines],
                "marks": [[round(value, 1) for value in line.bbox] for line in citation.lines],
            }
            for citation in answer.citations
        ],
    }
