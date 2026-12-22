"""Command line entry point.

python -m annual_report_qa                          start the web application
python -m annual_report_qa ask REPORT.pdf QUESTION  answer one question in the terminal
python -m annual_report_qa show REPORT.pdf PAGE     print what was extracted from a page
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigurationError, Settings
from .extraction import ExtractionError, extract_pages


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="annual_report_qa",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command")
    ask = commands.add_parser("ask")
    ask.add_argument("report", type=Path)
    ask.add_argument("question")
    show = commands.add_parser("show")
    show.add_argument("report", type=Path)
    show.add_argument("page", type=int)
    options = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    try:
        if options.command == "show":
            return _show(options.report, options.page)
        settings = Settings.from_env()
        if options.command == "ask":
            return _ask(settings, options.report, options.question)
        return _serve(settings)
    except (ConfigurationError, ExtractionError) as error:
        print(error, file=sys.stderr)
        return 1


def _serve(settings: Settings) -> int:
    import uvicorn

    from .web import create_app

    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)
    return 0


def _ask(settings: Settings, report: Path, question: str) -> int:
    from .engine import QuestionEngine
    from .library import build_index
    from .llm import LLMError, create_provider

    provider = create_provider(settings)
    engine = QuestionEngine(
        build_index(report, report.name),
        provider,
        context_chunks=settings.context_chunks,
        plan_queries=settings.plan_queries,
    )
    try:
        answer = engine.ask(question)
    except LLMError as error:
        print(error, file=sys.stderr)
        return 1
    print(answer.text)
    if answer.note:
        print(f"({answer.note})")
    for calculation in answer.calculations:
        print(f"\n{calculation.description}: {calculation.expression} = {calculation.result:,}")
    for citation in answer.citations:
        print(f"\nPage {citation.chunk.page}, {citation.chunk.section}\n{citation.excerpt}")
    return 0


def _show(report: Path, number: int) -> int:
    pages = extract_pages(report)
    if not 1 <= number <= len(pages):
        print(f"The report has {len(pages)} pages.", file=sys.stderr)
        return 1
    page = pages[number - 1]
    print(f"Page {page.number}, printed number {page.printed_label}, units: {page.units}")
    for line in page.lines:
        print(f"{line.kind:<13}{line.text}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
