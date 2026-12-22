"""Question in, audited answer out. This module knows nothing about any particular LLM vendor."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ValidationError

from .grounding import Calculation, Citation, audit_reply
from .llm import LLMError, LLMProvider
from .models import ReportIndex
from .prompts import (
    ANSWER_SCHEMA,
    ANSWER_SYSTEM,
    NOT_FOUND,
    PLANNER_SCHEMA,
    PLANNER_SYSTEM,
    answer_prompt,
    correction_prompt,
)
from .retrieval import Bm25Index

log = logging.getLogger(__name__)
_MAX_PLANNED_QUERIES = 4


class _CitationReply(BaseModel):
    excerpt_id: str
    first_line: int
    last_line: int


class _CalculationReply(BaseModel):
    description: str
    expression: str
    result: float


class _AnswerReply(BaseModel):
    status: Literal["answered", "not_found"]
    answer: str
    citations: list[_CitationReply]
    calculations: list[_CalculationReply]


@dataclass(frozen=True)
class Answer:
    """`note` explains a refusal: the information was absent, or the reply failed its audit."""

    found: bool
    text: str
    citations: tuple[Citation, ...] = ()
    calculations: tuple[Calculation, ...] = ()
    note: str | None = None


class QuestionEngine:
    def __init__(
        self,
        report: ReportIndex,
        provider: LLMProvider,
        *,
        context_chunks: int = 24,
        plan_queries: bool = True,
    ) -> None:
        self._index = Bm25Index(report.chunks)
        self._provider = provider
        self._context_chunks = context_chunks
        self._plan_queries = plan_queries

    def ask(self, question: str) -> Answer:
        queries = [question, *(self._plan(question) if self._plan_queries else ())]
        hits = self._index.search(queries, self._context_chunks)
        if not hits:
            return _refusal("No passage in the report matches the terms in this question.")
        chunks = {hit.chunk.id: hit.chunk for hit in hits}

        # Document order reads more naturally than rank order and keeps related pages together.
        ordered = sorted(chunks.values(), key=lambda chunk: int(chunk.id[1:]))
        prompt = original = answer_prompt(question, ordered)
        problems: tuple[str, ...] = ()
        for _ in range(2):
            raw = self._provider.generate_json(
                system=ANSWER_SYSTEM, prompt=prompt, schema=ANSWER_SCHEMA
            )
            try:
                reply = _AnswerReply.model_validate_json(raw)
            except ValidationError:
                problems = ("The reply did not match the required JSON structure.",)
                prompt = correction_prompt(original, raw, problems)
                continue
            if reply.status == "not_found" or NOT_FOUND.lower() in reply.answer.lower():
                return _refusal("The retrieved passages do not contain a clear answer.")

            calculations = tuple(Calculation(**c.model_dump()) for c in reply.calculations)
            audit = audit_reply(
                reply.answer,
                [(c.excerpt_id, c.first_line, c.last_line) for c in reply.citations],
                calculations,
                chunks,
                question,
            )
            if audit.passed:
                return Answer(True, reply.answer.strip(), audit.citations, calculations)
            problems = audit.problems
            log.warning("Reply failed audit: %s", "; ".join(problems))
            prompt = correction_prompt(original, raw, problems)
        return _refusal(
            "The model drafted an answer, but it could not be traced to the report: "
            + " ".join(problems)
        )

    def _plan(self, question: str) -> list[str]:
        """Ask for the report's likely wording. Retrieval still works if this step fails."""
        try:
            raw = self._provider.generate_json(
                system=PLANNER_SYSTEM, prompt=question, schema=PLANNER_SCHEMA
            )
            queries = json.loads(raw)["queries"]
            return [str(query) for query in queries][:_MAX_PLANNED_QUERIES]
        except (LLMError, ValueError, KeyError, TypeError):
            log.warning("Query planning failed; searching with the question only", exc_info=True)
            return []


def _refusal(note: str) -> Answer:
    return Answer(found=False, text=NOT_FOUND, note=note)
