import json

import pytest

from annual_report_qa.engine import QuestionEngine
from annual_report_qa.llm import LLMError, LLMProvider
from annual_report_qa.prompts import NOT_FOUND


class ScriptedProvider(LLMProvider):
    """Replies from a list and records every prompt it was sent."""

    name = "Scripted"

    def __init__(self, *replies):
        super().__init__("test-model", 1000)
        self.replies = list(replies)
        self.prompts = []

    def generate_json(self, *, system, prompt, schema):
        self.prompts.append(prompt)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps(reply)


def answered(text, chunk_id, line, calculations=()):
    citation = {"excerpt_id": chunk_id, "first_line": line, "last_line": line}
    return {
        "status": "answered",
        "answer": text,
        "citations": [citation],
        "calculations": list(calculations),
    }


@pytest.fixture
def revenue(report):
    """The excerpt id and line number of the revenue row."""
    for chunk in report.chunks:
        for number, line in enumerate(chunk.lines, start=1):
            if line.text.startswith("Revenue from operations"):
                return chunk.id, number
    raise AssertionError("revenue row missing")


def ask(report, *replies, plan=False):
    provider = ScriptedProvider(*replies)
    engine = QuestionEngine(report, provider, plan_queries=plan)
    return engine.ask("What was the revenue from operations?"), provider


def test_answer_with_page_and_verbatim_excerpt(report, revenue):
    answer, provider = ask(report, answered("Revenue was Rs. 9,440.80 crore.", *revenue))
    assert answer.found
    [citation] = answer.citations
    assert citation.chunk.page == 5
    assert "Revenue from operations | 21 | 9,440.80 | 8,512.35" in citation.excerpt
    assert "March 31, 2025" in citation.excerpt
    assert "9,440.80" in provider.prompts[0]


def test_not_found_uses_the_exact_required_sentence(report):
    reply = {"status": "not_found", "answer": "No idea", "citations": [], "calculations": []}
    answer, _ = ask(report, reply)
    assert not answer.found
    assert answer.text == "Information not found in the provided document" == NOT_FOUND


def test_wrong_figure_is_sent_back_once_and_the_correction_accepted(report, revenue):
    answer, provider = ask(
        report,
        answered("Revenue was Rs. 9,999.00 crore.", *revenue),
        answered("Revenue was Rs. 9,440.80 crore.", *revenue),
    )
    assert answer.found
    assert '"9,999.00 crore" is not in any cited line' in provider.prompts[1]


def test_answer_that_keeps_failing_the_audit_is_withheld(report, revenue):
    invented = answered("Revenue was Rs. 9,999.00 crore.", *revenue)
    answer, _ = ask(report, invented, invented)
    assert not answer.found
    assert answer.text == NOT_FOUND
    assert "9,999.00" in answer.note


def test_malformed_reply_is_retried(report, revenue):
    answer, _ = ask(report, "not json", answered("Revenue was 9,440.80.", *revenue))
    assert answer.found


def test_question_with_no_matching_passage_never_reaches_the_model(report):
    provider = ScriptedProvider()
    answer = QuestionEngine(report, provider, plan_queries=False).ask("zebra xylophone")
    assert answer.text == NOT_FOUND
    assert provider.prompts == []


def test_failed_query_planning_does_not_stop_the_answer(report, revenue):
    reply = answered("Revenue was 9,440.80.", *revenue)
    answer, _ = ask(report, LLMError("planner down"), reply, plan=True)
    assert answer.found


def test_provider_failure_is_not_disguised_as_missing_information(report):
    with pytest.raises(LLMError):
        ask(report, LLMError("quota"))
