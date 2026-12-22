import sys

import pytest

from annual_report_qa import __main__ as cli
from annual_report_qa.config import Settings
from tests.test_engine import ScriptedProvider, answered


def run(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["annual_report_qa", *map(str, arguments)])
    return cli.main()


def test_show_prints_the_extracted_page(monkeypatch, capsys, report_path):
    assert run(monkeypatch, "show", report_path, 3) == 0
    assert "Total assets |  | 7,816.00 | 6,915.10" in capsys.readouterr().out


@pytest.mark.parametrize(("name", "page"), [("missing.pdf", 1), (None, 99)])
def test_show_explains_bad_input(monkeypatch, capsys, report_path, name, page):
    assert run(monkeypatch, "show", name or report_path, page) == 1
    assert capsys.readouterr().err


def test_ask_prints_answer_page_and_excerpt(monkeypatch, capsys, report_path, report):
    chunk = next(c for c in report.chunks if "Revenue from operations" in c.text)
    line = next(i for i, x in enumerate(chunk.lines, 1) if x.text.startswith("Revenue"))
    provider = ScriptedProvider(answered("Revenue was Rs. 9,440.80 crore.", chunk.id, line))
    monkeypatch.setattr(cli.Settings, "from_env", lambda: Settings(plan_queries=False))
    monkeypatch.setattr("annual_report_qa.llm.create_provider", lambda _: provider)
    assert run(monkeypatch, "ask", report_path, "What was revenue?") == 0
    output = capsys.readouterr().out
    assert "9,440.80 crore" in output and "Page 5" in output


def test_ask_without_a_key_says_which_one(monkeypatch, capsys, report_path):
    monkeypatch.setattr(cli.Settings, "from_env", lambda: Settings())
    assert run(monkeypatch, "ask", report_path, "Revenue?") == 1
    assert "OPENAI_API_KEY" in capsys.readouterr().err
