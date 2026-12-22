# Annual report Q&A

Ask questions about any annual report PDF. Every answer shows the exact lines it came from, highlighted on the source page. If the report does not contain the answer, the application says so.

## Run it

Python 3.10 or later.

```
python -m venv .venv
.venv\Scripts\activate            # macOS and Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS and Linux: cp .env.example .env
```

Put one API key in `.env`, set `LLM_PROVIDER` to match, then:

```
python -m annual_report_qa
```

Open http://127.0.0.1:8001 and add a PDF. A 300-page filing is ready in well under a minute.

To work without the browser:

```
python -m annual_report_qa ask report.pdf "What was total revenue?"
python -m annual_report_qa show report.pdf 77        # what was extracted from a page; needs no key
```

To switch provider, change `LLM_PROVIDER` to `openai`, `gemini` or `anthropic` and restart. The index does not depend on the provider, so nothing is reprocessed.

## How it works

```
PDF -> extraction/ -> chunking.py -> retrieval.py -> engine.py -> grounding.py -> answer
       words to       tables kept    BM25 plus       prompt and   every citation
       rows, cells    whole          planned         one retry    and figure checked
       and headers                   queries            |
                                                       llm/  OpenAI | Gemini | Anthropic
```

| Requirement | Where it is met |
| --- | --- |
| PyMuPDF only, no PDF sent to a model | `extraction/`. `LLMProvider.generate_json` accepts only strings, so there is no route for a file |
| Tables keep their structure | `extraction/tables.py` |
| Chunks never split a table, and carry section and page | `chunking.py` |
| Switch provider by configuration | `llm/base.py` is the contract, `llm/factory.py` the only place that maps names to adapters |
| Exact page and excerpt for every answer | `grounding.py` |
| "Information not found in the provided document" | `prompts.py` defines it, `engine.py` returns it |

## Design decisions

**Tables are rebuilt from word positions.** On a borderless balance sheet, PyMuPDF's `find_tables()` repeated figures in neighbouring cells and detached the currency signs, at about a second per page. Instead, words are grouped into rows, amounts that overlap horizontally form columns, and the headers above are bound to those columns. `find_tables()` is still used where a page draws a full grid, because only the ruled lines show where a wrapped cell ends.

**The model cannot write a citation.** It returns line numbers. The application looks up the text and page itself, so a quotation is always verbatim.

**Every figure is checked.** Each number in an answer must appear in a cited line, or be the result of a calculation that the application recomputes from cited numbers. A reply that fails gets one chance to correct itself. If it fails again it is withheld, and the reason is shown.

**Search is lexical, not embedding-based.** Financial questions turn on exact terms, and Anthropic has no embedding API, so vectors would tie the index to one vendor. To cover differences in vocabulary, the model first suggests the wording a report would use, and a small glossary handles common terms such as capex. Primary statements get their own place in the ranking, because ratio questions rarely name the line items they need.

**A provider failure is never reported as "not found".** An expired key and a missing fact are different problems, and a reader needs to know which one occurred.

## Measured results

Retrieval was scored on FinanceBench, a public set of analyst questions with labelled evidence pages. No model is involved, so the result is repeatable. The search was tuned on the first 16 filings. The other 68 were used only for scoring.

| | Filings | Questions | An evidence page is among the 24 chunks sent to the model |
| --- | --- | --- | --- |
| Development | 16 | 59 | 88.1% |
| Held out | 68 | 91 | 95.6% |

These numbers exclude query planning, which needs an API key.

Extraction was checked on 20 filings from several PDF producers. Of 34,587 decimal or comma-grouped figures, 25 were absent from the output, and all 25 were running page headers such as "Exhibit 31.1".

```
python evaluation/retrieval_recall.py path/to/financebench
python evaluation/figure_integrity.py report.pdf
```

## Tests

```
pip install -r requirements-dev.txt
pytest
```

The tests build a small fictional report containing the layouts that usually break extraction: two-column prose, a ruled grid with wrapped cells, a sideways table, and a table continued on a page without headers. The provider tests run each official SDK against a local stand-in for its API.

## Known limits

- Scanned reports are refused with a request to run OCR first. The brief limits extraction to PyMuPDF.
- Charts are read as loose labels and values, so questions about a chart may not be answered.
- The figure check compares magnitudes. It catches a wrong number, but not a correct number described wrongly, such as "rose" for "fell". The excerpt beside each answer is there for that.
- There are no user accounts. Run it locally, or put it behind your own authentication.
