"""Local lexical retrieval (BM25) tuned for financial reports.

Lexical search is a deliberate choice. Financial questions hinge on exact terms ("goodwill",
"Note 14", "Tier 1 capital"), and embeddings would tie the index to one vendor: Anthropic offers no
embedding API, so switching provider would mean re-indexing. The usual weakness, vocabulary
mismatch, is covered twice: by the glossary below and by LLM query planning in the engine.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from .models import Chunk

_K1, _B = 1.4, 0.6
_SECTION_WEIGHT = 2
_RRF_K = 20
_TOKEN = re.compile(r"[a-z]+(?:&[a-z]+)?|\d+(?:[.,]\d+)*")
_STOPWORD_TEXT = """
a an and are as at be been but by can could did do does for from had has have how i if in into is
it its me much of on or our please say shall should show so tell than that the their them then
there these they this to us was we were what when where which who whom why will with would you
your give based using use according company question answer report annual provide any all fy year
fiscal ended amount value response state statement
"""
_STOPWORDS = frozenset(_STOPWORD_TEXT.split())

# How people ask, mapped to how statements are labelled. Keys are matched as whole phrases.
GLOSSARY: dict[str, str] = {
    "capex": "purchases of property plant and equipment capital expenditures additions",
    "capital expenditure": "purchases of property plant and equipment additions",
    "revenue": "net sales total revenue from operations",
    "top line": "net sales total revenue from operations",
    "sales": "net revenues revenue from operations",
    "turnover": "revenue from operations net sales",
    "net profit": "net income profit for the year profit after tax net earnings",
    "net income": "profit for the year net earnings",
    "pat": "profit after tax profit for the year",
    "pbt": "profit before tax income before income taxes",
    "ebitda": "operating income depreciation and amortization finance costs interest expense",
    "ebit": "operating income interest expense",
    "gross margin": "gross profit cost of sales cost of goods sold cost of products sold revenue",
    "operating margin": "operating income income from operations revenue net sales",
    "operating profit": "operating income income from operations",
    "cogs": "cost of sales cost of goods sold cost of products sold",
    "working capital": "total current assets total current liabilities",
    "current ratio": "total current assets total current liabilities",
    "quick ratio": "cash equivalents receivables short-term investments total current liabilities",
    "liquidity": "cash equivalents current assets current liabilities credit facility",
    "inventory turnover": "inventories cost of sales cost of goods sold",
    "receivables": "accounts receivable trade receivables",
    "debtors": "trade receivables accounts receivable",
    "creditors": "trade payables accounts payable",
    "borrowings": "long-term debt short-term debt notes payable",
    "debt": "borrowings long-term debt notes payable",
    "ppe": "property plant and equipment net",
    "pp&e": "property plant and equipment net",
    "ppne": "property plant and equipment net",
    "capital intensive": "purchases of property plant and equipment net total assets net sales",
    "capital-intensive": "purchases of property plant and equipment net total assets net sales",
    "free cash": "net cash provided by operating activities purchases of property plant equipment",
    "customer": "customers sales contracts",
    "fixed asset": "property plant and equipment net",
    "eps": "earnings per share basic diluted",
    "dividend": "dividends paid declared per share",
    "roe": "net income total equity shareholders equity",
    "return on asset": "net income total assets",
    "effective tax rate": "provision for income taxes income before income taxes",
    "tax rate": "provision for income taxes effective tax rate",
    "headcount": "employees workforce",
    "auditor": "independent registered public accounting firm auditors report",
    "legal": "litigation legal proceedings contingencies",
    "lawsuit": "litigation legal proceedings contingencies",
    "acquisition": "business combinations acquired purchase price",
    "geograph": "united states international region country",
    "customer concentration": "one customer accounted for more than net revenue",
}

# Naming a statement in the question points at a specific page. Each entry pairs the wording in a
# question with row labels that only appear on that statement.
_STATEMENTS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = tuple(
    (re.compile(asked), re.compile(found))
    for asked, found in (
        (
            r"balance sheet|financial position|assets|liabilit|working capital|current ratio"
            r"|quick ratio|capital.intensive|pp&?n?e|receivable|payable|inventor|equity|debt",
            r"total assets.*total (?:current )?liabilities|total equity and liabilities",
        ),
        (
            r"income statement|profit (?:and|&) loss|p&l|statement of operations|margin|revenue"
            r"|sales|profit|income|earnings|ebitda?|cost of|expense|turnover",
            r"(?:net sales|revenue|total income).*(?:per share|profit for the)",
        ),
        (
            r"cash ?flow|capex|capital.intensive|capital expenditure|dividends? paid|free cash"
            r"|depreciation|repurchase",
            r"operating activities.*investing activities.*financing activities",
        ),
    )
)


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class Bm25Index:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self._chunks = list(chunks)
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        for position, chunk in enumerate(self._chunks):
            terms = Counter(tokenize(chunk.text))
            for term in tokenize(chunk.section):
                terms[term] += _SECTION_WEIGHT
            lengths.append(sum(terms.values()))
            for term, count in terms.items():
                self._postings[term].append((position, count))
        average = sum(lengths) / len(lengths) if lengths else 1.0
        self._norms = [_K1 * (1 - _B + _B * length / average) for length in lengths]
        self._statements = [
            {i for i, chunk in enumerate(self._chunks) if _is_statement(chunk, found)}
            for _, found in _STATEMENTS
        ]

    def search(self, queries: Sequence[str], limit: int) -> list[SearchHit]:
        """Rank for each query, then merge with reciprocal rank fusion.

        The first query is the user's own wording. Later ones are paraphrases and only assist.
        """
        fused: dict[int, float] = defaultdict(float)

        def merge(ranking: Sequence[int], weight: float) -> None:
            for rank, position in enumerate(ranking[: limit * 3]):
                fused[position] += weight / (_RRF_K + rank)

        for number, query in enumerate(queries):
            ranking = self._rank(query)
            merge(ranking, 1.0 if number == 0 else 0.7)
            for members in self._relevant_statements(query):
                merge([position for position in ranking if position in members], 0.8)
        best = sorted(fused.items(), key=lambda item: (-item[1], item[0]))[:limit]
        return [SearchHit(self._chunks[position], score) for position, score in best]

    def _rank(self, query: str) -> list[int]:
        scores: dict[int, float] = defaultdict(float)
        total = len(self._chunks)
        for term, weight in _query_terms(query).items():
            postings = self._postings.get(term, ())
            idf = weight * math.log(1 + (total - len(postings) + 0.5) / (len(postings) + 0.5))
            for position, count in postings:
                scores[position] += (
                    weight * idf * count * (_K1 + 1) / (count + self._norms[position])
                )
        return sorted(scores, key=lambda position: (-scores[position], position))

    def _relevant_statements(self, query: str) -> list[set[int]]:
        """The primary statements a question draws on, even if it never names their line items."""
        lowered = query.lower()
        return [
            members
            for (asked, _), members in zip(_STATEMENTS, self._statements, strict=True)
            if members and asked.search(lowered)
        ]


def tokenize(text: str) -> list[str]:
    return [_stem(token) for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS]


def _stem(token: str) -> str:
    """Just enough to join singular and plural; heavier stemming merges distinct finance terms."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _query_terms(query: str) -> dict[str, float]:
    terms: dict[str, float] = {term: 1.0 for term in tokenize(query)}
    lowered = query.lower()
    for phrase, expansion in GLOSSARY.items():
        if re.search(rf"\b{re.escape(phrase)}", lowered):
            for term in tokenize(expansion):
                terms.setdefault(term, 0.5)
    return terms


def _is_statement(chunk: Chunk, found: re.Pattern[str]) -> bool:
    return chunk.has_table and bool(found.search(chunk.text.lower().replace("\n", " ")))
