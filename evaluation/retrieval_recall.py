"""Measures retrieval on FinanceBench: does the labelled evidence page reach the model?

FinanceBench (github.com/patronus-ai/financebench) pairs analyst questions about real filings with
the pages that answer them. Its files are not redistributed here. Clone it, then run:

    python evaluation/retrieval_recall.py path/to/financebench

No language model is involved, so the result is deterministic and free to reproduce.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from annual_report_qa.chunking import build_chunks
from annual_report_qa.extraction import extract_pages
from annual_report_qa.retrieval import Bm25Index

DEPTHS = (4, 8, 16, 24, 32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("financebench", type=Path)
    parser.add_argument("--show-misses", action="store_true")
    options = parser.parse_args()

    questions = defaultdict(list)
    with (options.financebench / "data/financebench_open_source.jsonl").open() as file:
        for record in map(json.loads, file):
            questions[record["doc_name"]].append(record)

    jobs = [
        (options.financebench / "pdfs" / f"{name}.pdf", records)
        for name, records in sorted(questions.items())
        if (options.financebench / "pdfs" / f"{name}.pdf").exists()
    ]
    if not jobs:
        sys.exit("No FinanceBench PDFs found")
    with ProcessPoolExecutor() as pool:
        results = [result for batch in pool.map(rank_pages, jobs) for result in batch]

    total, total_pages = len(results), sum(len(evidence) for _, evidence, _ in results)
    if options.show_misses:
        for question, evidence, ranked in results:
            if not evidence & set(ranked):
                print(f"MISS pages {sorted(evidence)}: {question}")
    print(f"{len(jobs)} filings, {total} questions, {total_pages} evidence pages")
    print("chunks retrieved   any evidence page   all evidence pages (micro)")
    for depth in DEPTHS:
        found = [len(evidence & set(ranked[:depth])) for _, evidence, ranked in results]
        any_page = sum(count > 0 for count in found) / total
        print(f"{depth:>16}   {any_page:>17.1%}   {sum(found) / total_pages:>26.1%}")


def rank_pages(job: tuple[Path, list[dict]]) -> list[tuple[str, set[int], list[int]]]:
    path, records = job
    index = Bm25Index(build_chunks(extract_pages(path)))
    return [
        (
            f"{path.stem}: {record['question'][:140]}",
            {item["evidence_page_num"] + 1 for item in record["evidence"]},
            [hit.chunk.page for hit in index.search([record["question"]], max(DEPTHS))],
        )
        for record in records
    ]


if __name__ == "__main__":
    main()
