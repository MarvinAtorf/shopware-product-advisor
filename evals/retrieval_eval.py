"""Score evals/retrieval_set.jsonl against the JSON catalog or Shopware.

This script does not read evals/candidates.jsonl. Review those proposed
questions and move the accepted ones to evals/retrieval_set.jsonl first.
The index is rebuilt from the selected source before scoring.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from advisor import REPO_ROOT
from advisor.index import build_index, search
from advisor.llm import DEFAULT_MODEL, ModelError, client_for_model
from advisor.pipeline import Advisor, ExtractedFilters
from advisor.product import Product
from advisor.source import JsonSource, ShopwareSource, read_env_file
from evals.metrics import hit_rate_at_k, mrr

RETRIEVAL_SET = REPO_ROOT / "evals" / "retrieval_set.jsonl"
TOP_K = 5


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    expected_any: list[str]
    filters: dict[str, Any]


def load_questions(path: Path = RETRIEVAL_SET) -> list[Question]:
    """Load the reviewed retrieval set. Missing file is an error, not a fallback."""
    if not path.is_file():
        raise SystemExit(
            "Missing evals/retrieval_set.jsonl. "
            "Review evals/candidates.jsonl and move the accepted questions there."
        )
    questions: list[Question] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise SystemExit(f"{path}:{line_number} is not a JSON object.")
        questions.append(_question(row, path, line_number))
    if not questions:
        raise SystemExit(f"{path} has no questions.")
    return questions


def _question(row: dict[str, Any], path: Path, line_number: int) -> Question:
    if "expected" in row:
        raise SystemExit(f"{path}:{line_number} uses expected; use expected_any.")
    expected_any = row.get("expected_any")
    filters = row.get("filters") or {}
    question_id = row.get("id")
    question_type = row.get("type")
    text = row.get("question")
    if not isinstance(question_id, str) or not question_id:
        raise SystemExit(f"{path}:{line_number} is missing id.")
    if not isinstance(question_type, str) or not question_type:
        raise SystemExit(f"{path}:{line_number} is missing type.")
    if not isinstance(text, str) or not text:
        raise SystemExit(f"{path}:{line_number} is missing question.")
    numbers_ok = (
        isinstance(expected_any, list)
        and bool(expected_any)
        and all(isinstance(item, str) and item for item in expected_any)
    )
    if not numbers_ok:
        raise SystemExit(f"{path}:{line_number} needs expected_any product numbers.")
    if not isinstance(filters, dict):
        raise SystemExit(f"{path}:{line_number} filters must be an object.")
    return Question(
        id=question_id,
        type=question_type,
        question=text,
        expected_any=list(expected_any),
        filters=filters,
    )


def _products(source: str) -> list[Product]:
    if source == "json":
        return JsonSource().load_products()
    try:
        return ShopwareSource.from_env().load_products()
    except httpx.TransportError as exc:
        raise SystemExit(f"Could not reach Shopware: {exc}") from exc


def main(argv: list[str] | None = None) -> None:
    """Score the retrieval set. --extract-filters calls the model; --dry-run does not."""
    parser = argparse.ArgumentParser(description="Score the retrieval set.")
    parser.add_argument("--source", choices=("json", "shopware"), default="json")
    parser.add_argument(
        "--extract-filters",
        action="store_true",
        help=(
            "Score advisor retrieval after one LLM filter extraction per question. "
            "Hand-written filters are ignored."
        ),
    )
    parser.add_argument("--model", help="Override ADVISOR_MODEL for filter extraction.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the call count and exit before any model request.",
    )
    args = parser.parse_args(argv)
    questions = load_questions()
    if args.dry_run:
        _print_dry_run(questions, args.extract_filters, args.model)
        return
    products = _products(args.source)
    names = {product.product_number: product.name for product in products}
    count = build_index(products)
    print(f"Indexed {count} products from {args.source}.")
    advisor: Advisor | None = None
    if args.extract_filters:
        advisor = _advisor(products, args.model)
        print(f"Filter extraction model: {advisor.client.model}")
        print(
            "Hand-written filters are ignored for this run. "
            "Ranking uses advisor retrieval: name match, then search."
        )
    rankings: list[list[str]] = []
    relevant: list[set[str]] = []
    grouped: dict[str, list[int]] = defaultdict(list)
    notes: dict[str, str] = {}
    for index, question in enumerate(questions):
        if advisor is not None:
            numbers, note = _pipeline_ranking(advisor, question)
            notes[question.id] = note
            print(f"{question.id}: {note}")
        else:
            hits = search(question.question, TOP_K, question.filters or None)
            numbers = [hit.product_number for hit in hits]
        rankings.append(numbers)
        relevant.append(set(question.expected_any))
        grouped[question.type].append(index)

    print(f"Overall Hit Rate@{TOP_K}: {hit_rate_at_k(rankings, relevant, TOP_K):.3f}")
    print(f"Overall MRR: {mrr(rankings, relevant):.3f}")
    print()
    for question_type, indexes in grouped.items():
        type_rankings = [rankings[index] for index in indexes]
        type_relevant = [relevant[index] for index in indexes]
        type_hit_rate = hit_rate_at_k(type_rankings, type_relevant, TOP_K)
        type_mrr = mrr(type_rankings, type_relevant)
        print(
            f"{question_type}: Hit Rate@{TOP_K} {type_hit_rate:.3f}  "
            f"MRR {type_mrr:.3f}  n={len(indexes)}"
        )

    print()
    print("Misses:")
    missed = False
    for question, numbers in zip(questions, rankings, strict=True):
        if set(question.expected_any).intersection(numbers):
            continue
        missed = True
        acceptable = ", ".join(question.expected_any)
        print(f"- {question.id} ({question.type}): expected_any {acceptable}")
        print(f"  {question.question}")
        note = notes.get(question.id)
        if note:
            print(f"  {note}")
        print(f"  top {TOP_K}:")
        if not numbers:
            print("    (none)")
            continue
        for number in numbers:
            print(f"    {number} {names.get(number, '')}".rstrip())
    if not missed:
        print("none")


def _print_dry_run(questions: list[Question], extract_filters: bool, model: str | None) -> None:
    if not extract_filters:
        print("No model calls. This run uses the filters in the retrieval set.")
        print("No requests were sent.")
        return
    chosen = model or _model_from_env()
    print(f"Retrieval questions: {len(questions)}")
    print(f"Filter-extraction calls: {len(questions)}")
    print("Answer calls: 0")
    print(f"Model: {chosen}")
    print("No requests were sent.")


def _model_from_env() -> str:
    try:
        values = read_env_file()
    except SystemExit:
        return DEFAULT_MODEL
    return values.get("ADVISOR_MODEL") or DEFAULT_MODEL


def _advisor(products: list[Product], model: str | None) -> Advisor:
    values = dict(read_env_file())
    if model:
        values["ADVISOR_MODEL"] = model
    chosen = values.get("ADVISOR_MODEL") or DEFAULT_MODEL
    return Advisor(products, client_for_model(chosen, values))


def _pipeline_ranking(advisor: Advisor, question: Question) -> tuple[list[str], str]:
    """Rank with the same retrieve() the chat API uses. One extraction, no answer call."""
    try:
        result = advisor.extract([{"role": "user", "content": question.question}])
    except ModelError as exc:
        return [], f"model error: {exc}"
    extracted = result.value
    if not isinstance(extracted, ExtractedFilters):
        raise SystemExit("Filter extraction returned the wrong type.")
    filters = advisor.filters_for_search(extracted) or None
    numbers = [product.product_number for product in advisor.retrieve(extracted)]
    note = (
        f"product_name={extracted.product_name!r} "
        f"search_query={extracted.search_query!r} filters={filters!r}"
    )
    return numbers, note


if __name__ == "__main__":
    main()
