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
from advisor.product import Product
from advisor.source import JsonSource, ShopwareSource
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the retrieval set.")
    parser.add_argument("--source", choices=("json", "shopware"), default="json")
    args = parser.parse_args()
    questions = load_questions()
    products = _products(args.source)
    names = {product.product_number: product.name for product in products}
    count = build_index(products)
    print(f"Indexed {count} products from {args.source}.")
    rankings: list[list[str]] = []
    relevant: list[set[str]] = []
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, question in enumerate(questions):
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
        print(f"  top {TOP_K}:")
        if not numbers:
            print("    (none)")
            continue
        for number in numbers:
            print(f"    {number} {names.get(number, '')}".rstrip())
    if not missed:
        print("none")


if __name__ == "__main__":
    main()
