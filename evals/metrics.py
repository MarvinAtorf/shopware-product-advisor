"""Retrieval metrics. A hit is any acceptable product number inside the top k."""

from __future__ import annotations


def hit_rate_at_k(rankings: list[list[str]], relevant: list[set[str]], k: int) -> float:
    """Fraction of questions whose top k contains at least one acceptable product number."""
    _check_inputs(rankings, relevant, k)
    hits = 0
    for ranked, expected in zip(rankings, relevant, strict=True):
        if expected.intersection(ranked[:k]):
            hits += 1
    return hits / len(rankings)


def mrr(rankings: list[list[str]], relevant: list[set[str]]) -> float:
    """Mean reciprocal rank of the first acceptable product number. A miss scores 0."""
    _check_inputs(rankings, relevant, k=1)
    total = 0.0
    for ranked, expected in zip(rankings, relevant, strict=True):
        total += _reciprocal_rank(ranked, expected)
    return total / len(rankings)


def _reciprocal_rank(ranked: list[str], expected: set[str]) -> float:
    for index, product_number in enumerate(ranked, start=1):
        if product_number in expected:
            return 1.0 / index
    return 0.0


def _check_inputs(rankings: list[list[str]], relevant: list[set[str]], k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not rankings:
        raise ValueError("rankings must not be empty.")
    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevant must have the same length.")
    if any(not expected for expected in relevant):
        raise ValueError("every question needs at least one acceptable product number.")
