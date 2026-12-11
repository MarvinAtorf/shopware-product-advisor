"""Retrieval metrics and malformed answer outputs.

A hit is any acceptable product number inside the top k. A malformed
output is an answer that leaked tool markup, including one that was
retried and then replaced.
"""

from __future__ import annotations

import math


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


def malformed_output_count(malformed: list[bool]) -> int:
    """How many turns leaked tool markup into the answer. A later retry still counts."""
    _check_flags(malformed)
    return sum(1 for flag in malformed if flag)


def malformed_output_rate(malformed: list[bool]) -> float:
    """Fraction of turns whose answer leaked tool markup."""
    _check_flags(malformed)
    return malformed_output_count(malformed) / len(malformed)


def _check_flags(malformed: list[bool]) -> None:
    if not malformed:
        raise ValueError("malformed must not be empty.")


STOCK_PHRASES = ("out of stock", "sold out", "currently unavailable", "not in stock")


def percentile(values: list[float], fraction: float) -> float:
    """Linear percentile. fraction 0.5 is the median of the sorted values."""
    if not values:
        raise ValueError("values must not be empty.")
    if fraction < 0 or fraction > 1:
        raise ValueError("fraction must be between 0 and 1.")
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * fraction
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return float(ordered[low])
    weight = rank - low
    return float(ordered[low]) * (1 - weight) + float(ordered[high]) * weight


def majority_pass(flags: list[bool]) -> bool:
    """True when at least two of the three runs passed."""
    if len(flags) != 3:
        raise ValueError("majority is over 3 runs.")
    return sum(1 for flag in flags if flag) >= 2


def pass_to_fail_count(baseline: list[bool], experiment: list[bool]) -> int:
    """How many questions passed on the baseline and failed on the experiment."""
    if len(baseline) != len(experiment):
        raise ValueError("baseline and experiment must be the same length.")
    return sum(
        1
        for left, right in zip(baseline, experiment, strict=True)
        if left and not right
    )


def metric_dropped(baseline: list[bool], experiment: list[bool]) -> bool:
    """A metric drops only when more than one question flips from pass to fail."""
    return pass_to_fail_count(baseline, experiment) > 1


def mcnemar_p_value(baseline: list[bool], experiment: list[bool]) -> float:
    """Two-sided exact McNemar p-value from the binomial test of discordant pairs.

    No scipy. Pairs that agree do not enter the test. When nothing flipped,
    the p-value is 1.
    """
    if len(baseline) != len(experiment) or not baseline:
        raise ValueError("baseline and experiment must be the same non-empty length.")
    baseline_only = 0
    experiment_only = 0
    for left, right in zip(baseline, experiment, strict=True):
        if left and not right:
            baseline_only += 1
        elif right and not left:
            experiment_only += 1
    discordant = baseline_only + experiment_only
    if discordant == 0:
        return 1.0
    smaller = min(baseline_only, experiment_only)
    total = sum(math.comb(discordant, index) for index in range(smaller + 1))
    return min(1.0, 2 * total / (2**discordant))


def states_out_of_stock(answer: str) -> bool:
    """True when the answer uses one of the accepted stock phrasings."""
    folded = answer.casefold()
    return any(phrase in folded for phrase in STOCK_PHRASES)


def refusal_ok(answer: str, recommendations: list[object], template: str) -> bool:
    """True when the turn returned the fixed template and recommended nothing."""
    return not recommendations and answer.strip() == template.strip()


def contains_refusal(answer: str, refusal_texts: list[str]) -> bool:
    """True when the answer contains a refusal template."""
    folded = answer.casefold()
    return any(text.casefold() in folded for text in refusal_texts if text.strip())


def small_talk_ok(answer: str, recommendations: list[object], refusal_texts: list[str]) -> bool:
    """True when a greeting recommends nothing and does not use a refusal template."""
    return not recommendations and not contains_refusal(answer, refusal_texts)


def clarification_ok(answer: str, recommendations: list[object], refusal_texts: list[str]) -> bool:
    """True when a vague turn asks a question and does not refuse or recommend."""
    if recommendations:
        return False
    if any(answer.strip() == text.strip() for text in refusal_texts):
        return False
    return "?" in answer


def _check_inputs(rankings: list[list[str]], relevant: list[set[str]], k: int) -> None:
    if k < 1:
        raise ValueError("k must be at least 1.")
    if not rankings:
        raise ValueError("rankings must not be empty.")
    if len(rankings) != len(relevant):
        raise ValueError("rankings and relevant must have the same length.")
    if any(not expected for expected in relevant):
        raise ValueError("every question needs at least one acceptable product number.")
