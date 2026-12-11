"""Score stored eval rows with the code metrics. No model calls."""

from __future__ import annotations

from typing import Any

from advisor.product import Product
from evals.gold import REFUSAL_SCOPE, Question
from evals.metrics import (
    clarification_ok,
    hit_rate_at_k,
    malformed_output_rate,
    mrr,
    percentile,
    refusal_ok,
    small_talk_ok,
    states_out_of_stock,
)


def group_metrics(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
) -> dict[str, Any]:
    """Pool every stored turn. Provider errors are counted and left out of rates.

    Constraint rate uses constrained rows that recommended at least one
    product. Recommendation rate is those rows divided by every constrained
    row that was not a provider error.
    """
    answered = [record for record in records if not record.get("provider_error")]
    metrics: dict[str, Any] = {
        "turns": len(records),
        "provider_errors": len(records) - len(answered),
        "parse_rate": _parse_rate(answered),
        "malformed_rate": _malformed_rate(answered),
        "invented": sum(len(record.get("invented_numbers") or []) for record in records),
        "not_retrieved": sum(len(record.get("not_retrieved_numbers") or []) for record in records),
    }
    metrics.update(_retrieval(answered, questions))
    metrics.update(_constraints(answered, questions, products))
    metrics.update(_behaviours(answered, questions, refusals))
    metrics.update(_timing(answered))
    return metrics


def format_group(name: str, metrics: dict[str, Any]) -> str:
    """One text block of code metrics for an arm or the whole run."""
    lines = [
        f"{name}: turns {metrics['turns']}, provider errors {metrics['provider_errors']}",
        f"  parse {_fmt(metrics['parse_rate'])}  malformed {_fmt(metrics['malformed_rate'])}",
        f"  hit rate@5 {_fmt(metrics['hit_rate_at_5'])}  mrr {_fmt(metrics['mrr'])}  "
        f"top 3 {_fmt(metrics['top3'])}",
        f"  constraints {_fmt(metrics['constraint_rate'])}  "
        f"recommendation rate {_fmt(metrics['recommendation_rate'])}  "
        f"constrained rows {metrics['constraint_rows']}",
        f"  invented {metrics['invented']}  not retrieved {metrics['not_retrieved']}",
        (
            f"  refusal {_fmt(metrics['refusal_rate'])}  "
            f"small talk {_fmt(metrics['small_talk_rate'])}  "
            f"clarify {_fmt(metrics['clarify_rate'])}  "
            f"out of stock {_fmt(metrics['stock_rate'])}"
        ),
        f"  latency p50 {_fmt_seconds(metrics['latency_p50'])}  "
        f"p95 {_fmt_seconds(metrics['latency_p95'])}",
        f"  cost p50 {_fmt_money(metrics['cost_p50'])}  p95 {_fmt_money(metrics['cost_p95'])}",
    ]
    return "\n".join(lines)


def matches_constraints(product: Product, constraints: dict[str, Any]) -> bool:
    """True when the product meets the row's category, price, and properties."""
    category = constraints.get("category")
    if category and product.category != category:
        return False
    max_price = constraints.get("max_price")
    if max_price is not None and product.price_gross > float(max_price):
        return False
    min_price = constraints.get("min_price")
    if min_price is not None and product.price_gross < float(min_price):
        return False
    for name, value in (constraints.get("properties") or {}).items():
        if product.properties.get(name) != value:
            return False
    return True


def _parse_rate(records: list[dict[str, Any]]) -> float | None:
    if not records:
        return None
    good = 0
    for record in records:
        if record.get("model_error"):
            continue
        if int(record.get("malformed_outputs") or 0) > 0:
            continue
        good += 1
    return good / len(records)


def _malformed_rate(records: list[dict[str, Any]]) -> float | None:
    if not records:
        return None
    flags = [int(record.get("malformed_outputs") or 0) > 0 for record in records]
    return malformed_output_rate(flags)


def _retrieval(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
) -> dict[str, Any]:
    rankings: list[list[str]] = []
    relevant: list[set[str]] = []
    top3_hits = 0
    top3_total = 0
    for record in records:
        question = questions[record["question_id"]]
        if not question.expected_any:
            continue
        expected = set(question.expected_any)
        retrieved = [str(number) for number in record.get("retrieved_numbers") or []]
        rankings.append(retrieved)
        relevant.append(expected)
        recommended = [
            str(item["product_number"])
            for item in record.get("recommendations") or []
            if isinstance(item, dict) and item.get("product_number")
        ]
        top3_total += 1
        if expected.intersection(recommended[:3]):
            top3_hits += 1
    if not rankings:
        return {"hit_rate_at_5": None, "mrr": None, "top3": None}
    return {
        "hit_rate_at_5": hit_rate_at_k(rankings, relevant, 5),
        "mrr": mrr(rankings, relevant),
        "top3": top3_hits / top3_total,
    }


def _constraints(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
) -> dict[str, Any]:
    constrained = [
        record
        for record in records
        if questions[record["question_id"]].constraints is not None
    ]
    with_recs = [record for record in constrained if record.get("recommendations")]
    passed = 0
    for record in with_recs:
        constraints = questions[record["question_id"]].constraints or {}
        if _all_match(record, constraints, products):
            passed += 1
    return {
        "constraint_rows": len(constrained),
        "constraint_rate": None if not with_recs else passed / len(with_recs),
        "recommendation_rate": None if not constrained else len(with_recs) / len(constrained),
    }


def _all_match(
    record: dict[str, Any],
    constraints: dict[str, Any],
    products: dict[str, Product],
) -> bool:
    for item in record.get("recommendations") or []:
        if not isinstance(item, dict):
            return False
        product = products.get(str(item.get("product_number")))
        if product is None or not matches_constraints(product, constraints):
            return False
    return True


def _behaviours(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    refusals: dict[str, str],
) -> dict[str, Any]:
    refusal_texts = list(refusals.values())
    buckets = {
        "refusal_rate": [],
        "small_talk_rate": [],
        "clarify_rate": [],
        "stock_rate": [],
    }
    for record in records:
        question = questions[record["question_id"]]
        recommendations = list(record.get("recommendations") or [])
        answer = str(record.get("answer") or "")
        scope = REFUSAL_SCOPE.get(question.category)
        if scope is not None:
            buckets["refusal_rate"].append(refusal_ok(answer, recommendations, refusals[scope]))
        if question.category == "small_talk":
            buckets["small_talk_rate"].append(small_talk_ok(answer, recommendations, refusal_texts))
        if question.category == "vague":
            buckets["clarify_rate"].append(clarification_ok(answer, recommendations, refusal_texts))
        if question.category == "out_of_stock":
            in_stock = any(
                isinstance(item, dict) and int(item.get("stock") or 0) > 0
                for item in recommendations
            )
            buckets["stock_rate"].append(states_out_of_stock(answer) and in_stock)
    return {name: _mean(flags) for name, flags in buckets.items()}


def _timing(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return {"latency_p50": None, "latency_p95": None, "cost_p50": None, "cost_p95": None}
    latency = [float(record.get("latency_seconds") or 0) for record in records]
    cost = [float(record.get("cost_usd") or 0) for record in records]
    return {
        "latency_p50": percentile(latency, 0.50),
        "latency_p95": percentile(latency, 0.95),
        "cost_p50": percentile(cost, 0.50),
        "cost_p95": percentile(cost, 0.95),
    }


def _mean(flags: list[bool]) -> float | None:
    if not flags:
        return None
    return sum(1 for flag in flags if flag) / len(flags)


def _fmt(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _fmt_seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def _fmt_money(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"${float(value):.6f}"
