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


def view_metrics(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    *,
    view: str,
) -> dict[str, Any]:
    """Score one arm twice.

    primary counts every stored turn. A provider error or a model error
    fails each rate that applies to that turn. secondary scores only turns
    that have neither error. A successful turn with no recommendation stays
    out of the constraint-rate denominator in both views.
    """
    if view not in {"primary", "secondary"}:
        raise ValueError("view must be 'primary' or 'secondary'.")
    clean = [record for record in records if not call_failed(record)]
    scored = records if view == "primary" else clean
    metrics = _view_rates(
        scored,
        questions,
        products,
        refusals,
        fail_errors=view == "primary",
    )
    metrics.update(_timing(scored))
    metrics.update(
        {
            "view": view,
            "turns": len(records),
            "scored_turns": len(scored),
            "provider_errors": sum(1 for record in records if record.get("provider_error")),
            "model_errors": sum(1 for record in records if record.get("model_error")),
            "invented": sum(len(record.get("invented_numbers") or []) for record in records),
            "not_retrieved": sum(
                len(record.get("not_retrieved_numbers") or []) for record in records
            ),
            "mean_cost": _mean_cost(records),
            "cost_per_completed": _cost_per_completed(records, clean),
        }
    )
    return metrics


def call_failed(record: dict[str, Any]) -> bool:
    """True when the turn stored a provider error or a model error."""
    return bool(record.get("provider_error") or record.get("model_error"))


def _view_rates(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    *,
    fail_errors: bool,
) -> dict[str, Any]:
    parse_flags = [_parsed(record) for record in records]
    leak_flags = [int(record.get("malformed_outputs") or 0) > 0 for record in records]
    metrics: dict[str, Any] = {
        "parse_rate": _mean(parse_flags),
        "parse_passed": sum(1 for flag in parse_flags if flag),
        "parse_n": len(parse_flags),
        "malformed_rate": _mean(leak_flags),
        "malformed_leaks": sum(1 for flag in leak_flags if flag),
        "malformed_n": len(leak_flags),
    }
    metrics.update(_retrieval_counts(records, questions, fail_errors=fail_errors))
    metrics.update(_constraint_counts(records, questions, products, fail_errors=fail_errors))
    metrics.update(_behaviour_counts(records, questions, refusals, fail_errors=fail_errors))
    return metrics


def _parsed(record: dict[str, Any]) -> bool:
    if call_failed(record):
        return False
    return int(record.get("malformed_outputs") or 0) == 0


def _retrieval_counts(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    *,
    fail_errors: bool,
) -> dict[str, Any]:
    rankings: list[list[str]] = []
    relevant: list[set[str]] = []
    top3_hits = 0
    for record in records:
        question = questions[record["question_id"]]
        if not question.expected_any:
            continue
        expected = set(question.expected_any)
        if fail_errors and call_failed(record):
            rankings.append([])
            relevant.append(expected)
            continue
        retrieved = [str(number) for number in record.get("retrieved_numbers") or []]
        rankings.append(retrieved)
        relevant.append(expected)
        recommended = _numbers(record)
        if expected.intersection(recommended[:3]):
            top3_hits += 1
    total = len(rankings)
    if not total:
        return {
            "hit_rate_at_5": None,
            "hit_passed": 0,
            "hit_n": 0,
            "mrr": None,
            "top3": None,
            "top3_passed": 0,
            "top3_n": 0,
        }
    hits = 0
    for ranked, expected in zip(rankings, relevant, strict=True):
        if expected.intersection(ranked[:5]):
            hits += 1
    return {
        "hit_rate_at_5": hits / total,
        "hit_passed": hits,
        "hit_n": total,
        "mrr": mrr(rankings, relevant),
        "top3": top3_hits / total,
        "top3_passed": top3_hits,
        "top3_n": total,
    }


def _constraint_counts(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    *,
    fail_errors: bool,
) -> dict[str, Any]:
    constrained = [
        record
        for record in records
        if questions[record["question_id"]].constraints is not None
    ]
    scored: list[bool] = []
    recommended = 0
    for record in constrained:
        if fail_errors and call_failed(record):
            scored.append(False)
            continue
        if not record.get("recommendations"):
            continue
        recommended += 1
        constraints = questions[record["question_id"]].constraints or {}
        scored.append(_all_match(record, constraints, products))
    return {
        "constraint_rows": len(constrained),
        "constraint_rate": _mean(scored),
        "constraint_passed": sum(1 for flag in scored if flag),
        "constraint_n": len(scored),
        "recommendation_rate": None if not constrained else recommended / len(constrained),
        "recommendation_passed": recommended,
        "recommendation_n": len(constrained),
    }


def _behaviour_counts(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    refusals: dict[str, str],
    *,
    fail_errors: bool,
) -> dict[str, Any]:
    refusal_texts = list(refusals.values())
    buckets: dict[str, list[bool]] = {
        "refusal": [],
        "small_talk": [],
        "clarify": [],
        "stock": [],
    }
    for record in records:
        question = questions[record["question_id"]]
        failed = fail_errors and call_failed(record)
        recommendations = list(record.get("recommendations") or [])
        answer = str(record.get("answer") or "")
        scope = REFUSAL_SCOPE.get(question.category)
        if scope is not None:
            ok = False if failed else refusal_ok(answer, recommendations, refusals[scope])
            buckets["refusal"].append(ok)
        if question.category == "small_talk":
            ok = False if failed else small_talk_ok(answer, recommendations, refusal_texts)
            buckets["small_talk"].append(ok)
        if question.category == "vague":
            ok = False if failed else clarification_ok(answer, recommendations, refusal_texts)
            buckets["clarify"].append(ok)
        if question.category == "out_of_stock":
            if failed:
                buckets["stock"].append(False)
                continue
            in_stock = any(
                isinstance(item, dict) and int(item.get("stock") or 0) > 0
                for item in recommendations
            )
            buckets["stock"].append(states_out_of_stock(answer) and in_stock)
    return _bucket_metrics(buckets)


def _bucket_metrics(buckets: dict[str, list[bool]]) -> dict[str, Any]:
    names = {
        "refusal": "refusal_rate",
        "small_talk": "small_talk_rate",
        "clarify": "clarify_rate",
        "stock": "stock_rate",
    }
    metrics: dict[str, Any] = {}
    for name, key in names.items():
        flags = buckets[name]
        metrics[key] = _mean(flags)
        metrics[f"{name}_passed"] = sum(1 for flag in flags if flag)
        metrics[f"{name}_n"] = len(flags)
    return metrics


def _numbers(record: dict[str, Any]) -> list[str]:
    return [
        str(item["product_number"])
        for item in record.get("recommendations") or []
        if isinstance(item, dict) and item.get("product_number")
    ]


def _mean_cost(records: list[dict[str, Any]]) -> float | None:
    if not records:
        return None
    return _total_cost(records) / len(records)


def _cost_per_completed(
    records: list[dict[str, Any]],
    completed: list[dict[str, Any]],
) -> float | None:
    """Cost per usable reply.

    Total recorded cost, including spend on rejected replies, divided by
    turns that produced a usable reply.
    """
    if not completed:
        return None
    return _total_cost(records) / len(completed)


def _total_cost(records: list[dict[str, Any]]) -> float:
    return sum(float(record.get("cost_usd") or 0) for record in records)
