"""Dry-run call and cost estimate. It does not construct a provider client."""

from __future__ import annotations

from decimal import Decimal

from advisor.pipeline import (
    catalog_categories,
    catalog_property_values,
    format_products,
    format_property_catalog,
    render_prompt,
)
from advisor.product import Product
from evals.arms import Arm
from evals.gold import Question, category_counts
from evals.pricing import PriceList, call_cost

EXTRACT_OUTPUT_TOKENS = 250
ANSWER_OUTPUT_TOKENS = 350


def calls_for(question: Question) -> int:
    """Refuse and small_talk rows are one extract call. Every other row also answers.

    Retries are not included. small_talk is answered from the extract call.
    """
    if question.expected_behaviour in {"refuse", "small_talk"}:
        return 1
    return 2


def render_estimate(
    questions: list[Question],
    arms: tuple[Arm, ...],
    runs: int,
    prices: PriceList,
    products: list[Product],
) -> str:
    """Text for --dry-run. Prices keep the date they were retrieved."""
    extract_system = render_prompt(
        "extract_filters.md",
        categories=_bullet_list(catalog_categories(products)),
        property_catalog=format_property_catalog(catalog_property_values(products)),
    )
    answer_system = render_prompt(
        "answer.md",
        products=format_products(products[:5]),
        needs_clarification="false",
    )
    calls: dict[str, int] = {}
    cost: dict[str, Decimal] = {}
    retrieved: dict[str, str] = {}
    for arm in arms:
        calls[arm.provider] = calls.get(arm.provider, 0)
        cost[arm.provider] = cost.get(arm.provider, Decimal(0))
        retrieved[arm.provider] = prices.models[arm.model].retrieved
        for question in questions:
            message_tokens = _tokens(_message_text(question))
            extract_in = _tokens(extract_system) + message_tokens
            cost[arm.provider] += call_cost(
                prices, arm.model, extract_in, EXTRACT_OUTPUT_TOKENS
            )
            calls[arm.provider] += 1
            if calls_for(question) == 2:
                answer_in = _tokens(answer_system) + message_tokens
                cost[arm.provider] += call_cost(
                    prices, arm.model, answer_in, ANSWER_OUTPUT_TOKENS
                )
                calls[arm.provider] += 1
    for provider in calls:
        calls[provider] *= runs
        cost[provider] *= runs
    lines = [
        "Dry run. No requests were sent.",
        "",
        "Prices:",
        *_price_lines(prices, [arm.model for arm in arms]),
    ]
    if prices.fx is not None:
        lines.append(
            f"- fx: 1 EUR = {prices.fx.eur_usd} USD, retrieved {prices.fx.retrieved}"
        )
    lines.extend(
        [
            "",
            "The estimate uses expected behaviour: a refuse or small_talk row is "
            "one call and every other row is two. Retries are not included. "
            "Input tokens are "
            "len(prompt) // 4. Output tokens are "
            f"{EXTRACT_OUTPUT_TOKENS} for extraction and {ANSWER_OUTPUT_TOKENS} for "
            "the answer. The answer prompt is sized with the first 5 catalog products, "
            "not with retrieved products. Tool schemas are not included.",
            "",
            f"Questions: {len(questions)}",
            f"Runs: {runs}",
            "Categories: "
            + ", ".join(f"{name} {count}" for name, count in category_counts(questions)),
            "Arms: " + ", ".join(f"{arm.name} ({arm.model})" for arm in arms),
            "",
            "Calls:",
        ]
    )
    for provider in _providers(arms):
        lines.append(f"  {provider}: {calls[provider]}")
    lines.extend(["", "Estimated cost:"])
    for provider in _providers(arms):
        amount = cost[provider]
        lines.append(
            f"  {provider}: ${_money(amount)}  (prices retrieved {retrieved[provider]})"
        )
    return "\n".join(lines)


def _price_lines(prices: PriceList, model_ids: list[str]) -> list[str]:
    lines: list[str] = []
    seen: set[str] = set()
    for model_id in model_ids:
        if model_id in seen:
            continue
        seen.add(model_id)
        model = prices.models[model_id]
        symbol = "$" if model.currency == "USD" else "€"
        for index, tier in enumerate(model.tiers):
            if tier.max_input_tokens is None and len(model.tiers) == 1:
                band = "any input length"
            elif tier.max_input_tokens is None:
                previous = model.tiers[index - 1].max_input_tokens
                band = f"above {previous} input tokens"
            else:
                band = f"up to {tier.max_input_tokens} input tokens"
            lines.append(
                f"- {model_id}: {symbol}{tier.input_per_mtok} in / "
                f"{symbol}{tier.output_per_mtok} out per 1M tokens, {band}, "
                f"retrieved {model.retrieved}"
            )
    return lines


def _providers(arms: tuple[Arm, ...]) -> list[str]:
    seen: list[str] = []
    for arm in arms:
        if arm.provider not in seen:
            seen.append(arm.provider)
    return seen


def _message_text(question: Question) -> str:
    return "\n".join(content for _, content in question.messages)


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _bullet_list(items: list[str]) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"- {item}" for item in items)


def _money(amount: Decimal) -> str:
    return f"{amount.quantize(Decimal('0.000001')):.6f}"
