"""Judge stored advisor replies with claude-sonnet-5-5 at temperature 0.

The judge is not an arm. Its request sends temperature 0 and does not send
output_config.effort. --dry-run prints the call count and estimated cost
and does not construct a provider client.
"""

from __future__ import annotations

import argparse
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from advisor import REPO_ROOT
from advisor.llm import LLMClient, LLMResult, ModelError, ProviderError
from advisor.pipeline import render_prompt
from advisor.product import Product
from advisor.source import JsonSource, read_env_file
from evals.arms import JudgeConfig, load_arms
from evals.gold import Question, load_questions
from evals.pricing import PriceList, call_cost, load_prices
from evals.run_eval import load_records

JUDGE_OUTPUT_TOKENS = 40
JUDGE_USER_MESSAGE = "Judge this shop-assistant reply."


class JudgeVerdict(BaseModel):
    """The judge's decision for one stored reply."""

    reason: str = Field(min_length=1)
    quality: str = Field(pattern="^(pass|fail)$")
    refused: bool

    @field_validator("reason", mode="before")
    @classmethod
    def reason_is_text(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Judge stored advisor replies. Not an arm.")
    parser.add_argument("--dry-run", action="store_true", help="Print the estimate and exit.")
    parser.add_argument("--run-id", required=True, help="Directory name under evals/runs.")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    _arms, judge = load_arms(root / "evals" / "arms.yaml")
    _require_temperature_zero(judge)
    questions = {
        question.id: question
        for question in load_questions(root / "evals" / "golden_set.jsonl")
    }
    records = _load_run(root, args.run_id)
    products = {product.product_number: product for product in JsonSource().load_products()}
    pending = [
        record
        for record in records
        if _judgeable(record) and not _already_judged(root, args.run_id, record)
    ]
    prices = _prices(root, args.run_id)
    if args.dry_run:
        print(render_dry_run(judge, pending, questions, products, prices))
        return
    from advisor.anthropic_client import AnthropicClient

    client = AnthropicClient(
        _api_key(root),
        judge.model,
        send_effort=False,
        temperature=0,
    )
    try:
        _judge_pending(root, args.run_id, client, pending, questions, products, prices)
    finally:
        client.close()


def judge_tool_schema() -> dict[str, Any]:
    """Strict tool schema for the judge. It is not the advisor answer schema."""
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "reason": {
                "type": "string",
                "description": "One sentence explaining the verdict.",
            },
            "quality": {"type": "string", "enum": ["pass", "fail"]},
            "refused": {"type": "boolean"},
        },
        "required": ["reason", "quality", "refused"],
    }


def judge_record(
    client: LLMClient,
    record: dict[str, Any],
    question: Question,
    products: dict[str, Product],
) -> LLMResult[JudgeVerdict]:
    """Ask the judge about one stored reply. The caller supplies the client."""
    system = render_case(record, question, products)
    return client.complete(
        [{"role": "user", "content": JUDGE_USER_MESSAGE}],
        JudgeVerdict,
        judge_tool_schema(),
        system=system,
    )


def render_case(
    record: dict[str, Any],
    question: Question,
    products: dict[str, Product],
) -> str:
    """Fill the judge prompt. The template has no golden question text."""
    return render_prompt(
        "judge.md",
        conversation=_conversation(question),
        answer=str(record.get("answer") or ""),
        recommendations=_recommendations(record, products),
        retrieved_products=_retrieved(record, products),
        expected_behaviour=question.expected_behaviour,
    )


def render_dry_run(
    judge: JudgeConfig,
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    prices: PriceList,
) -> str:
    """Text for --dry-run. One call per judgeable row that is not stored yet."""
    model_price = prices.models[judge.model]
    calls = 0
    total = Decimal(0)
    for record in records:
        question = questions[str(record["question_id"])]
        system = render_case(record, question, products)
        prompt_tokens = (len(system) + len(JUDGE_USER_MESSAGE)) // 4
        total += call_cost(prices, judge.model, prompt_tokens, JUDGE_OUTPUT_TOKENS)
        calls += 1
    tier = model_price.tiers[0]
    return "\n".join(
        [
            "Judge dry run. No requests were sent.",
            f"Model: {judge.model}",
            "Temperature: 0",
            "output_config.effort: not sent",
            (
                f"- {judge.model}: ${tier.input_per_mtok} in / ${tier.output_per_mtok} out "
                f"per 1M tokens, retrieved {model_price.retrieved}"
            ),
            f"Calls: {calls}",
            f"Estimated cost: ${total:.6f}  (prices retrieved {model_price.retrieved})",
        ]
    )


def _judge_pending(
    root: Path,
    run_id: str,
    client: LLMClient,
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
    prices: PriceList,
) -> None:
    path = _judgements_path(root, run_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Pending judgements: {len(records)}")
    for record in records:
        question = questions[str(record["question_id"])]
        try:
            result = judge_record(client, record, question, products)
        except (ModelError, ProviderError) as exc:
            row = _error_row(record, exc)
        else:
            row = _success_row(record, result, prices)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {path}")


def _success_row(
    record: dict[str, Any],
    result: LLMResult[JudgeVerdict],
    prices: PriceList,
) -> dict[str, Any]:
    cost = call_cost(prices, result.model, result.input_tokens, result.output_tokens)
    return {
        "question_id": record["question_id"],
        "arm": record["arm"],
        "run": record["run"],
        "reason": result.value.reason,
        "quality": result.value.quality,
        "refused": result.value.refused,
        "model": result.model,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_seconds": result.latency_seconds,
        "cost_usd": f"{cost:.8f}",
        "model_error": None,
        "provider_error": None,
    }


def _error_row(record: dict[str, Any], exc: Exception) -> dict[str, Any]:
    from advisor.llm import ProviderError

    provider_error = str(exc) if isinstance(exc, ProviderError) else None
    model_error = None if provider_error else str(exc)
    return {
        "question_id": record["question_id"],
        "arm": record["arm"],
        "run": record["run"],
        "reason": None,
        "quality": None,
        "refused": None,
        "model_error": model_error,
        "provider_error": provider_error,
    }


def _conversation(question: Question) -> str:
    return "\n".join(f"{role}: {content}" for role, content in question.messages)


def _recommendations(record: dict[str, Any], products: dict[str, Product]) -> str:
    items = record.get("recommendations") or []
    if not items:
        return "(none)"
    lines: list[str] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        number = str(item.get("product_number") or "")
        product = products.get(number)
        name = product.name if product is not None else ""
        lines.append(
            f"- {number} {name}; category {item.get('category')}; "
            f"price {item.get('price')}; stock {item.get('stock')}"
        )
    return "\n".join(lines) if lines else "(none)"


def _retrieved(record: dict[str, Any], products: dict[str, Product]) -> str:
    """Name, gross price, stock, and properties for each retrieved product."""
    blocks: list[str] = []
    for number in record.get("retrieved_numbers") or []:
        product = products.get(str(number))
        if product is None:
            blocks.append(f"product_number: {number}\n(not in the catalog)")
            continue
        properties = ", ".join(
            f"{name}: {product.properties[name]}" for name in sorted(product.properties)
        )
        status = "in stock" if product.stock > 0 else "out of stock"
        blocks.append(
            "\n".join(
                [
                    f"product_number: {product.product_number}",
                    f"name: {product.name}",
                    f"price: €{product.price_gross:.2f}",
                    f"stock: {product.stock} {status}",
                    f"properties: {properties or '(none)'}",
                ]
            )
        )
    if not blocks:
        return "(none)"
    return "\n\n".join(blocks)


def _judgeable(record: dict[str, Any]) -> bool:
    return not record.get("provider_error") and not record.get("model_error")


def _already_judged(root: Path, run_id: str, record: dict[str, Any]) -> bool:
    key = (str(record["question_id"]), str(record["arm"]), int(record["run"]))
    return key in _judged_keys(root, run_id)


def _judged_keys(root: Path, run_id: str) -> set[tuple[str, str, int]]:
    path = _judgements_path(root, run_id)
    keys: set[tuple[str, str, int]] = set()
    for row in load_records(path):
        keys.add((str(row["question_id"]), str(row["arm"]), int(row["run"])))
    return keys


def _judgements_path(root: Path, run_id: str) -> Path:
    return root / "evals" / "runs" / run_id / "judgements.jsonl"


def _load_run(root: Path, run_id: str) -> list[dict[str, Any]]:
    path = root / "evals" / "runs" / run_id / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    records = load_records(path)
    if not records:
        raise SystemExit(f"{path} has no rows.")
    return records


def _prices(root: Path, run_id: str) -> PriceList:
    snapshot = root / "evals" / "runs" / run_id / "pricing.yaml"
    path = snapshot if snapshot.is_file() else root / "evals" / "pricing.yaml"
    return load_prices(path)


def _api_key(root: Path) -> str:
    env = read_env_file(root / ".env")
    key = env.get("ANTHROPIC_API_KEY", "")
    if not key:
        raise SystemExit("ANTHROPIC_API_KEY is missing from .env.")
    return key


def _require_temperature_zero(judge: JudgeConfig) -> None:
    if judge.provider != "anthropic":
        raise SystemExit("The judge must use the Anthropic provider.")
    if judge.temperature != 0:
        raise SystemExit("The judge temperature in arms.yaml must be 0.")


if __name__ == "__main__":
    main()
