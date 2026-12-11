"""Hand-maintained model prices. The source file is never written.

Adapted from shopware-datasheet-agent evals/pricing.py. EUR amounts are
converted to USD with the fx rate stored beside them.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import yaml


class PricingError(ValueError):
    """Raised when the pricing file is missing a model or a tier."""


@dataclass(frozen=True)
class Tier:
    max_input_tokens: int | None
    input_per_mtok: Decimal
    output_per_mtok: Decimal


@dataclass(frozen=True)
class ModelPrice:
    currency: str
    source_url: str
    retrieved: str
    tiers: tuple[Tier, ...]


@dataclass(frozen=True)
class FxRate:
    eur_usd: Decimal
    source: str
    source_url: str
    retrieved: str


@dataclass(frozen=True)
class PriceList:
    source_url: str
    retrieved: str
    currency: str
    models: dict[str, ModelPrice]
    path: Path
    fx: FxRate | None = None


def load_prices(path: Path) -> PriceList:
    """Read pricing.yaml. Does not modify the file."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise PricingError(f"Cannot read pricing file {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise PricingError(f"Pricing file {path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise PricingError(f"Pricing file {path} must contain a mapping.")
    source_url = _text(raw.get("source_url"), path, "source_url")
    retrieved = _retrieved(raw.get("retrieved"), path)
    currency = _currency(raw.get("currency"), path, "currency")
    models_raw = raw.get("models")
    if not isinstance(models_raw, dict) or not models_raw:
        raise PricingError(f"Pricing file {path} is missing models.")
    models = {
        str(name): _model_price(payload, path, str(name), currency, source_url, retrieved)
        for name, payload in models_raw.items()
    }
    if raw.get("melious") is not None:
        _load_melious(raw.get("melious"), path, models)
    fx = None if raw.get("fx") is None else _fx(raw.get("fx"), path)
    if any(model.currency == "EUR" for model in models.values()) and fx is None:
        raise PricingError(f"Pricing file {path} is missing fx.")
    return PriceList(
        source_url=source_url,
        retrieved=retrieved,
        currency=currency,
        models=models,
        path=path,
        fx=fx,
    )


def require_models(prices: PriceList, model_ids: set[str]) -> None:
    """Fail when an arm's model has no rates."""
    missing = sorted(model_ids - set(prices.models))
    if missing:
        raise PricingError(f"Pricing file {prices.path} is missing models: {', '.join(missing)}.")


def select_tier(model: ModelPrice, input_tokens: int) -> Tier:
    """Return the first tier whose limit covers this prompt."""
    for tier in model.tiers:
        if tier.max_input_tokens is None or input_tokens <= tier.max_input_tokens:
            return tier
    raise PricingError(f"No price tier covers {input_tokens} input tokens.")


def call_cost(prices: PriceList, model_id: str, input_tokens: int, output_tokens: int) -> Decimal:
    """USD for one call. EUR rates are multiplied by the fx eur_usd rate."""
    if model_id not in prices.models:
        raise PricingError(f"Pricing file {prices.path} is missing model {model_id}.")
    model = prices.models[model_id]
    tier = select_tier(model, input_tokens)
    amount = (
        Decimal(input_tokens) * tier.input_per_mtok + Decimal(output_tokens) * tier.output_per_mtok
    ) / Decimal(1_000_000)
    if model.currency == "USD":
        return amount
    if model.currency == "EUR":
        if prices.fx is None:
            raise PricingError(f"Pricing file {prices.path} is missing fx.")
        return amount * prices.fx.eur_usd
    raise PricingError(f"Pricing file {prices.path} model {model_id} currency is unknown.")


def prepare_prices(source: Path, run_dir: Path, model_ids: set[str]) -> PriceList:
    """Load rates and copy them into the run directory.

    An existing snapshot is reused so a resumed run keeps its prices.
    The source file is only read.
    """
    snapshot = run_dir / "pricing.yaml"
    if snapshot.is_file():
        prices = load_prices(snapshot)
        require_models(prices, model_ids)
        return prices
    prices = load_prices(source)
    require_models(prices, model_ids)
    run_dir.mkdir(parents=True, exist_ok=True)
    snapshot.write_bytes(source.read_bytes())
    return prices


def _model_price(
    payload: Any,
    path: Path,
    model_id: str,
    default_currency: str,
    default_source: str,
    default_retrieved: str,
) -> ModelPrice:
    if not isinstance(payload, dict):
        raise PricingError(f"Pricing file {path} model {model_id} must be a mapping.")
    currency = default_currency
    source = default_source
    retrieved = default_retrieved
    if payload.get("currency") is not None:
        currency = _currency(payload.get("currency"), path, f"{model_id} currency")
    if payload.get("source_url") is not None:
        source = _text(payload.get("source_url"), path, f"{model_id} source_url")
    if payload.get("retrieved") is not None:
        retrieved = _retrieved(payload.get("retrieved"), path, f"{model_id} retrieved")
    return ModelPrice(
        currency=currency,
        source_url=source,
        retrieved=retrieved,
        tiers=_tiers(payload, path, model_id),
    )


def _load_melious(block: Any, path: Path, models: dict[str, ModelPrice]) -> None:
    if not isinstance(block, dict):
        raise PricingError(f"Pricing file {path} melious must be a mapping.")
    source = _text(block.get("source_url"), path, "melious.source_url")
    retrieved = _retrieved(block.get("retrieved"), path, "melious.retrieved")
    currency = _currency(block.get("currency"), path, "melious.currency")
    nested = block.get("models")
    if not isinstance(nested, dict) or not nested:
        raise PricingError(f"Pricing file {path} melious is missing models.")
    for name, payload in nested.items():
        model_id = str(name)
        if model_id in models:
            raise PricingError(f"Pricing file {path} lists {model_id} more than once.")
        models[model_id] = _model_price(payload, path, model_id, currency, source, retrieved)


def _fx(value: Any, path: Path) -> FxRate:
    if not isinstance(value, dict):
        raise PricingError(f"Pricing file {path} fx must be a mapping.")
    return FxRate(
        eur_usd=_positive_decimal(value.get("eur_usd"), path, "fx.eur_usd"),
        source=_text(value.get("source"), path, "fx.source"),
        source_url=_text(value.get("source_url"), path, "fx.source_url"),
        retrieved=_retrieved(value.get("retrieved"), path, "fx.retrieved"),
    )


def _tiers(payload: dict[str, Any], path: Path, model_id: str) -> tuple[Tier, ...]:
    tiers_raw = payload.get("tiers")
    if not isinstance(tiers_raw, list) or not tiers_raw:
        raise PricingError(f"Pricing file {path} model {model_id} needs a tier list.")
    tiers: list[Tier] = []
    for index, tier in enumerate(tiers_raw, start=1):
        if not isinstance(tier, dict):
            raise PricingError(
                f"Pricing file {path} model {model_id} tier {index} must be a mapping."
            )
        limit = tier.get("max_input_tokens")
        bad_limit = limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 0
        )
        if bad_limit:
            raise PricingError(
                f"Pricing file {path} model {model_id} max_input_tokens "
                "must be a positive integer or null."
            )
        tiers.append(
            Tier(
                max_input_tokens=None if limit is None else limit,
                input_per_mtok=_rate(tier.get("input"), path, model_id, "input"),
                output_per_mtok=_rate(tier.get("output"), path, model_id, "output"),
            )
        )
    return tuple(tiers)


def _rate(value: Any, path: Path, model_id: str, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PricingError(f"Pricing file {path} model {model_id} {name} must be a number.")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise PricingError(
            f"Pricing file {path} model {model_id} {name} must be a number."
        ) from exc


def _positive_decimal(value: Any, path: Path, name: str) -> Decimal:
    amount = _decimal(value, path, name)
    if amount <= 0:
        raise PricingError(f"Pricing file {path} {name} must be positive.")
    return amount


def _decimal(value: Any, path: Path, name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise PricingError(f"Pricing file {path} {name} must be a number.")
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise PricingError(f"Pricing file {path} {name} must be a number.") from exc


def _text(value: Any, path: Path, name: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise PricingError(f"Pricing file {path} {name} must be a non-empty string.")


def _currency(value: Any, path: Path, name: str) -> str:
    text = _text(value, path, name)
    if text not in {"USD", "EUR"}:
        raise PricingError(f"Pricing file {path} {name} must be USD or EUR.")
    return text


def _retrieved(value: Any, path: Path, name: str = "retrieved") -> str:
    if isinstance(value, dt.datetime):
        return value.date().isoformat()
    if isinstance(value, dt.date):
        return value.isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise PricingError(f"Pricing file {path} {name} must be a date.")
