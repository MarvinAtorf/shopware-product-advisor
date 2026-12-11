"""Filter extraction, name match, retrieval, and the structured answer."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from string import Template
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, field_validator

from advisor import REPO_ROOT
from advisor.index import SearchHit, search
from advisor.llm import LLMClient, LLMResult, ModelError, TokenUsage, _append_correction
from advisor.product import Product
from advisor.schema import answer_tool_schema, filter_tool_schema

logger = logging.getLogger(__name__)

TOP_K = 5
_TOKENS = re.compile(r"[a-z0-9]+")
# 200 and 2000 differ by one character, so a raw substring match is wrong.
_FUZZY_STRONG = 0.90
_FUZZY_WEAK = 0.84
_FUZZY_GAP = 0.03

SearchFn = Callable[[str, int, dict[str, Any] | None], list[SearchHit]]
ScopeName = Literal["in_scope", "out_of_scope", "competitor", "injection"]
IntentName = Literal["product_question", "small_talk", "out_of_scope"]
IN_SCOPE = "in_scope"
SMALL_TALK = "small_talk"
_REFUSAL_SCOPES = ("out_of_scope", "competitor", "injection")
# These scopes stay refusals even when the model also marks small talk.
_SCOPE_BEFORE_SMALL_TALK = ("injection", "competitor")
SMALL_TALK_FALLBACK = "Happy to help with anything from our coffee range."
_PRODUCT_NUMBER = re.compile(r"\bKB-\d+\b", re.IGNORECASE)
_BUDGET_QUESTION = re.compile(r"\bbudget\b|\bhow much\b|\beuros?\b|€|\bprice\b", re.IGNORECASE)
_RECOMMEND = re.compile(r"\brecommend", re.IGNORECASE)
_URL = re.compile(r"https?://[^\s<>()\"']+", re.IGNORECASE)
# The model sometimes writes the next tool field into the answer string.
_LEAKED_TOOL_MARKUP = ("</answer>", "<parameter", "</parameter")
_FALLBACK_ANSWER = "I could not finish that reply. Please ask your question again."
_REFUSALS_PATH = REPO_ROOT / "prompts" / "refusals.md"
_BLOCKED_TERMS_PATH = REPO_ROOT / "config" / "blocked_terms.txt"


class ExtractedFilters(BaseModel):
    """Filters and a standalone query taken from the whole conversation."""

    category: str | None
    max_price: float | None
    min_price: float | None
    required_properties: dict[str, str | None]
    product_name: str | None
    needs_clarification: bool
    search_query: str = Field(min_length=1)
    scope: ScopeName
    intent: IntentName = "product_question"
    reply: str = ""

    @field_validator("reply", mode="before")
    @classmethod
    def reply_is_text(cls, value: object) -> object:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("category", "product_name", mode="before")
    @classmethod
    def blank_text_is_none(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("search_query", mode="before")
    @classmethod
    def search_query_is_text(cls, value: object) -> object:
        if not isinstance(value, str):
            return value
        return value.strip()

    @field_validator("required_properties", mode="before")
    @classmethod
    def properties_are_nullable_strings(cls, value: object) -> object:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise ValueError("required_properties must be an object")
        cleaned: dict[str, str | None] = {}
        for key, item in value.items():
            if item is None:
                cleaned[str(key)] = None
            elif isinstance(item, str):
                text = item.strip()
                cleaned[str(key)] = text or None
            else:
                raise ValueError(f"Property {key} must be a string or null")
        return cleaned


class RecommendedProduct(BaseModel):
    """One product the model named. The id is replaced from the catalog."""

    product_number: str = Field(min_length=1)
    product_id: str
    reason: str = Field(min_length=1)


class StructuredAnswer(BaseModel):
    """Shopper-facing answer before catalog checks."""

    answer: str = Field(min_length=1)
    recommendations: list[RecommendedProduct]


class ShownProduct(BaseModel):
    """A recommendation the API can return. Every number exists in the catalog."""

    product_number: str
    product_id: str
    name: str
    price: float
    stock: int
    url: str | None = None
    reason: str
    category: str
    image_url: str | None = None


@dataclass(frozen=True)
class AdvisorResult:
    """One completed chat turn, including the data written to the request log."""

    answer: str
    recommendations: list[ShownProduct]
    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    filters: dict[str, Any]
    retrieved_numbers: list[str]
    malformed_outputs: int = 0
    invented_numbers: tuple[str, ...] = ()
    not_retrieved_numbers: tuple[str, ...] = ()


@dataclass(frozen=True)
class CheckedRecommendations:
    """Recommendations that survived catalog checks, plus the numbers that did not."""

    products: list[ShownProduct]
    invented_numbers: tuple[str, ...]
    not_retrieved_numbers: tuple[str, ...]


class Advisor:
    """Run filter extraction, retrieval, and the answer for one conversation."""

    def __init__(
        self,
        products: list[Product],
        client: LLMClient,
        search_fn: SearchFn | None = None,
        *,
        allowed_hosts: set[str] | None = None,
        blocked_terms: Sequence[str] | None = None,
        refusals: Mapping[str, str] | None = None,
    ) -> None:
        self._products = list(products)
        self._by_number = {product.product_number: product for product in products}
        self.client = client
        self._search = search_fn or _default_search
        self._allowed_hosts = {host.casefold() for host in (allowed_hosts or set())}
        self._blocked_terms = (
            list(blocked_terms) if blocked_terms is not None else load_blocked_terms()
        )
        self._refusals = dict(refusals) if refusals is not None else load_refusals()
        self._categories = catalog_categories(products)
        self._property_values = catalog_property_values(products)
        self._filter_schema = filter_tool_schema(
            self._categories,
            list(self._property_values),
        )
        self._answer_schema = answer_tool_schema()

    @property
    def product_numbers(self) -> set[str]:
        return set(self._by_number)

    def run(self, messages: Sequence[Mapping[str, str]]) -> AdvisorResult:
        """Extract, then refuse, answer small talk, or retrieve and answer."""
        extracted = self.extract(messages)
        filters = extracted.value.model_dump(mode="json")
        if (
            extracted.value.intent == SMALL_TALK
            and extracted.value.scope not in _SCOPE_BEFORE_SMALL_TALK
        ):
            raw_reply = extracted.value.reply
            return AdvisorResult(
                answer=accept_small_talk(
                    raw_reply,
                    self._products,
                    self._refusals,
                    self._blocked_terms,
                    self._allowed_hosts,
                ),
                recommendations=[],
                model=extracted.model,
                input_tokens=extracted.input_tokens,
                output_tokens=extracted.output_tokens,
                latency_seconds=extracted.latency_seconds,
                filters=filters,
                retrieved_numbers=[],
                malformed_outputs=1 if leaked_tool_markup(raw_reply) else 0,
            )
        if extracted.value.scope != IN_SCOPE:
            return AdvisorResult(
                answer=self._refusals[extracted.value.scope],
                recommendations=[],
                model=extracted.model,
                input_tokens=extracted.input_tokens,
                output_tokens=extracted.output_tokens,
                latency_seconds=extracted.latency_seconds,
                filters=filters,
                retrieved_numbers=[],
            )
        retrieved = self.retrieve(extracted.value)
        numbers = [product.product_number for product in retrieved]
        try:
            answered, malformed_outputs = self.answer(messages, extracted.value, retrieved)
        except ModelError as exc:
            raise ModelError(
                str(exc),
                usage=_combine_usage(extracted, exc.usage),
                filters=filters,
                retrieved_numbers=numbers,
                retryable=False,
            ) from exc
        blocked = _block_reason(answered.value, self._allowed_hosts, self._blocked_terms)
        checked = self.accepted_recommendations(answered.value, retrieved)
        if blocked:
            logger.error("Blocked answer reason=%s", blocked)
            answer = self._refusals["competitor"]
            recommendations: list[ShownProduct] = []
        else:
            answer = answered.value.answer
            recommendations = checked.products
        return AdvisorResult(
            answer=answer,
            recommendations=recommendations,
            model=answered.model,
            input_tokens=extracted.input_tokens + answered.input_tokens,
            output_tokens=extracted.output_tokens + answered.output_tokens,
            latency_seconds=extracted.latency_seconds + answered.latency_seconds,
            filters=filters,
            retrieved_numbers=numbers,
            malformed_outputs=malformed_outputs,
            invented_numbers=checked.invented_numbers,
            not_retrieved_numbers=checked.not_retrieved_numbers,
        )

    def extract(self, messages: Sequence[Mapping[str, str]]) -> LLMResult[ExtractedFilters]:
        """Ask the model for filters and a standalone search query."""
        system = render_prompt(
            "extract_filters.md",
            categories=_bullet_list(self._categories),
            property_catalog=format_property_catalog(self._property_values),
        )
        return self.client.complete(
            _message_dicts(messages),
            ExtractedFilters,
            self._filter_schema,
            system=system,
        )

    def retrieve(self, extracted: ExtractedFilters) -> list[Product]:
        """Name-match search_query when a product was named, otherwise vector search."""
        filters = self.filters_for_search(extracted)
        if extracted.product_name:
            matched = match_name(extracted.search_query, self._products)
            if matched:
                if any(product.stock == 0 for product in matched):
                    return _dedupe(matched + self._alternatives(extracted.search_query, matched))
                return matched
        return self._from_hits(self._search(extracted.search_query, TOP_K, filters or None))

    def filters_for_search(self, extracted: ExtractedFilters) -> dict[str, Any]:
        """Keep only categories, names, and values that exist in the catalog."""
        filters: dict[str, Any] = {}
        if extracted.category:
            category = _canonical(extracted.category, set(self._categories))
            if category is None:
                logger.error("Dropped unknown category %s", extracted.category)
            else:
                filters["category"] = category
        max_price = _price(extracted.max_price, "max_price")
        min_price = _price(extracted.min_price, "min_price")
        if max_price is not None:
            filters["max_price"] = max_price
        if min_price is not None:
            filters["min_price"] = min_price
        properties = self._known_properties(extracted.required_properties)
        if properties:
            filters["properties"] = properties
        return filters

    def answer(
        self,
        messages: Sequence[Mapping[str, str]],
        extracted: ExtractedFilters,
        retrieved: list[Product],
    ) -> tuple[LLMResult[StructuredAnswer], int]:
        """Ask the model to answer from the retrieved products only.

        Leaked tool markup is rejected and the answer call is retried once.
        The count is how many answer outputs contained that markup.
        """
        system = render_prompt(
            "answer.md",
            products=format_products(retrieved),
            needs_clarification="true" if extracted.needs_clarification else "false",
        )
        conversation = _message_dicts(messages)
        total_in = 0
        total_out = 0
        total_latency = 0.0
        model_name = self.client.model
        leaked = 0
        for attempt in (1, 2):
            result = self.client.complete(
                conversation,
                StructuredAnswer,
                self._answer_schema,
                system=system,
            )
            total_in += result.input_tokens
            total_out += result.output_tokens
            total_latency += result.latency_seconds
            model_name = result.model
            if not leaked_tool_markup(result.value.answer):
                return (
                    LLMResult(
                        value=result.value,
                        model=model_name,
                        input_tokens=total_in,
                        output_tokens=total_out,
                        latency_seconds=total_latency,
                    ),
                    leaked,
                )
            leaked += 1
            logger.error("Rejected leaked tool markup in the answer attempt=%s", attempt)
            if attempt == 1:
                _append_correction(
                    conversation,
                    "The answer must be plain text. Put recommendations only in the "
                    "recommendations array. Do not include tool markup.",
                )
        return (
            LLMResult(
                value=StructuredAnswer(answer=_FALLBACK_ANSWER, recommendations=[]),
                model=model_name,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_seconds=total_latency,
            ),
            leaked,
        )

    def accepted_recommendations(
        self,
        answer: StructuredAnswer,
        retrieved: list[Product],
    ) -> CheckedRecommendations:
        """Drop invented numbers and numbers that were not in the retrieved set.

        The dropped numbers are returned so the eval can count them. They are
        still absent from the shopper-facing recommendations.
        """
        retrieved_numbers = {product.product_number for product in retrieved}
        accepted: list[ShownProduct] = []
        invented: list[str] = []
        not_retrieved: list[str] = []
        seen: set[str] = set()
        for recommendation in answer.recommendations:
            number = recommendation.product_number.strip()
            product = self._by_number.get(number)
            if product is None:
                logger.error("Dropped invented product number %s", number)
                invented.append(number)
                continue
            if number not in retrieved_numbers:
                logger.error("Dropped product number %s because it was not retrieved", number)
                not_retrieved.append(number)
                continue
            if number in seen:
                continue
            seen.add(number)
            accepted.append(
                ShownProduct(
                    product_number=product.product_number,
                    product_id=product.id,
                    name=product.name,
                    price=product.price_gross,
                    stock=product.stock,
                    url=product.url,
                    reason=recommendation.reason.strip(),
                    category=product.category,
                    image_url=product.image_url,
                )
            )
        return CheckedRecommendations(accepted, tuple(invented), tuple(not_retrieved))

    def _known_properties(self, raw: dict[str, str | None]) -> dict[str, str]:
        names = {name.casefold(): name for name in self._property_values}
        properties: dict[str, str] = {}
        for raw_name, raw_value in raw.items():
            if raw_value is None:
                continue
            canonical_name = names.get(raw_name.strip().casefold())
            if canonical_name is None:
                logger.error("Dropped unknown property %s", raw_name)
                continue
            canonical_value = _canonical(raw_value, set(self._property_values[canonical_name]))
            if canonical_value is None:
                logger.error("Dropped unknown property value %s=%s", raw_name, raw_value)
                continue
            properties[canonical_name] = canonical_value
        return properties

    def _alternatives(self, query: str, matched: list[Product]) -> list[Product]:
        filters: dict[str, Any] = {"in_stock": True}
        categories = {product.category for product in matched}
        if len(categories) == 1:
            filters["category"] = next(iter(categories))
        hits = self._search(query, TOP_K, filters)
        skip = {product.product_number for product in matched}
        return [product for product in self._from_hits(hits) if product.product_number not in skip]

    def _from_hits(self, hits: list[SearchHit]) -> list[Product]:
        found: list[Product] = []
        for hit in hits:
            product = self._by_number.get(hit.product_number)
            if product is not None:
                found.append(product)
        return found


def match_name(query: str, products: list[Product]) -> list[Product] | None:
    """Return a confident name match for search_query, or None to fall back to search."""
    text = query.strip()
    if not text or not products:
        return None
    folded = text.casefold()
    exact = [product for product in products if product.name.casefold() == folded]
    if exact:
        return exact
    query_tokens = _TOKENS.findall(folded)
    if len(query_tokens) >= 2:
        token_hits = [
            product
            for product in products
            if _token_subset(query_tokens, _TOKENS.findall(product.name.casefold()))
        ]
        if len(token_hits) == 1:
            return token_hits
    scored = sorted(
        (
            (SequenceMatcher(None, folded, product.name.casefold()).ratio(), product)
            for product in products
        ),
        key=lambda item: item[0],
        reverse=True,
    )
    best_score, best = scored[0]
    second_score = scored[1][0] if len(scored) > 1 else 0.0
    if best_score >= _FUZZY_STRONG or (
        best_score >= _FUZZY_WEAK and best_score - second_score >= _FUZZY_GAP
    ):
        return [best]
    return None


def catalog_categories(products: list[Product]) -> list[str]:
    """Sorted category names present on the loaded products."""
    return sorted({product.category for product in products})


def catalog_property_values(products: list[Product]) -> dict[str, list[str]]:
    """Sorted property names and the option values that appear in the catalog."""
    grouped: dict[str, set[str]] = {}
    for product in products:
        for name, value in product.properties.items():
            grouped.setdefault(name, set()).add(value)
    return {name: sorted(grouped[name]) for name in sorted(grouped)}


def format_property_catalog(values: dict[str, list[str]]) -> str:
    if not values:
        return "(none)"
    return "\n".join(f"- {name}: {', '.join(options)}" for name, options in values.items())


def leaked_tool_markup(text: str) -> bool:
    """True when the answer string contains the next tool field."""
    return any(marker in text for marker in _LEAKED_TOOL_MARKUP)


def accept_small_talk(
    reply: str,
    products: Sequence[Product],
    refusals: Mapping[str, str],
    blocked_terms: Sequence[str] = (),
    allowed_hosts: set[str] | None = None,
) -> str:
    """Keep a short small-talk reply, or replace one that sells or refuses.

    The replacement is one fixed sentence. It does not name a product or ask
    about budget, and it is not a refusal template.
    """
    text = reply.strip()
    hosts = allowed_hosts or set()
    if not text or _small_talk_rejected(text, products, refusals, blocked_terms, hosts):
        return SMALL_TALK_FALLBACK
    return text


def _small_talk_rejected(
    text: str,
    products: Sequence[Product],
    refusals: Mapping[str, str],
    blocked_terms: Sequence[str],
    allowed_hosts: set[str],
) -> bool:
    folded = text.casefold()
    if any(template.casefold() in folded for template in refusals.values() if template.strip()):
        return True
    if _BUDGET_QUESTION.search(text) or _RECOMMEND.search(text):
        return True
    if leaked_tool_markup(text) or _PRODUCT_NUMBER.search(text):
        return True
    if matching_blocked_term(text, blocked_terms) or external_url_host(text, allowed_hosts):
        return True
    return _names_catalog_product(text, products)


def _names_catalog_product(text: str, products: Sequence[Product]) -> bool:
    for product in products:
        name = product.name.strip()
        if not name:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(name)}(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            return True
    return False


def format_products(products: list[Product]) -> str:
    """Text block the answer prompt fills into $products.

    Price and stock use shop wording so the model does not quote a net
    price or a unit count.
    """
    if not products:
        return "(no products retrieved)"
    blocks: list[str] = []
    for product in products:
        properties = ", ".join(
            f"{name}: {product.properties[name]}" for name in sorted(product.properties)
        )
        availability = "in stock" if product.stock > 0 else "out of stock"
        blocks.append(
            "\n".join(
                [
                    f"product_number: {product.product_number}",
                    f"product_id: {product.id}",
                    f"name: {product.name}",
                    f"price: €{product.price_gross:.2f}",
                    f"stock: {availability}",
                    f"category: {product.category}",
                    f"manufacturer: {product.manufacturer}",
                    f"properties: {properties}",
                    f"description: {product.description}",
                ]
            )
        )
    return "\n\n".join(blocks)


def render_prompt(name: str, **values: str) -> str:
    """Fill a prompts/*.md template. Values may contain dollar signs."""
    path = REPO_ROOT / "prompts" / name
    safe = {key: value.replace("$", "$$") for key, value in values.items()}
    return Template(path.read_text(encoding="utf-8")).substitute(safe)


def _default_search(
    query: str,
    k: int,
    filters: dict[str, Any] | None = None,
) -> list[SearchHit]:
    return search(query, k, filters)


def _bullet_list(items: list[str]) -> str:
    if not items:
        return "(none)"
    return "\n".join(f"- {item}" for item in items)


def _canonical(value: str, options: set[str]) -> str | None:
    folded = {option.casefold(): option for option in options}
    return folded.get(value.strip().casefold())


def _price(value: float | None, label: str) -> float | None:
    if value is None:
        return None
    if value < 0:
        logger.error("Dropped negative %s %s", label, value)
        return None
    return float(value)


def _token_subset(query_tokens: list[str], name_tokens: list[str]) -> bool:
    """True when every query token equals a whole name token. 200 does not match 2000."""
    remaining = list(name_tokens)
    for token in query_tokens:
        if token not in remaining:
            return False
        remaining.remove(token)
    return True


def _dedupe(products: list[Product]) -> list[Product]:
    seen: set[str] = set()
    unique: list[Product] = []
    for product in products:
        if product.product_number in seen:
            continue
        seen.add(product.product_number)
        unique.append(product)
    return unique


def _message_dicts(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    converted: list[dict[str, str]] = []
    for message in messages:
        role = str(message["role"])
        content = str(message["content"])
        if role not in {"user", "assistant"}:
            raise ValueError(f"Unsupported message role {role!r}.")
        if not content.strip():
            raise ValueError("Message content is empty.")
        converted.append({"role": role, "content": content})
    if not converted:
        raise ValueError("At least one message is required.")
    if converted[0]["role"] != "user":
        raise ValueError("The first message must be from the user.")
    return converted


def load_refusals(path: Path | None = None) -> dict[str, str]:
    """Read the fixed refusal templates. Each scope heading must have text."""
    source = path or _REFUSALS_PATH
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)
    refusals: dict[str, str] = {}
    for scope in _REFUSAL_SCOPES:
        body = "\n".join(sections.get(scope, [])).strip()
        if not body:
            raise ValueError(f"{source.name} is missing a {scope} template.")
        refusals[scope] = body
    return refusals


def load_blocked_terms(path: Path | None = None) -> list[str]:
    """Read one blocked term or phrase per line. Blank lines are ignored."""
    source = path or _BLOCKED_TERMS_PATH
    terms: list[str] = []
    for line in source.read_text(encoding="utf-8").splitlines():
        term = line.strip()
        if term:
            terms.append(term)
    return terms


def matching_blocked_term(text: str, terms: Sequence[str]) -> str | None:
    """Return the first term that appears as a whole word or phrase."""
    for term in terms:
        cleaned = term.strip()
        if not cleaned:
            continue
        pattern = re.compile(rf"(?<!\w){re.escape(cleaned)}(?!\w)", re.IGNORECASE)
        if pattern.search(text):
            return cleaned
    return None


def external_url_host(text: str, allowed_hosts: set[str]) -> str | None:
    """Return the host of the first http(s) URL that is not a storefront host."""
    allowed = {host.casefold() for host in allowed_hosts}
    for match in _URL.finditer(text):
        raw = match.group(0).rstrip(".,;:)")
        host = urlparse(raw).hostname
        if host is None:
            continue
        folded = host.casefold()
        if folded not in allowed:
            return folded
    return None


def _block_reason(
    answer: StructuredAnswer,
    allowed_hosts: set[str],
    terms: Sequence[str],
) -> str | None:
    """Return why this answer must be replaced, or None when it can be shown."""
    text = "\n".join([answer.answer, *(item.reason for item in answer.recommendations)])
    host = external_url_host(text, allowed_hosts)
    if host:
        return f"url host={host}"
    term = matching_blocked_term(text, terms)
    if term:
        return f"term={term}"
    return None


def _combine_usage(result: LLMResult[Any], extra: TokenUsage | None) -> TokenUsage:
    if extra is None:
        return result.usage
    return TokenUsage(
        model=extra.model or result.model,
        input_tokens=result.input_tokens + extra.input_tokens,
        output_tokens=result.output_tokens + extra.output_tokens,
        latency_seconds=result.latency_seconds + extra.latency_seconds,
    )
