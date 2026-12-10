"""POST /chat for the storefront widget."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from contextlib import asynccontextmanager
from typing import Literal
from urllib.parse import urlparse

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

from advisor.index import ensure_index
from advisor.llm import DEFAULT_MODEL, ModelError, ProviderError, client_for_model
from advisor.pipeline import Advisor, AdvisorResult, ShownProduct
from advisor.source import JsonSource, ShopwareSource, read_env_file

logger = logging.getLogger(__name__)


class ChatMessage(BaseModel):
    """One turn from the widget. The widget sends the whole history."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class ChatRequest(BaseModel):
    """POST /chat body."""

    messages: list[ChatMessage] = Field(min_length=1)

    @model_validator(mode="after")
    def first_message_is_user(self) -> ChatRequest:
        if self.messages[0].role != "user":
            raise ValueError("The first message must be from the user.")
        return self


class ChatResponse(BaseModel):
    """POST /chat success body. price is the gross storefront price."""

    answer: str
    recommendations: list[ShownProduct]


def configure_logging() -> None:
    """Show one advisor line per request under uvicorn."""
    log = logging.getLogger("advisor")
    log.setLevel(logging.INFO)
    if not any(isinstance(handler, logging.StreamHandler) for handler in log.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s %(message)s"))
        log.addHandler(handler)


def storefront_origins(env: dict[str, str] | None = None) -> list[str]:
    """Browser origins allowed to call the API. Commas separate several origins."""
    if env is None:
        try:
            env = read_env_file()
        except SystemExit:
            env = {}
    raw = env.get("STOREFRONT_ORIGIN") or "http://localhost:8080"
    origins = [part.strip() for part in raw.split(",") if part.strip()]
    return origins or ["http://localhost:8080"]


def storefront_hosts(env: dict[str, str] | None = None) -> set[str]:
    """Hostnames allowed in shopper-facing links, taken from STOREFRONT_ORIGIN."""
    hosts: set[str] = set()
    for origin in storefront_origins(env):
        hostname = urlparse(origin).hostname
        if hostname:
            hosts.add(hostname.casefold())
    return hosts


def resolve_anthropic_api_key(file_values: Mapping[str, str]) -> tuple[str, str]:
    """Return which Anthropic key startup will use.

    A non-empty process environment wins over the .env file. The caller
    logs the source and the last four characters, never the rest of the key.
    """
    environment_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    file_key = str(file_values.get("ANTHROPIC_API_KEY", "")).strip()
    if environment_key:
        return "environment", environment_key
    if file_key:
        return ".env", file_key
    return "missing", ""


def anthropic_key_log_message(source: str, key: str) -> str:
    """One startup line. The suffix is the last four characters of the key."""
    if not key:
        return "anthropic_api_key source=missing"
    return f"anthropic_api_key source={source} suffix={key[-4:]}"


def build_advisor(env: dict[str, str] | None = None) -> Advisor:
    """Load the catalog, open .chroma, and select the model from ADVISOR_MODEL."""
    values = read_env_file() if env is None else dict(env)
    if env is None:
        source, key = resolve_anthropic_api_key(values)
        if key:
            values["ANTHROPIC_API_KEY"] = key
        model_name = values.get("ADVISOR_MODEL") or DEFAULT_MODEL
        if model_name.startswith("claude"):
            logger.info("%s", anthropic_key_log_message(source, key))
    source_name = values.get("ADVISOR_SOURCE") or "json"
    if source_name == "json":
        products = JsonSource().load_products()
    elif source_name == "shopware":
        products = ShopwareSource.from_env().load_products()
    else:
        raise SystemExit(f"ADVISOR_SOURCE must be json or shopware, got {source_name!r}.")
    ensure_index(products)
    model = values.get("ADVISOR_MODEL") or DEFAULT_MODEL
    return Advisor(
        products,
        client_for_model(model, values),
        allowed_hosts=storefront_hosts(values),
    )


def create_app(
    advisor: Advisor | None = None,
    origins: list[str] | None = None,
    *,
    advisor_factory: Callable[[], Advisor] | None = None,
) -> FastAPI:
    """Build the API. Pass advisor in tests so startup does not read .env or Chroma."""
    resolved_origins = origins if origins is not None else storefront_origins()
    factory = advisor_factory
    if advisor is None and factory is None:
        factory = build_advisor

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_logging()
        if advisor is not None:
            app.state.advisor = advisor
        else:
            assert factory is not None
            app.state.advisor = factory()
        yield

    app = FastAPI(title="Shopware product advisor", lifespan=lifespan)
    app.state.advisor = advisor
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ModelError)
    def model_error(_request: object, exc: ModelError) -> JSONResponse:
        _log_failure("model_error", exc)
        return JSONResponse(status_code=502, content={"error": "model", "message": str(exc)})

    @app.exception_handler(ProviderError)
    def provider_error(_request: object, exc: ProviderError) -> JSONResponse:
        logger.error("chat provider_error message=%s", exc)
        return JSONResponse(status_code=502, content={"error": "api", "message": str(exc)})

    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest) -> ChatResponse:
        current = app.state.advisor
        if current is None:
            raise RuntimeError("The advisor is not loaded.")
        result = current.run([message.model_dump() for message in body.messages])
        _log_success(result)
        return ChatResponse(answer=result.answer, recommendations=result.recommendations)

    return app


def _log_success(result: AdvisorResult) -> None:
    logger.info(
        "chat model=%s input_tokens=%d output_tokens=%d latency_seconds=%.3f "
        "malformed_outputs=%d filters=%s products=%s",
        result.model,
        result.input_tokens,
        result.output_tokens,
        result.latency_seconds,
        result.malformed_outputs,
        json.dumps(result.filters, sort_keys=True, separators=(",", ":")),
        ",".join(result.retrieved_numbers),
    )


def _log_failure(kind: str, exc: ModelError) -> None:
    usage = exc.usage
    logger.error(
        "chat %s model=%s input_tokens=%s output_tokens=%s latency_seconds=%s "
        "filters=%s products=%s message=%s",
        kind,
        usage.model if usage else "",
        usage.input_tokens if usage else 0,
        usage.output_tokens if usage else 0,
        f"{usage.latency_seconds:.3f}" if usage else "0.000",
        json.dumps(exc.filters, sort_keys=True, separators=(",", ":"))
        if exc.filters is not None
        else "",
        ",".join(exc.retrieved_numbers or []),
        exc,
    )


app = create_app()
