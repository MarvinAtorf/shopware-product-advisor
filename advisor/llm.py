"""Structured-output client interface shared by Anthropic and Melious."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

TOOL_NAME = "record_structured_output"
# A reasoning model can spend an uncapped budget and return no answer.
MAX_OUTPUT_TOKENS = 2048
DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_MELIOUS_BASE_URL = "https://api.melious.ai/v1"


class ModelError(RuntimeError):
    """The model did not return valid structured output.

    A retryable error is sent back to the model once. The second failure,
    and any error marked not retryable, is raised and must not be shown
    as an answer.
    """

    def __init__(
        self,
        message: str,
        *,
        usage: TokenUsage | None = None,
        retryable: bool = True,
        filters: dict[str, Any] | None = None,
        retrieved_numbers: list[str] | None = None,
    ) -> None:
        super().__init__(message)
        self.usage = usage
        self.retryable = retryable
        self.filters = filters
        self.retrieved_numbers = retrieved_numbers


class ProviderError(RuntimeError):
    """The provider rejected the request or could not be reached.

    quota is set when the provider refused the call for billing. The eval
    runner stops that provider and leaves finished arms in place.
    """

    def __init__(self, message: str, *, quota: bool = False) -> None:
        super().__init__(message)
        self.quota = quota


@dataclass(frozen=True)
class TokenUsage:
    """Token counts and latency for one or more model calls."""

    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float


@dataclass(frozen=True)
class RawCompletion:
    """Unvalidated tool input plus the usage of that call."""

    payload: dict[str, Any]
    usage: TokenUsage


@dataclass(frozen=True)
class LLMResult[ModelT: BaseModel]:
    """A validated model and the usage of the calls that produced it."""

    value: ModelT
    model: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float

    @property
    def usage(self) -> TokenUsage:
        return TokenUsage(
            model=self.model,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            latency_seconds=self.latency_seconds,
        )


class LLMClient(ABC):
    """One model that returns a Pydantic object, usage, and latency."""

    model: str

    def complete[ModelT: BaseModel](
        self,
        messages: Sequence[Mapping[str, str]],
        response_model: type[ModelT],
        tool_schema: dict[str, Any],
        *,
        system: str | None = None,
    ) -> LLMResult[ModelT]:
        """Validate the tool call. Invalid output is retried once."""
        conversation = [
            {
                "role": str(message["role"]),
                "content": str(message["content"]),
            }
            for message in messages
        ]
        total_in = 0
        total_out = 0
        total_latency = 0.0
        model_name = self.model
        last_message = "The model did not return valid structured output."
        for attempt in (1, 2):
            try:
                raw = self._complete_once(conversation, tool_schema, system=system)
            except ModelError as exc:
                total_in, total_out, total_latency, model_name = _accumulate(
                    total_in,
                    total_out,
                    total_latency,
                    model_name,
                    exc.usage,
                )
                last_message = str(exc)
                if attempt == 2 or not exc.retryable:
                    raise ModelError(
                        last_message,
                        usage=TokenUsage(model_name, total_in, total_out, total_latency),
                        retryable=False,
                    ) from exc
                _append_correction(
                    conversation,
                    f"The previous response was invalid. {last_message} "
                    f"Call the {TOOL_NAME} tool with a valid object.",
                )
                continue
            total_in += raw.usage.input_tokens
            total_out += raw.usage.output_tokens
            total_latency += raw.usage.latency_seconds
            model_name = raw.usage.model
            try:
                value = response_model.model_validate(raw.payload)
            except ValidationError as exc:
                last_message = f"Structured output failed validation: {exc}"
                if attempt == 2:
                    raise ModelError(
                        last_message,
                        usage=TokenUsage(model_name, total_in, total_out, total_latency),
                        retryable=False,
                    ) from exc
                _append_correction(
                    conversation,
                    f"{last_message} Call the tool again with an object that matches the schema.",
                )
                continue
            return LLMResult(
                value=value,
                model=model_name,
                input_tokens=total_in,
                output_tokens=total_out,
                latency_seconds=total_latency,
            )
        raise ModelError(
            last_message,
            usage=TokenUsage(model_name, total_in, total_out, total_latency),
            retryable=False,
        )

    @abstractmethod
    def _complete_once(
        self,
        messages: list[dict[str, str]],
        tool_schema: dict[str, Any],
        *,
        system: str | None = None,
    ) -> RawCompletion:
        """Send one request and return the tool input without validating it."""


def client_for_model(model: str, env: Mapping[str, str]) -> LLMClient:
    """Build the client for ADVISOR_MODEL. claude* uses Anthropic."""
    from advisor.anthropic_client import AnthropicClient
    from advisor.openai_compat import OpenAICompatClient

    if model.startswith("claude"):
        api_key = env.get("ANTHROPIC_API_KEY", "")
        if not api_key:
            raise SystemExit("ANTHROPIC_API_KEY is missing from .env.")
        return AnthropicClient(api_key=api_key, model=model)
    api_key = env.get("MELIOUS_API_KEY", "")
    if not api_key:
        raise SystemExit("MELIOUS_API_KEY is missing from .env.")
    base_url = env.get("MELIOUS_BASE_URL") or DEFAULT_MELIOUS_BASE_URL
    return OpenAICompatClient(api_key=api_key, model=model, base_url=base_url)


def _append_correction(conversation: list[dict[str, str]], text: str) -> None:
    """Ask for a corrected tool call without two user messages in a row."""
    if conversation and conversation[-1]["role"] == "user":
        conversation.append(
            {
                "role": "assistant",
                "content": "I will call the tool again with a valid object.",
            }
        )
    conversation.append({"role": "user", "content": text})


def _accumulate(
    total_in: int,
    total_out: int,
    total_latency: float,
    model_name: str,
    usage: TokenUsage | None,
) -> tuple[int, int, float, str]:
    if usage is None:
        return total_in, total_out, total_latency, model_name
    return (
        total_in + usage.input_tokens,
        total_out + usage.output_tokens,
        total_latency + usage.latency_seconds,
        usage.model or model_name,
    )
