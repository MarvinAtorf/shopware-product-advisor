"""Anthropic Messages client for strict structured output.

Adapted from shopware-datasheet-agent extraction/anthropic.py. The tool
schema is strict. Claude 5.5 rejects a forced tool_choice, so the choice
stays on auto and a missing tool call is an invalid output.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import httpx

from advisor.llm import (
    MAX_OUTPUT_TOKENS,
    TOOL_NAME,
    LLMClient,
    ModelError,
    ProviderError,
    RawCompletion,
    TokenUsage,
)
from advisor.schema import tool_description

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2023-06-01"
MAX_ATTEMPTS = 4
BACKOFF_SECONDS = (0.5, 1.0, 2.0)
# The paid Haiku check confirms the API accepts this. If that call rejects
# output_config, set this to False for that model.
SEND_OUTPUT_EFFORT = True


class AnthropicClient(LLMClient):
    """Call Claude and return one tool input plus token usage."""

    def __init__(
        self,
        api_key: str,
        model: str,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
        *,
        send_effort: bool = SEND_OUTPUT_EFFORT,
        temperature: float | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._owns_http = http is None
        self._http = http or httpx.Client(timeout=120.0)
        self._sleep = sleep or time.sleep
        self._send_effort = send_effort
        self._temperature = temperature
        self.effort_accepted: bool | None = None

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> AnthropicClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _complete_once(
        self,
        messages: list[dict[str, str]],
        tool_schema: dict[str, Any],
        *,
        system: str | None = None,
    ) -> RawCompletion:
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "tools": [
                {
                    "name": TOOL_NAME,
                    "description": tool_description(tool_schema),
                    "strict": True,
                    "input_schema": tool_schema,
                }
            ],
            "tool_choice": {"type": "auto"},
            "messages": messages,
        }
        if system:
            payload["system"] = system
        if self._temperature is not None:
            payload["temperature"] = self._temperature
        if self._send_effort:
            payload["output_config"] = {"effort": "low"}
        started = time.perf_counter()
        body = self._post(payload)
        duration = time.perf_counter() - started
        usage = _usage(body, self.model, duration)
        try:
            tool_input = _tool_input(body)
        except ModelError as exc:
            exc.usage = usage
            raise
        return RawCompletion(payload=tool_input, usage=usage)

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: ProviderError | None = None
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._http.post(
                    API_URL,
                    headers={
                        "x-api-key": self._api_key,
                        "anthropic-version": API_VERSION,
                        "content-type": "application/json",
                    },
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                last_error = ProviderError(f"Anthropic request timed out: {exc}")
            except httpx.TransportError as exc:
                last_error = ProviderError(f"Anthropic request failed: {exc}")
            else:
                if response.status_code == 200:
                    if "output_config" in payload and self.effort_accepted is None:
                        self.effort_accepted = True
                    return _json_object(response)
                if response.status_code == 400 and _effort_rejected(response):
                    self.effort_accepted = False
                    detail = _error_detail(response)
                    raise ProviderError(
                        "Anthropic rejected output_config.effort. "
                        f"Remove it for this model. {detail}"
                    )
                detail = (
                    f"Anthropic request failed with status {response.status_code}: "
                    f"{_error_detail(response)}"
                )
                if response.status_code in {429, 529} or 500 <= response.status_code <= 599:
                    last_error = ProviderError(detail)
                else:
                    raise ProviderError(detail)
            if attempt == MAX_ATTEMPTS:
                if last_error is None:
                    raise ProviderError("Anthropic request failed.")
                raise last_error
            self._sleep(BACKOFF_SECONDS[attempt - 1])
        raise ProviderError("Anthropic request failed.")


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except json.JSONDecodeError as exc:
        raise ModelError("Anthropic response was not JSON.") from exc
    if not isinstance(body, dict):
        raise ModelError("Anthropic response was not an object.")
    return body


def _usage(body: dict[str, Any], fallback_model: str, duration: float) -> TokenUsage:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise ModelError("Anthropic response did not include usage.")
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        model = fallback_model
    return TokenUsage(
        model=model,
        input_tokens=_token_count(usage, "input_tokens"),
        output_tokens=_token_count(usage, "output_tokens"),
        latency_seconds=duration,
    )


def _token_count(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"Anthropic response did not include {key}.")
    return value


def _tool_input(payload: dict[str, Any]) -> dict[str, Any]:
    content = payload.get("content")
    if isinstance(content, list):
        for block in content:
            if (
                isinstance(block, dict)
                and block.get("type") == "tool_use"
                and block.get("name") == TOOL_NAME
            ):
                tool_input = block.get("input")
                if isinstance(tool_input, dict):
                    return tool_input
                raise ModelError("Anthropic tool call input was not an object.")
    if payload.get("stop_reason") == "max_tokens":
        raise ModelError("Anthropic response hit max_tokens before a complete answer.")
    raise ModelError("Anthropic response did not call record_structured_output.")


def _effort_rejected(response: httpx.Response) -> bool:
    text = response.text.casefold()
    return "output_config" in text or ("effort" in text and "unknown" in text)


def _error_detail(response: httpx.Response) -> str:
    detail = response.text.strip().replace("\n", " ")
    if len(detail) > 500:
        return detail[:500] + "..."
    return detail
