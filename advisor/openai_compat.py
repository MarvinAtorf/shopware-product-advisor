"""OpenAI-compatible chat client for Melious structured output.

Adapted from shopware-datasheet-agent extraction/openai_compat.py.
Melious is called with httpx. The OpenAI SDK retries billing refusals,
so it is not used here. Melious does not enforce strict tool schemas.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from advisor.llm import (
    DEFAULT_MELIOUS_BASE_URL,
    MAX_OUTPUT_TOKENS,
    TOOL_NAME,
    LLMClient,
    ModelError,
    ProviderError,
    RawCompletion,
    TokenUsage,
)
from advisor.schema import tool_description

MAX_ATTEMPTS = 4
BACKOFF_SECONDS = (0.5, 1.0, 2.0)
MAX_RETRY_AFTER_SECONDS = 60.0
_QUOTA_HOLD = "billing_hold_creation_failed"
_CONTEXT_CODE = "context_length_exceeded"
_CONTEXT_PHRASES = (
    "context length",
    "context window",
    "maximum context",
    "context is too long",
)


class OpenAICompatClient(LLMClient):
    """Call one OpenAI-compatible chat model and return its tool input."""

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str = DEFAULT_MELIOUS_BASE_URL,
        http: httpx.Client | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        root = (base_url or DEFAULT_MELIOUS_BASE_URL).rstrip("/")
        self.model = model
        self._api_key = api_key
        self._url = f"{root}/chat/completions"
        self._owns_http = http is None
        self._http = http or httpx.Client(timeout=120.0)
        self._sleep = sleep or time.sleep

    def close(self) -> None:
        if self._owns_http:
            self._http.close()

    def __enter__(self) -> OpenAICompatClient:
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
        chat_messages = list(messages)
        if system:
            chat_messages = [{"role": "system", "content": system}, *chat_messages]
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": MAX_OUTPUT_TOKENS,
            "messages": chat_messages,
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": TOOL_NAME,
                        "description": tool_description(tool_schema),
                        "parameters": tool_schema,
                    },
                }
            ],
            "tool_choice": {"type": "function", "function": {"name": TOOL_NAME}},
            "parallel_tool_calls": False,
            "reasoning_effort": "low",
        }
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
        attempt = 1
        while attempt <= MAX_ATTEMPTS:
            try:
                response = self._http.post(
                    self._url,
                    headers={
                        "authorization": f"Bearer {self._api_key}",
                        "content-type": "application/json",
                    },
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                last_error = ProviderError(f"Melious request timed out: {exc}")
                if attempt == MAX_ATTEMPTS:
                    raise last_error from exc
                self._sleep(BACKOFF_SECONDS[attempt - 1])
                attempt += 1
                continue
            except httpx.TransportError as exc:
                last_error = ProviderError(f"Melious request failed: {exc}")
                if attempt == MAX_ATTEMPTS:
                    raise last_error from exc
                self._sleep(BACKOFF_SECONDS[attempt - 1])
                attempt += 1
                continue
            if response.status_code == 200:
                return _json_object(response)
            action, message, max_attempts = _classify(response)
            if action == "fatal":
                raise ProviderError(message)
            if action == "quota":
                raise ProviderError(message, quota=True)
            if action == "context":
                raise ModelError(message, retryable=False)
            if action == "stop":
                raise ProviderError(message)
            last_error = ProviderError(message)
            if attempt >= max_attempts:
                raise last_error
            self._sleep_before_retry(response, attempt)
            attempt += 1
        if last_error is None:
            raise ProviderError("Melious request failed.")
        raise last_error

    def _sleep_before_retry(self, response: httpx.Response, attempt: int) -> None:
        delay = _retry_after_delay(response)
        if delay is None:
            self._sleep(BACKOFF_SECONDS[attempt - 1])
            return
        self._sleep(max(0.0, delay))


def _classify(response: httpx.Response) -> tuple[str, str, int]:
    """Choose retry or a terminal kind from the Melious error type and code."""
    message = (
        f"Melious request failed with status {response.status_code}: {_error_detail(response)}"
    )
    error_type, code, error_text = _error_parts(response)
    status = response.status_code
    if status == 400 and _is_context(code, error_text):
        return ("context", "Melious rejected the prompt because the context is too long.", 1)
    if status in {400, 401, 403, 404}:
        return ("fatal", message, 1)
    if status == 429 and error_type == "billing_error" and code == _QUOTA_HOLD:
        action, max_attempts = "retry", 2
    elif status == 429 and error_type == "billing_error":
        return ("quota", message, 1)
    elif status == 429 and (error_type == "rate_limit_exceeded" or code == "RATE_LIMIT_EXCEEDED"):
        action, max_attempts = "retry", MAX_ATTEMPTS
    elif status == 500:
        action, max_attempts = "retry", 2
    elif status == 503 or 500 < status <= 599:
        action, max_attempts = "retry", MAX_ATTEMPTS
    else:
        return ("fatal", message, 1)
    delay = _retry_after_delay(response)
    if delay is not None and delay > MAX_RETRY_AFTER_SECONDS:
        return (
            "stop",
            f"{message} Retry-After of {delay:g} seconds exceeds {int(MAX_RETRY_AFTER_SECONDS)}.",
            1,
        )
    return (action, message, max_attempts)


def _is_context(code: str | None, message: str) -> bool:
    if code == _CONTEXT_CODE:
        return True
    folded = message.casefold()
    return any(phrase in folded for phrase in _CONTEXT_PHRASES)


def _retry_after_delay(response: httpx.Response) -> float | None:
    raw = response.headers.get("retry-after")
    if raw is None:
        return None
    text = raw.strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        parsed = parsedate_to_datetime(text)
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return (parsed - datetime.now(UTC)).total_seconds()


def _json_object(response: httpx.Response) -> dict[str, Any]:
    try:
        body = response.json()
    except json.JSONDecodeError as exc:
        raise ModelError("Melious response was not JSON.") from exc
    if not isinstance(body, dict):
        raise ModelError("Melious response was not an object.")
    return body


def _usage(body: dict[str, Any], fallback_model: str, duration: float) -> TokenUsage:
    usage = body.get("usage")
    if not isinstance(usage, dict):
        raise ModelError("Melious response did not include usage.")
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        model = fallback_model
    return TokenUsage(
        model=model,
        input_tokens=_token_count(usage, "prompt_tokens"),
        output_tokens=_token_count(usage, "completion_tokens"),
        latency_seconds=duration,
    )


def _token_count(usage: dict[str, Any], key: str) -> int:
    value = usage.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"Melious response did not include {key}.")
    return value


def _tool_input(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise ModelError("Melious response did not include a choice.")
    choice = choices[0]
    if choice.get("finish_reason") == "length":
        raise ModelError("Melious response hit max_tokens (finish_reason length).")
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ModelError("Melious response did not include a message.")
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        raise ModelError("Melious response did not call record_structured_output.")
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        function = call.get("function")
        if not isinstance(function, dict) or function.get("name") != TOOL_NAME:
            continue
        return _arguments(function.get("arguments"))
    raise ModelError("Melious response did not call record_structured_output.")


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ModelError("Melious tool call arguments were not valid JSON.") from exc
    elif isinstance(raw, dict):
        parsed = raw
    else:
        raise ModelError("Melious tool call arguments were not an object.")
    if not isinstance(parsed, dict):
        raise ModelError("Melious tool call arguments were not an object.")
    return parsed


def _error_parts(response: httpx.Response) -> tuple[str | None, str | None, str]:
    try:
        body = response.json()
    except json.JSONDecodeError:
        return None, None, ""
    if not isinstance(body, dict):
        return None, None, ""
    error = body.get("error")
    if isinstance(error, dict):
        error_type = error.get("type")
        code = error.get("code")
        message = error.get("message")
        return (
            error_type if isinstance(error_type, str) else None,
            code if isinstance(code, str) else None,
            message if isinstance(message, str) else "",
        )
    code = body.get("code")
    message = body.get("message")
    return (
        None,
        code if isinstance(code, str) else None,
        message if isinstance(message, str) else "",
    )


def _error_detail(response: httpx.Response) -> str:
    detail = response.text.strip().replace("\n", " ")
    if len(detail) > 500:
        return detail[:500] + "..."
    return detail
