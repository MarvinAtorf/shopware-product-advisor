"""Structured output clients, with the network mocked."""

import json

import httpx
import pytest

from advisor.anthropic_client import AnthropicClient
from advisor.llm import (
    MAX_OUTPUT_TOKENS,
    LLMClient,
    ModelError,
    ProviderError,
    RawCompletion,
    TokenUsage,
)
from advisor.openai_compat import OpenAICompatClient
from advisor.pipeline import StructuredAnswer
from advisor.schema import answer_tool_schema, filter_tool_schema
from advisor.source import JsonSource


class SequenceClient(LLMClient):
    """Return scripted tool payloads, or raise the scripted exception."""

    def __init__(self, payloads: list[dict | Exception]) -> None:
        self.model = "mock-model"
        self._payloads = list(payloads)
        self.calls: list[list[dict[str, str]]] = []

    def _complete_once(self, messages, tool_schema, *, system=None) -> RawCompletion:
        self.calls.append(list(messages))
        payload = self._payloads.pop(0)
        if isinstance(payload, Exception):
            raise payload
        return RawCompletion(payload=payload, usage=TokenUsage("mock-model", 3, 2, 0.1))


def test_invalid_output_is_retried_once():
    client = SequenceClient(
        [
            {"answer": "missing recommendations"},
            {"answer": "A white machine is in the list.", "recommendations": []},
        ]
    )
    result = client.complete(
        [{"role": "user", "content": "A white machine"}],
        StructuredAnswer,
        answer_tool_schema(),
    )
    assert result.value.answer == "A white machine is in the list."
    assert result.input_tokens == 6
    assert result.output_tokens == 4
    assert len(client.calls) == 2
    assert client.calls[1][-1]["role"] == "user"
    assert "failed validation" in client.calls[1][-1]["content"]
    roles = [message["role"] for message in client.calls[1]]
    assert roles == ["user", "assistant", "user"]


def test_second_invalid_output_raises_model_error():
    client = SequenceClient([{"answer": "no list"}, {"answer": "still no list"}])
    with pytest.raises(ModelError, match="failed validation"):
        client.complete(
            [{"role": "user", "content": "Hello"}],
            StructuredAnswer,
            answer_tool_schema(),
        )
    assert len(client.calls) == 2


def test_filter_schema_uses_catalog_names():
    products = JsonSource().load_products()
    categories = sorted({product.category for product in products})
    names = sorted({name for product in products for name in product.properties})
    schema = filter_tool_schema(categories, names)
    assert schema["additionalProperties"] is False
    assert schema["properties"]["category"] == {"enum": [*categories, None]}
    assert "type" not in schema["properties"]["category"]
    assert list(schema["properties"]["required_properties"]["properties"]) == names
    assert schema["properties"]["required_properties"]["additionalProperties"] is False
    assert "search_query" in schema["required"]
    assert schema["properties"]["scope"] == {
        "type": "string",
        "enum": ["in_scope", "out_of_scope", "competitor", "injection"],
    }
    assert schema["properties"]["intent"] == {
        "type": "string",
        "enum": ["product_question", "small_talk", "out_of_scope"],
    }
    assert schema["properties"]["reply"] == {"type": "string"}
    assert "scope" in schema["required"]
    assert "intent" in schema["required"]
    assert "reply" in schema["required"]


def test_category_enum_omits_the_type_array():
    schema = filter_tool_schema(["Accessories & care", "Coffee beans"], ["Roast"])
    assert schema["properties"]["category"] == {
        "enum": ["Accessories & care", "Coffee beans", None],
    }
    assert schema["properties"]["required_properties"]["properties"]["Roast"] == {
        "type": ["string", "null"],
    }
    answer = answer_tool_schema()
    assert answer["additionalProperties"] is False
    assert list(answer["properties"]) == ["recommendations", "answer"]
    assert answer["required"] == ["recommendations", "answer"]
    assert "plain text" in answer["description"]
    assert answer["properties"]["answer"]["description"] == (
        "Plain text for the shopper, with no markup."
    )
    assert answer["properties"]["recommendations"]["items"]["additionalProperties"] is False


def test_anthropic_tool_call_is_validated():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["body"] = body
        return httpx.Response(
            200,
            json={
                "model": "claude-haiku-5-5",
                "usage": {"input_tokens": 11, "output_tokens": 7},
                "content": [
                    {
                        "type": "tool_use",
                        "name": "record_structured_output",
                        "input": {"answer": "Hello", "recommendations": []},
                    }
                ],
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AnthropicClient("test-key", "claude-haiku-5-5", http=http)
    result = client.complete(
        [{"role": "user", "content": "Hello"}],
        StructuredAnswer,
        answer_tool_schema(),
        system="Be brief.",
    )
    assert result.value.answer == "Hello"
    assert result.model == "claude-haiku-5-5"
    assert result.input_tokens == 11
    assert result.output_tokens == 7
    assert seen["body"]["max_tokens"] == MAX_OUTPUT_TOKENS
    assert seen["body"]["output_config"] == {"effort": "low"}
    assert seen["body"]["tools"][0]["strict"] is True
    assert "plain text" in seen["body"]["tools"][0]["description"]
    assert seen["body"]["system"] == "Be brief."
    assert client.effort_accepted is True
    assert "temperature" not in seen["body"]


def test_judge_request_sets_temperature_and_omits_effort():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "claude-sonnet-5-5",
                "usage": {"input_tokens": 4, "output_tokens": 3},
                "content": [
                    {
                        "type": "tool_use",
                        "name": "record_structured_output",
                        "input": {
                            "reason": "The reply fits.",
                            "quality": "pass",
                            "refused": False,
                        },
                    }
                ],
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AnthropicClient(
        "test-key",
        "claude-sonnet-5-5",
        http=http,
        send_effort=False,
        temperature=0,
    )
    from evals.judge import JudgeVerdict, judge_tool_schema

    result = client.complete(
        [{"role": "user", "content": "Judge this shop-assistant reply."}],
        JudgeVerdict,
        judge_tool_schema(),
        system="Judge the reply.",
    )
    assert result.value.quality == "pass"
    assert seen["body"]["temperature"] == 0
    assert "output_config" not in seen["body"]


def test_anthropic_rejects_output_effort_without_retrying():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            400,
            json={"type": "error", "error": {"message": "unknown field output_config"}},
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = AnthropicClient("test-key", "claude-haiku-5-5", http=http)
    with pytest.raises(ProviderError, match="output_config.effort"):
        client.complete(
            [{"role": "user", "content": "Hello"}],
            StructuredAnswer,
            answer_tool_schema(),
        )
    assert calls["n"] == 1
    assert client.effort_accepted is False


def test_melious_tool_call_is_validated():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen["body"] = body
        return httpx.Response(
            200,
            json={
                "model": "gemma-test",
                "usage": {"prompt_tokens": 8, "completion_tokens": 4},
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "record_structured_output",
                                        "arguments": json.dumps(
                                            {"answer": "In stock.", "recommendations": []}
                                        ),
                                    }
                                }
                            ],
                        },
                    }
                ],
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("test-key", "gemma-test", http=http)
    result = client.complete(
        [{"role": "user", "content": "Hello"}],
        StructuredAnswer,
        answer_tool_schema(),
    )
    assert result.value.answer == "In stock."
    assert result.input_tokens == 8
    assert seen["body"]["reasoning_effort"] == "low"
    assert seen["body"]["max_tokens"] == MAX_OUTPUT_TOKENS
    assert "strict" not in seen["body"]["tools"][0]["function"]
    assert "plain text" in seen["body"]["tools"][0]["function"]["description"]


def test_melious_plain_string_is_a_model_error():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(
            200,
            json={
                "model": "gemma-test",
                "usage": {"prompt_tokens": 3, "completion_tokens": 2},
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "just a string"},
                    }
                ],
            },
        )

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("test-key", "gemma-test", http=http)
    with pytest.raises(ModelError, match="record_structured_output"):
        client.complete(
            [{"role": "user", "content": "Hello"}],
            StructuredAnswer,
            answer_tool_schema(),
        )
    assert calls["n"] == 2


def test_melious_auth_failure_is_not_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(401, json={"error": {"message": "bad key"}})

    http = httpx.Client(transport=httpx.MockTransport(handler))
    client = OpenAICompatClient("test-key", "gemma-test", http=http)
    with pytest.raises(ProviderError, match="401"):
        client.complete(
            [{"role": "user", "content": "Hello"}],
            StructuredAnswer,
            answer_tool_schema(),
        )
    assert calls["n"] == 1
