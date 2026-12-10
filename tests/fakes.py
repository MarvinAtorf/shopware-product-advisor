"""Scripted model client for pipeline and API tests."""

from pydantic import BaseModel

from advisor.llm import LLMClient, RawCompletion, TokenUsage


class ScriptedClient(LLMClient):
    """Return the next Pydantic object as a tool payload. No network."""

    def __init__(self, outputs: list[BaseModel], model: str = "mock-model") -> None:
        self.model = model
        self._outputs = list(outputs)
        self.calls: list[dict] = []

    def _complete_once(self, messages, tool_schema, *, system=None) -> RawCompletion:
        self.calls.append(
            {
                "messages": [dict(message) for message in messages],
                "system": system,
            }
        )
        value = self._outputs.pop(0)
        return RawCompletion(
            payload=value.model_dump(),
            usage=TokenUsage(self.model, 11, 5, 0.2),
        )


class FailingClient(LLMClient):
    """Always fail with a model error, so the retry runs and then raises."""

    def __init__(self, message: str = "The model returned a plain string.") -> None:
        self.model = "mock-model"
        self.message = message
        self.calls = 0

    def _complete_once(self, messages, tool_schema, *, system=None) -> RawCompletion:
        self.calls += 1
        from advisor.llm import ModelError

        raise ModelError(self.message)
