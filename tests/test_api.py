"""POST /chat contract, with the model mocked."""

import logging

from fastapi.testclient import TestClient

from advisor.api import build_advisor, create_app
from advisor.llm import ProviderError
from advisor.pipeline import Advisor, ExtractedFilters, RecommendedProduct, StructuredAnswer
from advisor.source import JsonSource
from tests.fakes import FailingClient, ScriptedClient


def _filters(**kwargs) -> ExtractedFilters:
    values = {
        "category": None,
        "max_price": None,
        "min_price": None,
        "required_properties": {},
        "product_name": None,
        "needs_clarification": False,
        "search_query": "Hearthline Aroma 200",
        "scope": "in_scope",
    }
    values.update(kwargs)
    return ExtractedFilters(**values)


def _client(advisor):
    app = create_app(advisor=advisor, origins=["http://localhost:8080"])
    return TestClient(app)


def test_chat_request_and_response_contract(caplog):
    products = JsonSource().load_products()
    aroma = next(product for product in products if product.product_number == "KB-1001")
    extracted = _filters(product_name="Hearthline Aroma 200", search_query="Hearthline Aroma 200")
    answer = StructuredAnswer(
        answer="The Hearthline Aroma 200 is 449 EUR and in stock.",
        recommendations=[
            RecommendedProduct(
                product_number="KB-1001",
                product_id="wrong-id",
                reason="Named machine",
            )
        ],
    )
    model = ScriptedClient([extracted, answer])
    advisor = Advisor(products, model)
    with caplog.at_level(logging.INFO, logger="advisor.api"), _client(advisor) as client:
        response = client.post(
            "/chat",
            json={"messages": [{"role": "user", "content": "How much is the Aroma 200?"}]},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"].startswith("The Hearthline Aroma 200")
    recommendation = body["recommendations"][0]
    assert recommendation["product_number"] == "KB-1001"
    assert recommendation["product_id"] == aroma.id
    assert recommendation["name"] == "Hearthline Aroma 200"
    assert recommendation["price"] == 449.0
    assert recommendation["stock"] == 14
    assert recommendation["url"] is None
    assert recommendation["reason"] == "Named machine"
    assert "model=mock-model" in caplog.text
    assert "input_tokens=22" in caplog.text
    assert "output_tokens=10" in caplog.text
    assert "KB-1001" in caplog.text
    assert "Hearthline Aroma 200" in caplog.text


def test_model_error_returns_a_clean_error():
    products = JsonSource().load_products()
    model = FailingClient("The model returned a plain string.")
    advisor = Advisor(products, model)
    with _client(advisor) as client:
        response = client.post(
            "/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
    assert response.status_code == 502
    assert response.json() == {
        "error": "model",
        "message": "The model returned a plain string.",
    }
    assert "answer" not in response.json()
    assert model.calls == 2


def test_provider_error_returns_a_clean_error():
    products = JsonSource().load_products()

    class DownClient(ScriptedClient):
        def __init__(self) -> None:
            super().__init__([])

        def _complete_once(self, messages, tool_schema, *, system=None):
            raise ProviderError("Anthropic request failed with status 401: bad key")

    advisor = Advisor(products, DownClient())
    with _client(advisor) as client:
        response = client.post(
            "/chat",
            json={"messages": [{"role": "user", "content": "Hello"}]},
        )
    assert response.status_code == 502
    body = response.json()
    assert body["error"] == "api"
    assert "401" in body["message"]
    assert "answer" not in body


def test_chat_rejects_an_empty_history():
    products = JsonSource().load_products()
    advisor = Advisor(
        products, ScriptedClient([])
    )
    with _client(advisor) as client:
        empty = client.post("/chat", json={"messages": []})
        assistant_first = client.post(
            "/chat",
            json={"messages": [{"role": "assistant", "content": "Hello"}]},
        )
    assert empty.status_code == 422
    assert assistant_first.status_code == 422


def test_cors_allows_the_storefront_origin():
    products = JsonSource().load_products()
    advisor = Advisor(
        products, ScriptedClient([])
    )
    with _client(advisor) as client:
        response = client.options(
            "/chat",
            headers={
                "Origin": "http://localhost:8080",
                "Access-Control-Request-Method": "POST",
            },
        )
    assert response.headers["access-control-allow-origin"] == "http://localhost:8080"


def test_build_advisor_opens_the_index_without_forcing_a_rebuild(monkeypatch):
    seen: dict = {}

    def ensure(products, path=None):
        seen["count"] = len(products)
        return len(products)

    monkeypatch.setattr("advisor.api.ensure_index", ensure)
    advisor = build_advisor(
        {
            "ADVISOR_SOURCE": "json",
            "ADVISOR_MODEL": "claude-haiku-5-5",
            "ANTHROPIC_API_KEY": "test-key",
        }
    )
    assert seen["count"] == 104
    assert advisor.client.model == "claude-haiku-5-5"
