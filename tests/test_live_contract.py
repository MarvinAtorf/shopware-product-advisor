"""One real filter extraction per configured model.

The default pytest run skips this module. Run it with ``pytest -m live``
before a paid evaluation so a rejected tool schema fails here.
"""

from __future__ import annotations

import pytest

from advisor.llm import ModelError, ProviderError, client_for_model
from advisor.pipeline import Advisor
from advisor.source import JsonSource, read_env_file

pytestmark = pytest.mark.live

# Current Melious id for DeepSeek V4 Flash. GET /v1/models lists
# deepseek-v4-flash-0731 and does not list an undated deepseek-v4-flash.
HAIKU_MODEL = "claude-haiku-5-5"
MELIOUS_MODEL = "deepseek-v4-flash-0731"
_PROBE = [{"role": "user", "content": "A small bag of coffee beans."}]


def _configured_models(env: dict[str, str]) -> list[str]:
    models: list[str] = []
    if env.get("ANTHROPIC_API_KEY"):
        models.append(HAIKU_MODEL)
    if env.get("MELIOUS_API_KEY"):
        models.append(MELIOUS_MODEL)
    return models


def test_filter_schema_is_accepted_by_each_configured_model() -> None:
    """Send one short extraction. A schema rejection fails this test."""
    try:
        env = read_env_file()
    except SystemExit:
        pytest.skip("No .env file.")
    models = _configured_models(env)
    if not models:
        pytest.skip("No model API key is configured.")
    products = JsonSource().load_products()
    failures: list[str] = []
    for model in models:
        client = client_for_model(model, env)
        try:
            result = Advisor(products, client).extract(_PROBE)
        except (ModelError, ProviderError) as exc:
            failures.append(f"{model}: {exc}")
            continue
        finally:
            client.close()
        if not result.value.search_query.strip():
            failures.append(f"{model}: empty search_query")
        if model.startswith("claude") and client.effort_accepted is not True:
            failures.append(f"{model}: output_config.effort accepted={client.effort_accepted}")
    if failures:
        pytest.fail("\n".join(failures))
