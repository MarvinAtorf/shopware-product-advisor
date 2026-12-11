"""Report metrics from stored rows. No provider is called."""

from advisor import REPO_ROOT
from advisor.product import Product
from evals.gold import Question
from evals.pareto import ParetoPoint, pareto_front
from evals.report import (
    build_report,
    classify_model_error,
    classify_provider_error,
    code_composite,
    write_plots,
)
from evals.score import view_metrics

REFUSALS = {
    "out_of_scope": "I can only help with coffee products from this shop.",
    "competitor": "I can only help with products from this shop.",
    "injection": "I can only help with coffee products from this shop.",
}


def _question() -> Question:
    return Question(
        id="q41",
        category="small_talk",
        messages=(("user", "Hello"),),
        expected_behaviour="small_talk",
        expected_any=(),
        constraints=None,
        note=None,
    )


def _turn(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "question_id": "q41",
        "run": 1,
        "answer": "Hello.",
        "recommendations": [],
        "retrieved_numbers": [],
        "malformed_outputs": 0,
        "invented_numbers": [],
        "not_retrieved_numbers": [],
        "model_error": None,
        "provider_error": None,
        "latency_seconds": 1.5,
        "cost_usd": "0.00100000",
    }
    row.update(overrides)
    return row


def test_primary_counts_an_empty_error_as_a_small_talk_failure() -> None:
    questions = {"q41": _question()}
    records = [
        _turn(run=1),
        _turn(
            run=2,
            answer="",
            provider_error="Melious request failed with status 503",
            latency_seconds=0.0,
            cost_usd="0",
        ),
    ]
    primary = view_metrics(records, questions, {}, REFUSALS, view="primary")
    secondary = view_metrics(records, questions, {}, REFUSALS, view="secondary")
    assert primary["small_talk_rate"] == 0.5
    assert secondary["small_talk_rate"] == 1.0
    assert secondary["scored_turns"] == 1
    assert primary["latency_p50"] == 0.75
    assert secondary["latency_p50"] == 1.5
    assert primary["cost_per_completed"] == 0.001
    assert secondary["cost_per_completed"] == 0.001


def test_primary_parse_keeps_model_errors_in_the_denominator() -> None:
    question = Question(
        id="q01",
        category="typical",
        messages=(("user", "A fully automatic machine"),),
        expected_behaviour="recommend",
        expected_any=("KB-1",),
        constraints={"category": "Fully automatic machines"},
        note=None,
    )
    product = Product(
        id="1",
        product_number="KB-1",
        name="Sample",
        manufacturer="Hearthline",
        category="Fully automatic machines",
        price_gross=100.0,
        stock=2,
        properties={},
        description="",
    )
    clean = _turn(
        question_id="q01",
        answer="Sample is in stock.",
        recommendations=[{"product_number": "KB-1", "stock": 2}],
        retrieved_numbers=["KB-1"],
    )
    failed = _turn(
        question_id="q01",
        run=2,
        answer="",
        model_error="input_value='None'",
        retrieved_numbers=["KB-1"],
    )
    questions = {"q01": question}
    products = {"KB-1": product}
    primary = view_metrics([clean, failed], questions, products, REFUSALS, view="primary")
    secondary = view_metrics([clean, failed], questions, products, REFUSALS, view="secondary")
    assert primary["parse_rate"] == 0.5
    assert secondary["parse_rate"] == 1.0
    assert primary["hit_rate_at_5"] == 0.5
    assert secondary["hit_rate_at_5"] == 1.0
    assert primary["constraint_rate"] == 0.5
    assert secondary["constraint_rate"] == 1.0


def test_error_buckets_match_stored_messages() -> None:
    tool = 'Melious request failed with status 503: "valid tool call"'
    server = "Melious request failed with status 503: server had an error"
    assert classify_provider_error(tool) == "invalid_tool_call"
    assert classify_provider_error(server) == "http_503"
    assert classify_provider_error("status 429 rate limit") == "rate_limit"
    assert classify_provider_error("request timed out") == "timeout"
    assert classify_model_error("input_value='None'") == "string_none"
    assert classify_model_error("did not call record_structured_output") == "no_tool_call"


def test_code_composite_is_the_mean_of_the_targeted_rates() -> None:
    metrics = {key: 0.5 for key in (
        "parse_rate",
        "hit_rate_at_5",
        "top3",
        "constraint_rate",
        "refusal_rate",
        "small_talk_rate",
        "stock_rate",
    )}
    metrics["clarify_rate"] = 1.0
    assert code_composite(metrics) == 0.5


def test_pareto_keeps_a_cheaper_lower_composite() -> None:
    haiku = ParetoPoint("haiku", "Haiku", 0.9, cost_per_completed=0.002)
    gemma = ParetoPoint("gemma", "Gemma", 0.4, cost_per_completed=0.001)
    dominated = ParetoPoint("mistral", "Mistral", 0.2, cost_per_completed=0.003)
    assert [point.arm for point in pareto_front([haiku, gemma, dominated])] == ["gemma", "haiku"]


def test_plots_write_pngs(tmp_path) -> None:
    points = [ParetoPoint("haiku", "Haiku", 0.9, 0.0008)]
    latency = [{"label": "Haiku", "p50": 4.0, "p95": 7.0}]
    write_plots(tmp_path, points, latency)
    assert (tmp_path / "report_pareto.png").stat().st_size > 0
    assert (tmp_path / "report_latency.png").stat().st_size > 0


def test_comparison_report_leads_with_primary_rates() -> None:
    text, points, _latency = build_report(REPO_ROOT)
    headline = text.index("## Headline metrics")
    secondary = text.index("## Secondary metrics")
    assert headline < secondary
    assert "0.044 (6/135)" in text
    assert "0.079" in text
    assert "input_value='None'" in text
    assert "would likely recover most of them" in text
    assert "target >= 0.95 met in 2 of 3 runs (0.951 / 0.958 / 0.915)" in text
    assert "the difference is not significant (p = 0.50)" in text
    assert "run-to-run noise" in text
    assert "all stored rows" not in text
    headline_block = text[headline:secondary]
    assert "Cost per usable reply" in headline_block
    assert "Mistral's $0.0218 is high because 70 billed replies were rejected." in text
    assert "Latency p50" not in headline_block
    assert "Latency p50" in text[secondary:]
    assert text.index("The default model for this prototype is Haiku") < headline
    assert [point.arm for point in points][0] == "haiku"
    gemma_line = next(line for line in text.splitlines() if line.startswith("| Parse |"))
    assert "1.000 (62/" not in gemma_line
