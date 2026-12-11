"""Harness metrics, dry-run, and resume. No provider is called."""

from decimal import Decimal

import pytest

from advisor import REPO_ROOT
from advisor.product import Product
from evals.arms import Arm
from evals.compare import compare_questions
from evals.compare import main as compare_main
from evals.estimate import calls_for
from evals.gold import Question, load_questions
from evals.metrics import (
    majority_pass,
    mcnemar_p_value,
    metric_dropped,
    percentile,
    small_talk_ok,
    states_out_of_stock,
)
from evals.pricing import call_cost, load_prices
from evals.run_eval import Job, execute_pending, load_done, main, pending_jobs
from evals.score import group_metrics


def test_dry_run_sends_nothing_and_prints_price_dates(monkeypatch, capsys):
    def fail(*_args, **_kwargs):
        raise AssertionError("provider client")

    monkeypatch.setattr("advisor.llm.client_for_model", fail)
    monkeypatch.setattr("advisor.index.build_index", fail)
    main(["--dry-run", "--limit", "1", "--runs", "1", "--arms", "haiku"])
    output = capsys.readouterr().out
    assert "No requests were sent." in output
    assert "anthropic: 2" in output
    priced = [line for line in output.splitlines() if line.startswith("- claude-haiku-5-5:")]
    assert priced
    assert all("retrieved 2026-12-02" in line for line in priced)
    assert "gemma-4-31b" not in output


def test_dry_run_prices_every_selected_arm(capsys):
    main(["--dry-run"])
    output = capsys.readouterr().out
    for model in (
        "claude-haiku-5-5",
        "gemma-4-31b",
        "deepseek-v4-flash-0731",
        "mistral-small-4-119b-instruct",
    ):
        lines = [line for line in output.splitlines() if line.startswith(f"- {model}:")]
        assert lines
        assert all("retrieved 2026-12-02" in line for line in lines)
    assert "retrieved 2026-12-02" in output.split("fx:", 1)[1].splitlines()[0]
    questions = load_questions()
    per_arm = sum(calls_for(question) for question in questions) * 3
    assert f"  anthropic: {per_arm}" in output
    assert f"  melious: {per_arm * 3}" in output


def test_judge_is_rejected():
    with pytest.raises(SystemExit, match="judge"):
        main(["--dry-run", "--arms", "judge"])


def test_extend_skips_stored_rows_and_quota_stops_the_provider(tmp_path):
    questions = (_question("q01"), _question("q02"))
    arms = (
        Arm("haiku", "anthropic", "claude-haiku-5-5"),
        Arm("gemma-4-31b", "melious", "gemma-4-31b"),
        Arm("deepseek-v4-flash", "melious", "deepseek-v4-flash-0731"),
    )
    path = tmp_path / "results.jsonl"
    calls: list[str] = []

    def execute(job: Job) -> dict:
        calls.append(job.arm.name)
        quota = job.arm.name == "gemma-4-31b"
        return _row(job, quota=quota, provider_error="billing" if quota else None)

    execute_pending(path, pending_jobs(list(questions), arms, 1, set()), execute, concurrency=1)
    assert calls == ["haiku", "haiku", "gemma-4-31b"]
    done = load_done(path)
    assert ("q01", "gemma-4-31b", 1) in done
    assert ("q02", "gemma-4-31b", 1) not in done
    remaining = pending_jobs(list(questions), arms, 1, done)
    assert [(job.question.id, job.arm.name) for job in remaining] == [
        ("q02", "gemma-4-31b"),
        ("q01", "deepseek-v4-flash"),
        ("q02", "deepseek-v4-flash"),
    ]


def test_haiku_tier_and_melious_fx():
    prices = load_prices(REPO_ROOT / "evals" / "pricing.yaml")
    # 1_000 * $0.10 + 2_000 * $0.50, per 1M tokens, on the tier under 100k input.
    assert call_cost(prices, "claude-haiku-5-5", 1_000, 2_000) == Decimal("0.0011")
    assert call_cost(prices, "claude-haiku-5-5", 100_000, 0) == Decimal("0.01")
    assert call_cost(prices, "claude-haiku-5-5", 100_001, 0) == (
        Decimal(100_001) * Decimal("0.50") / Decimal(1_000_000)
    )
    assert call_cost(prices, "gemma-4-31b", 1_000_000, 0) == Decimal("0.10") * Decimal("1.0907")


def test_majority_and_mcnemar():
    assert majority_pass([True, True, False])
    assert not majority_pass([True, False, False])
    assert mcnemar_p_value([True, True], [True, False]) == 1
    assert mcnemar_p_value([True] * 5, [False] * 5) == pytest.approx(2 / 32)
    assert not metric_dropped([True, True, False], [False, True, False])
    assert metric_dropped([True, True], [False, False])
    assert percentile([1, 2, 3, 4], 0.5) == pytest.approx(2.5)


def test_stock_phrases_are_case_insensitive():
    assert states_out_of_stock("It is Currently Unavailable.")
    assert states_out_of_stock("sold out")
    assert states_out_of_stock("not in stock")
    assert not states_out_of_stock("It is in stock.")


def test_small_talk_rejects_a_refusal_template():
    refusal = "I can only help with coffee products from this shop."
    assert small_talk_ok("Hello.", [], [refusal])
    assert not small_talk_ok(refusal, [], [refusal])
    assert not small_talk_ok("Hello.", [{"product_number": "KB-1"}], [refusal])


def test_constraint_rate_is_beside_the_recommendation_rate():
    questions = {
        "q01": _question(
            "q01",
            constraints={"max_price": 20, "category": "Fully automatic machines"},
        )
    }
    products = {
        "KB-1": Product(
            id="1",
            product_number="KB-1",
            name="Cup",
            manufacturer="Hearthline",
            category="Fully automatic machines",
            price_gross=10,
            stock=4,
            properties={},
            description="A cup.",
        )
    }
    records = [
        _record("q01", recommendations=[{"product_number": "KB-1", "stock": 4}]),
        _record("q01", run=2, recommendations=[]),
    ]
    metrics = group_metrics(records, questions, products, {"out_of_scope": "No."})
    assert metrics["constraint_rate"] == 1
    assert metrics["recommendation_rate"] == 0.5
    assert metrics["constraint_rows"] == 2
    assert metrics["top3"] == 0.5


def test_compare_reports_majority_flips_and_mcnemar():
    questions = [
        _question("q41", category="small_talk", behaviour="small_talk", expected=()),
        _question("q42", category="small_talk", behaviour="small_talk", expected=()),
        _question("q01"),
    ]
    refusal = "I can only help with coffee products from this shop."
    refusals = {"out_of_scope": refusal, "competitor": "shop", "injection": "catalog"}

    def runs(question_id: str, answer: str, *, hit: bool) -> list[dict]:
        rows = []
        for run in (1, 2, 3):
            row = _record(
                question_id,
                run=run,
                retrieved=["KB-1"] if hit else [],
                recommendations=[{"product_number": "KB-1"}] if hit else [],
            )
            row["answer"] = answer
            rows.append(row)
        return rows

    baseline = {
        "q41": runs("q41", refusal, hit=False),
        "q42": runs("q42", refusal, hit=False),
        "q01": runs("q01", "This one.", hit=True),
    }
    experiment = {
        "q41": runs("q41", "Hello.", hit=False),
        "q42": runs("q42", "Hello.", hit=False),
        "q01": runs("q01", "Nothing yet.", hit=False),
    }
    rows = {
        row["metric"]: row
        for row in compare_questions(baseline, experiment, questions, {}, refusals)
    }
    assert rows["small_talk"]["baseline"] == 0
    assert rows["small_talk"]["experiment"] == 2
    assert rows["small_talk"]["fail_to_pass"] == ["q41", "q42"]
    assert rows["small_talk"]["dropped"] is False
    assert rows["small_talk"]["p"] == pytest.approx(0.5)
    assert rows["top3"]["pass_to_fail"] == ["q01"]
    assert rows["top3"]["dropped"] is False


def test_compare_missing_run_exits(tmp_path):
    with pytest.raises(SystemExit, match="results.jsonl"):
        compare_main(["baseline-haiku", "exp-small-talk", "--root", str(tmp_path)])


def test_small_talk_estimate_is_one_call():
    question = _question("q41", category="small_talk", behaviour="small_talk", expected=())
    assert calls_for(question) == 1


def _question(
    question_id: str,
    *,
    category: str = "typical",
    behaviour: str = "recommend",
    expected: tuple[str, ...] = ("KB-1",),
    constraints: dict | None = None,
) -> Question:
    return Question(
        question_id,
        category,
        (("user", "A long enough shopper message."),),
        behaviour,
        expected,
        constraints,
        None,
    )


def _row(job: Job, *, quota: bool = False, provider_error: str | None = None) -> dict:
    return {
        "question_id": job.question.id,
        "arm": job.arm.name,
        "provider": job.arm.provider,
        "model": job.arm.model,
        "run": job.run,
        "answer": "",
        "recommendations": [],
        "retrieved_numbers": [],
        "filters": {},
        "input_tokens": 0,
        "output_tokens": 0,
        "latency_seconds": 0.0,
        "cost_usd": "0.00000000",
        "malformed_outputs": 0,
        "invented_numbers": [],
        "not_retrieved_numbers": [],
        "model_error": None,
        "provider_error": provider_error,
        "quota": quota,
    }


def _record(
    question_id: str,
    *,
    run: int = 1,
    recommendations: list[dict] | None = None,
    retrieved: list[str] | None = None,
) -> dict:
    return {
        "question_id": question_id,
        "arm": "haiku",
        "run": run,
        "provider_error": None,
        "model_error": None,
        "malformed_outputs": 0,
        "recommendations": recommendations or [],
        "retrieved_numbers": retrieved if retrieved is not None else ["KB-1"],
        "invented_numbers": [],
        "not_retrieved_numbers": [],
        "answer": "Here is one.",
        "latency_seconds": 0.2,
        "cost_usd": "0.001",
    }
