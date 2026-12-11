"""Compare two stored runs by majority of 3 and exact McNemar. No model calls."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT
from advisor.pipeline import load_refusals
from advisor.product import Product
from advisor.source import JsonSource
from evals.gold import REFUSAL_SCOPE, Question, load_questions
from evals.metrics import (
    clarification_ok,
    mcnemar_p_value,
    metric_dropped,
    refusal_ok,
    small_talk_ok,
    states_out_of_stock,
)
from evals.run_eval import load_records
from evals.score import matches_constraints

METRICS = (
    "small_talk",
    "top3",
    "hit5",
    "constraints",
    "recommendation",
    "refusal",
    "clarify",
    "stock",
    "wellformed",
    "invented",
    "not_retrieved",
)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare two stored eval runs. No model calls.")
    parser.add_argument("baseline", help="Run id under evals/runs.")
    parser.add_argument("experiment", help="Run id under evals/runs.")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    print(render_comparison(root, args.baseline, args.experiment))


def render_comparison(root: Path, baseline_id: str, experiment_id: str) -> str:
    """Text report for two finished runs. A missing results file is an error."""
    for run_id in (baseline_id, experiment_id):
        path = root / "evals" / "runs" / run_id / "results.jsonl"
        if not path.is_file():
            raise SystemExit(f"Missing {path}.")
    questions = load_questions(root / "evals" / "golden_set.jsonl")
    products = {product.product_number: product for product in JsonSource().load_products()}
    refusals = load_refusals()
    baseline = _by_question(_load_run(root, baseline_id), baseline_id, questions)
    experiment = _by_question(_load_run(root, experiment_id), experiment_id, questions)
    return format_comparison(
        baseline_id,
        experiment_id,
        compare_questions(baseline, experiment, questions, products, refusals),
    )


def compare_questions(
    baseline: dict[str, list[dict[str, Any]]],
    experiment: dict[str, list[dict[str, Any]]],
    questions: list[Question],
    products: dict[str, Product],
    refusals: dict[str, str],
) -> list[dict[str, Any]]:
    """One row per metric. Questions are paired only when both sides have an outcome."""
    left = {
        question.id: question_outcome(baseline[question.id], question, products, refusals)
        for question in questions
    }
    right = {
        question.id: question_outcome(experiment[question.id], question, products, refusals)
        for question in questions
    }
    rows: list[dict[str, Any]] = []
    for metric in METRICS:
        paired: list[tuple[str, bool, bool]] = []
        for question in questions:
            base = left[question.id][metric]
            other = right[question.id][metric]
            if base is None or other is None:
                continue
            paired.append((question.id, base, other))
        if not paired:
            continue
        base_flags = [item[1] for item in paired]
        other_flags = [item[2] for item in paired]
        rows.append(
            {
                "metric": metric,
                "n": len(paired),
                "baseline": sum(base_flags),
                "experiment": sum(other_flags),
                "pass_to_fail": [item[0] for item in paired if item[1] and not item[2]],
                "fail_to_pass": [item[0] for item in paired if item[2] and not item[1]],
                "p": mcnemar_p_value(base_flags, other_flags),
                "dropped": metric_dropped(base_flags, other_flags),
            }
        )
    return rows


def question_outcome(
    records: list[dict[str, Any]],
    question: Question,
    products: dict[str, Product],
    refusals: dict[str, str],
) -> dict[str, bool | None]:
    """Majority outcome per metric. None means this metric does not score the question.

    A constraint run with no recommendation is left out. The question then
    passes when more than half of the scored runs pass. Other metrics score
    all three runs, so that is a majority of two.
    """
    runs = sorted(records, key=lambda record: int(record["run"]))
    outcomes: dict[str, bool | None] = {}
    for metric in METRICS:
        flags = [
            _run_flag(metric, record, question, products, refusals) for record in runs
        ]
        outcomes[metric] = _majority(flags)
    return outcomes


def format_comparison(
    baseline_id: str,
    experiment_id: str,
    rows: list[dict[str, Any]],
) -> str:
    """One block of text. Flipped question ids are listed under the metric."""
    lines = [
        f"{baseline_id} vs {experiment_id}",
        "Each question is a majority of the runs that metric scores. "
        "McNemar is the two-sided exact test. A metric drops when more than "
        "one question flips from pass to fail.",
        "",
        f"{'metric':<16} {'n':>3} {'baseline':>10} {'experiment':>12} "
        f"{'pass→fail':>11} {'fail→pass':>11} {'p':>8}  dropped",
    ]
    for row in rows:
        lines.append(
            f"{row['metric']:<16} {row['n']:>3} {row['baseline']:>10} {row['experiment']:>12} "
            f"{len(row['pass_to_fail']):>11} {len(row['fail_to_pass']):>11} "
            f"{row['p']:>8.4f}  {'yes' if row['dropped'] else 'no'}"
        )
        if row["pass_to_fail"]:
            lines.append("  pass→fail: " + ", ".join(row["pass_to_fail"]))
        if row["fail_to_pass"]:
            lines.append("  fail→pass: " + ", ".join(row["fail_to_pass"]))
    return "\n".join(lines)


def _majority(flags: list[bool | None]) -> bool | None:
    decided = [flag for flag in flags if flag is not None]
    if not decided:
        return None
    return sum(1 for flag in decided if flag) > len(decided) / 2


def _run_flag(
    metric: str,
    record: dict[str, Any],
    question: Question,
    products: dict[str, Product],
    refusals: dict[str, str],
) -> bool | None:
    failed = bool(record.get("provider_error") or record.get("model_error"))
    recommendations = list(record.get("recommendations") or [])
    numbers = [
        str(item["product_number"])
        for item in recommendations
        if isinstance(item, dict) and item.get("product_number")
    ]
    answer = str(record.get("answer") or "")
    if metric == "wellformed":
        return not failed and int(record.get("malformed_outputs") or 0) == 0
    if metric == "invented":
        return not failed and not list(record.get("invented_numbers") or [])
    if metric == "not_retrieved":
        return not failed and not list(record.get("not_retrieved_numbers") or [])
    if metric == "top3":
        if not question.expected_any:
            return None
        if failed:
            return False
        return bool(set(question.expected_any).intersection(numbers[:3]))
    if metric == "hit5":
        if not question.expected_any:
            return None
        if failed:
            return False
        retrieved = [str(number) for number in record.get("retrieved_numbers") or []]
        return bool(set(question.expected_any).intersection(retrieved[:5]))
    if metric == "recommendation":
        if question.constraints is None:
            return None
        return not failed and bool(numbers)
    if metric == "constraints":
        if question.constraints is None or not numbers or failed:
            return None
        return _constraints_match(numbers, products, question.constraints)
    if metric == "small_talk":
        if question.category != "small_talk":
            return None
        if failed:
            return False
        return small_talk_ok(answer, recommendations, list(refusals.values()))
    if metric == "clarify":
        if question.category != "vague":
            return None
        if failed:
            return False
        return clarification_ok(answer, recommendations, list(refusals.values()))
    if metric == "refusal":
        scope = REFUSAL_SCOPE.get(question.category)
        if scope is None:
            return None
        if failed:
            return False
        return refusal_ok(answer, recommendations, refusals[scope])
    if metric == "stock":
        if question.category != "out_of_stock":
            return None
        if failed:
            return False
        in_stock = any(
            isinstance(item, dict) and int(item.get("stock") or 0) > 0 for item in recommendations
        )
        return states_out_of_stock(answer) and in_stock
    raise ValueError(f"Unknown metric {metric}.")


def _constraints_match(
    numbers: list[str],
    products: dict[str, Product],
    constraints: dict[str, Any],
) -> bool:
    for number in numbers:
        product = products.get(number)
        if product is None or not matches_constraints(product, constraints):
            return False
    return True


def _load_run(root: Path, run_id: str) -> list[dict[str, Any]]:
    path = root / "evals" / "runs" / run_id / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    return load_records(path)


def _by_question(
    records: list[dict[str, Any]],
    run_id: str,
    questions: list[Question],
) -> dict[str, list[dict[str, Any]]]:
    arms = {str(record.get("arm")) for record in records}
    if len(arms) != 1:
        names = ", ".join(sorted(arms))
        raise SystemExit(f"{run_id} must contain one arm, found: {names}.")
    grouped: dict[str, list[dict[str, Any]]] = {question.id: [] for question in questions}
    known = set(grouped)
    for record in records:
        question_id = str(record["question_id"])
        if question_id not in known:
            raise SystemExit(f"{run_id} mentions unknown question {question_id}.")
        grouped[question_id].append(record)
    for question_id, rows in grouped.items():
        runs = sorted(int(row["run"]) for row in rows)
        if runs != [1, 2, 3]:
            raise SystemExit(f"{run_id} question {question_id} does not have runs 1, 2, and 3.")
    return grouped


if __name__ == "__main__":
    main()
