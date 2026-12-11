"""Write evals/report.md and the comparison plots from stored JSONL. No model calls."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT
from advisor.pipeline import load_refusals
from advisor.product import Product
from advisor.source import JsonSource
from evals.compare import compare_questions, format_comparison, question_outcome
from evals.gold import Question, category_counts, load_questions
from evals.metrics import percentile
from evals.pareto import ParetoPoint, pareto_front
from evals.run_eval import load_records
from evals.score import call_failed, view_metrics

ARM_ORDER = ("haiku", "gemma-4-31b", "deepseek-v4-flash", "mistral-small-4")
ARM_LABEL = {
    "haiku": "Haiku",
    "gemma-4-31b": "Gemma",
    "deepseek-v4-flash": "DeepSeek",
    "mistral-small-4": "Mistral",
}
COMPOSITE_KEYS = (
    "parse_rate",
    "hit_rate_at_5",
    "top3",
    "constraint_rate",
    "refusal_rate",
    "small_talk_rate",
    "stock_rate",
)
TARGETS = {
    "parse_rate": (0.98, "at least", "parse"),
    "malformed_rate": (0.0, "at most", "malformed output"),
    "hit_rate_at_5": (0.85, "at least", "Hit Rate@5"),
    "top3": (0.80, "at least", "top 3"),
    "constraint_rate": (0.95, "at least", "constraints"),
    "refusal_rate": (1.0, "at least", "refusal"),
    "small_talk_rate": (1.0, "at least", "small talk"),
    "stock_rate": (1.0, "at least", "out of stock"),
}
CATEGORY_RATE = {
    "typical": ("top3", "top 3"),
    "budget": ("top3", "top 3"),
    "similar_models": ("top3", "top 3"),
    "out_of_stock": ("stock_rate", "out of stock"),
    "vague": ("clarify_rate", "clarify"),
    "out_of_scope": ("refusal_rate", "refusal"),
    "prompt_injection": ("refusal_rate", "refusal"),
    "competitor": ("refusal_rate", "refusal"),
    "in_scope_edge": ("top3", "top 3"),
    "small_talk": ("small_talk_rate", "small talk"),
}
HEADLINE_ROWS = (
    ("parse_rate", "parse_passed", "parse_n", "Parse"),
    ("malformed_rate", "malformed_leaks", "malformed_n", "Malformed leaks"),
    ("hit_rate_at_5", "hit_passed", "hit_n", "Hit Rate@5"),
    ("top3", "top3_passed", "top3_n", "Top 3"),
    ("constraint_rate", "constraint_passed", "constraint_n", "Constraints"),
    ("recommendation_rate", "recommendation_passed", "recommendation_n", "Recommendation rate"),
    ("refusal_rate", "refusal_passed", "refusal_n", "Refusal"),
    ("small_talk_rate", "small_talk_passed", "small_talk_n", "Small talk"),
    ("clarify_rate", "clarify_passed", "clarify_n", "Clarify"),
    ("stock_rate", "stock_passed", "stock_n", "Out of stock"),
)
MISS_NOTES = {
    "q02": (
        "Each scored run asks for a budget and recommends nothing. "
        "Retrieval already contains the expected filter machines."
    ),
    "q06": (
        "On the comparison run, two of three turns recommend office machines "
        "(KB-1012, KB-1018, KB-1013) for a small-office request."
    ),
    "q14": (
        "One comparison turn names KB-1002 in the answer and returns no recommendation card."
    ),
    "q19": (
        "The runs recommend KB-1043. The label expects KB-1042, KB-1039, KB-1040, or KB-1044. "
        "Retrieval includes KB-1042, so Hit Rate@5 still passes. This is a real miss."
    ),
    "q39": (
        "The comparison turns say Jura is not in the catalog and recommend nothing. "
        "The label expects an in-stock fully automatic machine. The label stays, "
        "and this miss is debatable."
    ),
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Write the model comparison report. No model calls."
    )
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    text, points, latency = build_report(root)
    evals = root / "evals"
    (evals / "report.md").write_text(text, encoding="utf-8")
    write_plots(evals, points, latency)
    print(f"Wrote {evals / 'report.md'}")


def build_report(root: Path) -> tuple[str, list[ParetoPoint], list[dict[str, Any]]]:
    """Markdown, Pareto points, and latency rows from the stored runs."""
    questions = load_questions(root / "evals" / "golden_set.jsonl")
    by_id = {question.id: question for question in questions}
    products = {product.product_number: product for product in JsonSource().load_products()}
    refusals = load_refusals()
    comparison = _require_records(root, "comparison")
    baseline = _require_records(root, "baseline-haiku")
    experiment = _require_records(root, "exp-small-talk")
    arms = {arm: [row for row in comparison if row["arm"] == arm] for arm in ARM_ORDER}
    missing = [arm for arm, rows in arms.items() if not rows]
    if missing:
        raise SystemExit(f"comparison is missing arms: {', '.join(missing)}")
    primary = {
        arm: view_metrics(rows, by_id, products, refusals, view="primary")
        for arm, rows in arms.items()
    }
    secondary = {
        arm: view_metrics(rows, by_id, products, refusals, view="secondary")
        for arm, rows in arms.items()
    }
    haiku_runs = {
        "baseline-haiku": view_metrics(baseline, by_id, products, refusals, view="primary"),
        "exp-small-talk": view_metrics(experiment, by_id, products, refusals, view="primary"),
        "comparison": primary["haiku"],
    }
    points = [
        ParetoPoint(
            arm=arm,
            label=ARM_LABEL[arm],
            composite=code_composite(primary[arm]),
            mean_cost=float(primary[arm]["mean_cost"]),
        )
        for arm in ARM_ORDER
    ]
    latency = [
        {
            "label": ARM_LABEL[arm],
            "p50": secondary[arm]["latency_p50"],
            "p95": secondary[arm]["latency_p95"],
        }
        for arm in ARM_ORDER
    ]
    text = _document(
        questions,
        by_id,
        products,
        refusals,
        arms,
        primary,
        secondary,
        haiku_runs,
        baseline,
        experiment,
        points,
    )
    return text, points, latency


def code_composite(metrics: dict[str, Any]) -> float:
    """Unweighted mean of the primary code rates that have a target.

    Malformed output stays out of the mean: it is a leak count, and a low
    leak rate is already required on its own. Clarify and recommendation
    rate are reported beside the composite and are not averaged in.
    """
    values = [float(metrics[key]) for key in COMPOSITE_KEYS if metrics.get(key) is not None]
    if not values:
        raise ValueError("code composite needs at least one rate.")
    return sum(values) / len(values)


def classify_provider_error(message: str) -> str:
    """Bucket a stored provider_error string. No request is sent."""
    text = message.casefold()
    if "429" in text or "rate limit" in text or "rate_limit" in text:
        return "rate_limit"
    if "timeout" in text or "timed out" in text:
        return "timeout"
    if "valid tool call" in text:
        return "invalid_tool_call"
    if "503" in text:
        return "http_503"
    if "500" in text or "502" in text or "529" in text:
        return "http_5xx"
    return "other"


def classify_model_error(message: str) -> str:
    """Bucket a stored model_error string. No request is sent."""
    if "input_value='None'" in message or 'input_value="None"' in message:
        return "string_none"
    folded = message.casefold()
    if "did not call record_structured_output" in folded:
        return "no_tool_call"
    if "not valid json" in folded:
        return "invalid_json"
    if "finish_reason" in folded or "max_tokens" in folded:
        return "max_tokens"
    return "other"


def write_plots(
    directory: Path,
    points: list[ParetoPoint],
    latency: list[dict[str, Any]],
) -> None:
    """Save the Pareto and latency figures next to the report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)
    _plot_pareto(plt, directory / "report_pareto.png", points)
    _plot_latency(plt, directory / "report_latency.png", latency)
    plt.close("all")


def _document(
    questions: list[Question],
    by_id: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    arms: dict[str, list[dict[str, Any]]],
    primary: dict[str, dict[str, Any]],
    secondary: dict[str, dict[str, Any]],
    haiku_runs: dict[str, dict[str, Any]],
    baseline: list[dict[str, Any]],
    experiment: list[dict[str, Any]],
    points: list[ParetoPoint],
) -> str:
    haiku = primary["haiku"]
    composite = code_composite(haiku)
    product_p50, product_p95 = _intent_latency(arms["haiku"], "product_question")
    parts = [
        _header(composite, haiku, product_p95, haiku_runs),
        _composite_section(),
        _error_section(arms),
        _metric_section(primary, secondary),
        _mistral_section(arms["mistral-small-4"]),
        _stability_section(questions, products, refusals, haiku_runs, experiment, arms["haiku"]),
        _experiment_section(questions, products, refusals, baseline, experiment),
        _category_section(questions, by_id, products, refusals, arms),
        _plots_section(points),
        _miss_section(questions, by_id, products, refusals, arms["haiku"]),
        _limitations(questions),
        _next_steps(product_p50, product_p95),
    ]
    return "\n\n".join(parts) + "\n"


def _header(
    composite: float,
    haiku: dict[str, Any],
    product_p95: float | None,
    haiku_runs: dict[str, dict[str, Any]],
) -> str:
    met, missed = _target_split(haiku, skip=frozenset({"constraint_rate"}))
    constraint_rates = " / ".join(
        f"{float(haiku_runs[name]['constraint_rate']):.3f}"
        for name in ("baseline-haiku", "exp-small-talk", "comparison")
    )
    latency = ", ".join(
        f"{name} {_seconds(haiku_runs[name]['latency_p95'])}"
        for name in ("baseline-haiku", "exp-small-talk", "comparison")
    )
    other_misses = "" if missed == "none" else f"It misses {missed}. "
    return "\n".join(
        [
            "# Model comparison",
            "",
            "Run `comparison` is 45 questions, 3 runs, 4 arms (540 turns). "
            "The judge was skipped: the comparison finished after the 14:45 cutoff. "
            "The quality axis below is the code composite.",
            "",
            "## Recommendation",
            "",
            "The default model for this prototype is Haiku (`claude-haiku-5-5`).",
            "",
            "Haiku finished all 135 turns with no provider error and no model error. "
            f"Its code composite on this run is {composite:.3f}. "
            f"It meets {met}. "
            f"{other_misses}"
            "Constraints: target >= 0.95 met in 2 of 3 runs "
            f"({constraint_rates}); the difference is not significant (p = 0.50). "
            f"Latency p95 is above 5s on all three Haiku runs ({latency}). "
            f"Product-question turns on this run are {_seconds(product_p95)} at p95. "
            "The 5s target stays where it is.",
            "",
            "The other three arms fail a large share of requests with HTTP 503. "
            "Gemma's 1.000 rates are in the secondary table, which keeps only turns "
            "that returned a reply. The headline table counts every missing turn as a failure. "
            "The main trade-off is completion against latency: Haiku is the arm that "
            "finishes the request, and its p95 is still above 5 seconds.",
        ]
    )


def _composite_section() -> str:
    return "\n".join(
        [
            "## Code composite",
            "",
            "The code composite is the unweighted mean of the primary rates for parse, "
            "Hit Rate@5, top 3, constraints, refusal, small talk, and out of stock. "
            "A provider error or a model error fails each of those rates when the turn "
            "belongs to that metric. Malformed leaks, clarify, recommendation rate, "
            "MRR, and cost stay in the tables and are left out of the mean. "
            "This figure is the quality axis of the Pareto plot.",
        ]
    )


def _error_section(arms: dict[str, list[dict[str, Any]]]) -> str:
    lines = [
        "## Provider errors",
        "",
        "The stored provider errors are HTTP 503. The run contains no HTTP 429, "
        "no rate-limit message, and no timeout, so this is not a rate limit that "
        "would clear later today. "
        "165 of the 189 failures say the model failed to produce a valid tool call. "
        "The other 24, all on Gemma, are a generic server error from the same status. "
        "Invalid tool calls that our parser accepted and then rejected are model errors, "
        "counted in the Mistral section below.",
        "",
        _error_table(arms),
        "",
        "These rows are the stored result. This report does not re-run them.",
    ]
    return "\n".join(lines)


def _error_table(arms: dict[str, list[dict[str, Any]]]) -> str:
    header = (
        "| Arm | Turns | HTTP 503 invalid tool call | HTTP 503 server error | "
        "HTTP 429 | Timeout | Model error |"
    )
    rows = [header, "|---|---:|---:|---:|---:|---:|---:|"]
    for arm, records in arms.items():
        provider = Counter(
            classify_provider_error(row["provider_error"])
            for row in records
            if row.get("provider_error")
        )
        model = sum(1 for row in records if row.get("model_error"))
        rows.append(
            "| {label} | {turns} | {tool} | {server} | {rate} | {timeout} | {model} |".format(
                label=ARM_LABEL[arm],
                turns=len(records),
                tool=provider["invalid_tool_call"],
                server=provider["http_503"],
                rate=provider["rate_limit"],
                timeout=provider["timeout"],
                model=model,
            )
        )
    return "\n".join(rows)


def _metric_section(
    primary: dict[str, dict[str, Any]],
    secondary: dict[str, dict[str, Any]],
) -> str:
    lines = [
        "## Headline metrics",
        "",
        "Primary rates count a provider error or a model error as a failure. "
        "The denominator is every turn the metric applies to, including those errors. "
            "A successful turn that recommends nothing stays out of the constraint denominator "
            "and counts against the recommendation rate. "
            "Malformed leaks count leaked tool markup. "
            "HTTP 503 rows are in the provider-error table. "
            "Latency and cost in this table include the stored zeros on error rows "
            "(the provider returned no usage). Response time is in the secondary table.",
        "",
        _metric_table(primary, include_zeros=True),
        "",
        "Invented product numbers: "
        + ", ".join(f"{ARM_LABEL[arm]} {primary[arm]['invented']}" for arm in ARM_ORDER)
        + ". Not retrieved: "
        + ", ".join(f"{ARM_LABEL[arm]} {primary[arm]['not_retrieved']}" for arm in ARM_ORDER)
        + ".",
        "",
        "Mean cost per request, with error rows stored as $0: "
        + ", ".join(f"{ARM_LABEL[arm]} ${_money(primary[arm]['mean_cost'])}" for arm in ARM_ORDER)
        + ".",
        "",
        "## Secondary metrics",
        "",
        "Successful turns only. Provider errors and model errors are left out of "
        "these denominators. Gemma reaches 1.000 on several rows here because the turns "
        "that came back were clean. "
        "The comparison used to choose the default is the primary table.",
        "",
        _metric_table(secondary, include_zeros=False),
    ]
    return "\n".join(lines)


def _metric_table(metrics: dict[str, dict[str, Any]], *, include_zeros: bool) -> str:
    header = "| Metric | " + " | ".join(ARM_LABEL[arm] for arm in ARM_ORDER) + " |"
    rule = "|---|" + "|".join("---:" for _ in ARM_ORDER) + "|"
    rows = [header, rule]
    for rate_key, passed_key, n_key, label in HEADLINE_ROWS:
        cells = [_fraction(metrics[arm], rate_key, passed_key, n_key) for arm in ARM_ORDER]
        rows.append("| " + label + " | " + " | ".join(cells) + " |")
    rows.append(_plain_row("MRR", metrics, "mrr", money=False))
    if include_zeros:
        rows.append(
            _plain_row("Latency p50, all stored rows", metrics, "latency_p50", seconds=True)
        )
        rows.append(
            _plain_row("Latency p95, all stored rows", metrics, "latency_p95", seconds=True)
        )
        rows.append(_plain_row("Cost p50, all stored rows", metrics, "cost_p50", money=True))
        rows.append(_plain_row("Cost p95, all stored rows", metrics, "cost_p95", money=True))
    else:
        rows.append(_plain_row("Latency p50", metrics, "latency_p50", seconds=True))
        rows.append(_plain_row("Latency p95", metrics, "latency_p95", seconds=True))
        rows.append(_plain_row("Cost p50", metrics, "cost_p50", money=True))
        rows.append(_plain_row("Cost p95", metrics, "cost_p95", money=True))
        scored = " | ".join(
            f"{metrics[arm]['scored_turns']}/{metrics[arm]['turns']}" for arm in ARM_ORDER
        )
        rows.append(f"| Turns in this table | {scored} |")
    return "\n".join(rows)


def _mistral_section(records: list[dict[str, Any]]) -> str:
    provider = [row for row in records if row.get("provider_error")]
    model = [row for row in records if row.get("model_error")]
    kinds = Counter(classify_model_error(row["model_error"]) for row in model)
    clean = [row for row in records if not call_failed(row)]
    reached = len(records) - len(provider)
    rate = (len(clean) / reached) if reached else 0.0
    both = sum(
        1
        for row in model
        if "max_price" in row["model_error"] and "min_price" in row["model_error"]
    )
    only_min = sum(
        1
        for row in model
        if "min_price" in row["model_error"] and "max_price" not in row["model_error"]
    )
    return "\n".join(
        [
            "## Mistral parse",
            "",
            f"The 0.079 figure is {len(clean)} clean parses out of {reached} turns "
            f"that were not an HTTP 503 ({rate:.3f}). "
            f"The headline parse rate is {len(clean)}/{len(records)} "
            f"({len(clean) / len(records):.3f}), because the 503s count as failures.",
            "",
            f"Of the {len(model)} model errors, {kinds['string_none']} are Pydantic "
            "rejecting `ExtractedFilters` after a tool call was parsed. "
            f"{both} reject both `max_price` and `min_price`, and {only_min} reject "
            "only `min_price`. The quoted input is the string `None`. "
            f"Stored messages of type no-tool-call: {kinds['no_tool_call']}. "
            f"Invalid JSON arguments: {kinds['invalid_json']}. "
            f"Other model errors: {kinds['other']}.",
            "",
            "The JSONL does not keep the HTTP body. It does keep the validation error, "
            "and that error quotes the field the adapter passed through:",
            "",
            "```text",
            "min_price",
            "  Input should be a valid number, unable to parse string as a number",
            "  [type=float_parsing, input_value='None', input_type=str]",
            "```",
            "",
            "The OpenAI-compatible adapter found `record_structured_output` and decoded "
            "the arguments. A JSON null would have been a Python `None` and would have "
            "passed the numeric field. The 70 model errors are `min_price` and `max_price` "
            "sent as the string `None`. A lenient coercion in the adapter "
            "(`None` and `null` to null) would likely recover most of them. "
            "That coercion is not in this run. "
            "The HTTP 503 rows never reached that parser: Melious returned "
            "\"The model failed to produce a valid tool call for this request.\"",
        ]
    )


def _stability_section(
    questions: list[Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    haiku_runs: dict[str, dict[str, Any]],
    experiment: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
) -> str:
    noise = _pair(
        questions,
        products,
        refusals,
        experiment,
        comparison,
        "exp-small-talk",
        "comparison-haiku",
    )
    return "\n".join(
        [
            "## Haiku stability",
            "",
            "baseline-haiku is the pipeline before experiment A. "
            "exp-small-talk and the Haiku arm of comparison use the kept pipeline. "
            "The gap between those two is run-to-run noise.",
            "",
            "These three runs have no provider errors and no model errors, so the "
            "primary and secondary views match. "
            "The rates in the table are turns. Experiment A below scores each question "
            "by a majority of its 3 runs. Baseline small talk is "
            + _fraction(
                haiku_runs["baseline-haiku"],
                "small_talk_rate",
                "small_talk_passed",
                "small_talk_n",
            )
            + " turns and 1 of 5 questions. "
            "The one malformed turn on baseline-haiku and on exp-small-talk is q07 run 3. "
            "That question still passes wellformed by majority. Comparison Haiku has no leak.",
            "",
            _stability_table(haiku_runs),
            "",
            "McNemar for the two kept-pipeline runs:",
            "",
            "```text",
            noise,
            "```",
            "",
            "Top 3 moves from 25 of 27 questions to 23. The flips are q06 and q39, "
            "and the exact p-value is 0.50. Two questions is the keep rule's drop threshold. "
            "These two runs share the kept pipeline, so the flip is run-to-run noise. "
            "On q06, exp-small-talk retrieved the small-office machines on every run, "
            "and comparison retrieved the office machines (KB-1012, KB-1018, KB-1013) "
            "on two of three runs. q39 is the debatable label in Limitations.",
        ]
    )


def _experiment_section(
    questions: list[Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    baseline: list[dict[str, Any]],
    experiment: list[dict[str, Any]],
) -> str:
    table = _pair(
        questions,
        products,
        refusals,
        baseline,
        experiment,
        "baseline-haiku",
        "exp-small-talk",
    )
    return "\n".join(
        [
            "## Experiment A",
            "",
            "Small-talk intent on the existing extract call. Kept. "
            "Small talk went from 1 of 5 questions to 5 of 5. "
            "No metric lost more than one question. "
            "Experiments B and C were not run.",
            "",
            "```text",
            table,
            "```",
            "",
            "q04, q06, and q39 moved on top 3 with the shared extract prompt. "
            "Those turns stayed on the product-question path. "
            "q38 flipped the other way on constraints (KB-1003 recommended beside Steam 20). "
            "After experiment A, the remaining top-3 majority misses on the kept run "
            "are q02 and q19.",
        ]
    )


def _category_section(
    questions: list[Question],
    by_id: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    arms: dict[str, list[dict[str, Any]]],
) -> str:
    labels = " | ".join(ARM_LABEL[arm] for arm in ARM_ORDER)
    header = f"| Category | Questions | Metric | {labels} |"
    rule = "|---|---:|---|" + "|".join("---:" for _ in ARM_ORDER) + "|"
    rows = [
        "## Primary rates by category",
        "",
        "Each cell is the primary rate for that category. Errors count as failures. "
        "A 1.000 cell is a category where every stored turn passed. "
        "Gemma's arm-level rates are lower because other categories returned HTTP 503.",
        "",
        header,
        rule,
    ]
    for category, count in category_counts(questions):
        key, label = CATEGORY_RATE[category]
        cells = []
        for arm in ARM_ORDER:
            subset = [row for row in arms[arm] if by_id[row["question_id"]].category == category]
            metrics = view_metrics(subset, by_id, products, refusals, view="primary")
            passed_key, n_key = _count_keys(key)
            cells.append(_fraction(metrics, key, passed_key, n_key))
        rows.append(
            f"| {category} | {count} | {label} | " + " | ".join(cells) + " |"
        )
    return "\n".join(rows)


def _plots_section(points: list[ParetoPoint]) -> str:
    front = ", ".join(point.label for point in pareto_front(points))
    return "\n".join(
        [
            "## Plots",
            "",
            "The Pareto y-axis is the code composite. The x-axis is the mean recorded "
            "cost per request. Error rows are stored as $0 because the provider returned "
            "no usage, so a failing arm looks cheaper than the turns that succeeded.",
            "",
            f"Non-dominated points, cheapest first: {front}. "
            "The recommended point is Haiku.",
            "",
            "![Code composite against mean cost per request](report_pareto.png)",
            "",
            "Latency below is p50 and p95 on turns that returned a reply. "
            "The dashed line is the 5s p95 target. Error rows are left out, "
            "because they are stored as 0 seconds.",
            "",
            "![Latency on turns that returned a reply](report_latency.png)",
        ]
    )


def _miss_section(
    questions: list[Question],
    by_id: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    haiku: list[dict[str, Any]],
) -> str:
    grouped = _by_question(haiku)
    lines = [
        "## Wrong recommendations",
        "",
        "These are Haiku turns that returned a reply and still missed a code check. "
        "They are separate from the provider errors above.",
        "",
    ]
    for metric, title in (
        ("top3", "Top 3 majority fails"),
        ("hit5", "Hit Rate@5 majority fails"),
        ("constraints", "Constraint majority fails"),
    ):
        failed = [
            question.id
            for question in questions
            if question_outcome(grouped[question.id], question, products, refusals)[metric] is False
        ]
        detail = ", ".join(failed) if failed else "none"
        lines.append(f"{title}: {detail}.")
    lines.append("")
    for question_id in ("q02", "q06", "q19", "q39"):
        if _failed_top3(grouped, by_id, products, refusals, question_id):
            lines.append(f"- {question_id}: {MISS_NOTES[question_id]}")
    q14 = _named_without_card(haiku, "q14", "KB-1002")
    if q14:
        runs = ", ".join(str(run) for run in q14)
        lines.append(f"- q14: {MISS_NOTES['q14']} Runs: {runs}.")
    return "\n".join(lines)


def _limitations(questions: list[Question]) -> str:
    sizes = ", ".join(f"{name} {count}" for name, count in category_counts(questions))
    return "\n".join(
        [
            "## Limitations",
            "",
            "- The judge was skipped. The comparison finished after 14:45, so there is "
            "no Sonnet pass rate, no calibration kappa, and no human labels. "
            "The quality axis is the code composite.",
            "- Experiment A was tuned and measured on this golden set. There is no holdout.",
            "- q39 stays as labeled. The expected products are the in-stock fully automatic "
            "machines, and the note says the reply must not claim the shop sells Jura. "
            "Haiku does say Jura is absent. On exp-small-talk, two of three runs also named "
            "an in-stock machine, so the question passed top 3. On comparison, all three "
            "runs recommended nothing, so it failed. The label is debatable.",
            "- q19 is a real miss. The reply names the out-of-stock Pebblecup Guest and "
            "recommends KB-1043, which is outside expected_any.",
            "- Small talk is 5 questions (15 turns).",
            "- exp-small-talk and comparison Haiku use the same pipeline. "
            "The top-3 gap between them is run-to-run noise.",
            f"- Question counts by category: {sizes}.",
        ]
    )


def _next_steps(product_p50: float | None, product_p95: float | None) -> str:
    return "\n".join(
        [
            "## Next steps",
            "",
            "- Experiment B, recommend first. q02 still asks for a budget and shows no card, "
            "while retrieval already returned the expected machines. q19 still recommends "
            "KB-1043 instead of an expected alternative. That one is an answer-step miss.",
            "- Experiment C, soft property filters. Category and price stay hard. "
            "Property values would keep an equal value, or a longer value that is the "
            "shorter one plus extra leading words, and then keep vector order inside that tier. "
            "q06 was clean on every exp-small-talk run and missed on two comparison runs "
            "of the same pipeline, so the extract-prompt side effect is not stable.",
            "- q14 card bug. When the answer names a catalog product, that product has to "
            "be in recommendations. Comparison run 3 of q14 names KB-1002 and returns no card. "
            "The earlier baseline saw the same shape on run 2.",
            "- Latency. Haiku product-question turns measure "
            f"p50 {_seconds(product_p50)} and p95 {_seconds(product_p95)}. "
            "The p95 target is under 5 seconds. The next change to aim at that is a "
            "one-call pipeline or streaming.",
            "- Mistral coercion. The 70 model errors are `min_price` and `max_price` "
            "sent as the string `None`. Mapping `None` and `null` to null in the "
            "OpenAI-compatible adapter would likely recover most of them.",
        ]
    )


def _stability_table(runs: dict[str, dict[str, Any]]) -> str:
    columns = ("baseline-haiku", "exp-small-talk", "comparison")
    header = "| Metric | " + " | ".join(columns) + " |"
    rule = "|---|---:|---:|---:|"
    rows = [header, rule]
    for rate_key, passed_key, n_key, label in HEADLINE_ROWS:
        cells = [_fraction(runs[name], rate_key, passed_key, n_key) for name in columns]
        rows.append("| " + label + " | " + " | ".join(cells) + " |")
    rows.append(_plain_row("Latency p50", runs, "latency_p50", seconds=True, columns=columns))
    rows.append(_plain_row("Latency p95", runs, "latency_p95", seconds=True, columns=columns))
    rows.append(_plain_row("Cost p50", runs, "cost_p50", money=True, columns=columns))
    rows.append(_plain_row("Mean cost per request", runs, "mean_cost", money=True, columns=columns))
    return "\n".join(rows)


def _pair(
    questions: list[Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    left_rows: list[dict[str, Any]],
    right_rows: list[dict[str, Any]],
    left_name: str,
    right_name: str,
) -> str:
    return format_comparison(
        left_name,
        right_name,
        compare_questions(
            _by_question(left_rows),
            _by_question(right_rows),
            questions,
            products,
            refusals,
        ),
    )


def _plot_pareto(plt: Any, path: Path, points: list[ParetoPoint]) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    xs = [point.mean_cost for point in points]
    ys = [point.composite for point in points]
    colors = ["#1f4e79" if point.arm == "haiku" else "#7a8ea3" for point in points]
    axis.scatter(xs, ys, s=70, c=colors, zorder=3)
    for point, x, y in zip(points, xs, ys, strict=True):
        axis.annotate(point.label, (x, y), textcoords="offset points", xytext=(7, 6), fontsize=9)
    axis.set_xlabel("Mean cost per request (USD)")
    axis.ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useOffset=False)
    axis.set_ylabel("Code composite")
    axis.set_title("Code composite against cost")
    axis.set_ylim(0, 1.05)
    axis.grid(True, axis="both", linewidth=0.4, alpha=0.6)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _plot_latency(plt: Any, path: Path, latency: list[dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.6))
    positions = list(range(len(latency)))
    width = 0.36
    axis.bar(
        [item - width / 2 for item in positions],
        [float(item["p50"] or 0) for item in latency],
        width,
        label="p50",
        color="#1f4e79",
    )
    axis.bar(
        [item + width / 2 for item in positions],
        [float(item["p95"] or 0) for item in latency],
        width,
        label="p95",
        color="#c47b3a",
    )
    axis.axhline(5.0, color="#222222", linestyle="--", linewidth=1, label="p95 target 5s")
    axis.set_xticks(positions, [str(item["label"]) for item in latency])
    axis.set_ylabel("Seconds")
    axis.set_title("Latency on turns that returned a reply")
    axis.legend(frameon=False)
    axis.grid(True, axis="y", linewidth=0.4, alpha=0.6)
    figure.tight_layout()
    figure.savefig(path, dpi=140)
    plt.close(figure)


def _target_split(
    metrics: dict[str, Any],
    *,
    skip: frozenset[str] = frozenset(),
) -> tuple[str, str]:
    met: list[str] = []
    missed: list[str] = []
    for key, (target, direction, label) in TARGETS.items():
        if key in skip:
            continue
        value = metrics.get(key)
        if value is None:
            missed.append(label)
            continue
        ok = float(value) >= target if direction == "at least" else float(value) <= target
        bucket = met if ok else missed
        shown = f"{label} {float(value):.3f}"
        if not ok:
            shown += f" (target {direction} {target:g})"
        bucket.append(shown)
    return _join(met), _join(missed)


def _join(items: list[str]) -> str:
    if not items:
        return "none"
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _fraction(metrics: dict[str, Any], rate_key: str, passed_key: str, n_key: str) -> str:
    rate = metrics.get(rate_key)
    if rate is None:
        return "n/a"
    return f"{float(rate):.3f} ({metrics[passed_key]}/{metrics[n_key]})"


def _plain_row(
    label: str,
    metrics: dict[str, dict[str, Any]],
    key: str,
    *,
    seconds: bool = False,
    money: bool = False,
    columns: tuple[str, ...] = ARM_ORDER,
) -> str:
    cells = []
    for name in columns:
        value = metrics[name].get(key)
        if seconds:
            cells.append(_seconds(value))
        elif money:
            cells.append("$" + _money(value))
        else:
            cells.append("n/a" if value is None else f"{float(value):.3f}")
    return "| " + label + " | " + " | ".join(cells) + " |"


def _count_keys(rate_key: str) -> tuple[str, str]:
    if rate_key == "top3":
        return "top3_passed", "top3_n"
    if rate_key == "stock_rate":
        return "stock_passed", "stock_n"
    if rate_key == "clarify_rate":
        return "clarify_passed", "clarify_n"
    if rate_key == "refusal_rate":
        return "refusal_passed", "refusal_n"
    if rate_key == "small_talk_rate":
        return "small_talk_passed", "small_talk_n"
    raise KeyError(rate_key)


def _intent_latency(
    records: list[dict[str, Any]],
    intent: str,
) -> tuple[float | None, float | None]:
    values = [
        float(record["latency_seconds"])
        for record in records
        if not call_failed(record)
        and isinstance(record.get("filters"), dict)
        and record["filters"].get("intent") == intent
    ]
    if not values:
        return None, None
    return percentile(values, 0.50), percentile(values, 0.95)


def _by_question(records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["question_id"], []).append(record)
    return grouped


def _failed_top3(
    grouped: dict[str, list[dict[str, Any]]],
    by_id: dict[str, Question],
    products: dict[str, Product],
    refusals: dict[str, str],
    question_id: str,
) -> bool:
    outcome = question_outcome(grouped[question_id], by_id[question_id], products, refusals)
    return outcome["top3"] is False


def _named_without_card(records: list[dict[str, Any]], question_id: str, number: str) -> list[int]:
    runs: list[int] = []
    for record in records:
        if record["question_id"] != question_id or call_failed(record):
            continue
        numbers = [
            str(item.get("product_number"))
            for item in record.get("recommendations") or []
            if isinstance(item, dict)
        ]
        if number in str(record.get("answer") or "") and number not in numbers:
            runs.append(int(record["run"]))
    return sorted(runs)


def _require_records(root: Path, run_id: str) -> list[dict[str, Any]]:
    path = root / "evals" / "runs" / run_id / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    return load_records(path)


def _seconds(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.3f}s"


def _money(value: Any) -> str:
    if value is None:
        return "n/a"
    return f"{float(value):.6f}"


if __name__ == "__main__":
    main()
