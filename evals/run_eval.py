"""Run the golden set against one or more models and store JSONL results.

--dry-run prints calls and estimated cost and does not construct a provider
client. A stored row is reused by --extend, including an error row. Rows that
were never started because a provider hit a billing quota are left missing
so a later --extend can fill them.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT
from advisor.llm import ModelError, ProviderError
from advisor.product import Product
from advisor.source import JsonSource, read_env_file
from evals.arms import Arm, load_arms, select_arms
from evals.estimate import render_estimate
from evals.gold import Question, load_questions
from evals.pricing import PricingError, call_cost, load_prices, prepare_prices, require_models
from evals.score import format_group, group_metrics

_RUN_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,80}$")
EVAL_INDEX = REPO_ROOT / ".chroma" / "eval"


@dataclass(frozen=True)
class Job:
    question: Question
    arm: Arm
    run: int


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the advisor golden set.")
    parser.add_argument("--dry-run", action="store_true", help="Print the estimate and exit.")
    parser.add_argument("--arms", help="Comma-separated arm names. Default: every arm.")
    parser.add_argument("--limit", type=int, help="Use only the first N questions.")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--run-id", help="Directory name under evals/runs.")
    parser.add_argument("--extend", metavar="RUN_ID", help="Reuse an existing run directory.")
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    _check_flags(args)
    arms, judge = load_arms(root / "evals" / "arms.yaml")
    chosen = select_arms(arms, judge, _arm_names(args.arms))
    all_questions = load_questions(root / "evals" / "golden_set.jsonl")
    questions = all_questions if args.limit is None else all_questions[: args.limit]
    prices = load_prices(root / "evals" / "pricing.yaml")
    try:
        require_models(prices, {arm.model for arm in chosen})
    except PricingError as exc:
        raise SystemExit(str(exc)) from exc
    if args.dry_run:
        products = JsonSource().load_products()
        print(render_estimate(questions, chosen, args.runs, prices, products))
        return
    run_id = _resolve_run_id(args, root)
    run_dir = root / "evals" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    try:
        prices = prepare_prices(
            root / "evals" / "pricing.yaml",
            run_dir,
            {arm.model for arm in chosen},
        )
    except PricingError as exc:
        raise SystemExit(str(exc)) from exc
    products = JsonSource().load_products()
    _build_index(products)
    search_fn = _locked_search()
    env = read_env_file(root / ".env")
    jobs = pending_jobs(questions, chosen, args.runs, load_done(run_dir / "results.jsonl"))
    print(f"Run: {run_id}")
    print(f"Pending turns: {len(jobs)}")
    execute_pending(
        run_dir / "results.jsonl",
        jobs,
        lambda job: execute_turn(
            job,
            products=products,
            env=env,
            search_fn=search_fn,
            prices=prices,
        ),
        args.concurrency,
    )
    records = load_records(run_dir / "results.jsonl")
    by_id = {question.id: question for question in all_questions}
    unknown = sorted(
        str(record["question_id"]) for record in records if record["question_id"] not in by_id
    )
    if unknown:
        raise SystemExit(f"Results mention unknown questions: {', '.join(unknown)}.")
    catalog = {product.product_number: product for product in products}
    from advisor.pipeline import load_refusals

    refusals = load_refusals()
    print(format_group("all", group_metrics(records, by_id, catalog, refusals)))
    for arm in chosen:
        subset = [record for record in records if record.get("arm") == arm.name]
        if subset:
            print(format_group(arm.name, group_metrics(subset, by_id, catalog, refusals)))


def pending_jobs(
    questions: list[Question],
    arms: tuple[Arm, ...],
    runs: int,
    done: set[tuple[str, str, int]],
) -> list[Job]:
    """Arm order, then questions, then runs. Stored keys are skipped."""
    jobs: list[Job] = []
    for arm in arms:
        for question in questions:
            for run in range(1, runs + 1):
                if (question.id, arm.name, run) in done:
                    continue
                jobs.append(Job(question, arm, run))
    return jobs


def load_done(path: Path) -> set[tuple[str, str, int]]:
    """Keys already stored. A missing file means nothing is done."""
    return {(row["question_id"], row["arm"], int(row["run"])) for row in load_records(path)}


def load_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    records: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict) or not {"question_id", "arm", "run"} <= set(row):
            raise SystemExit(f"{path}:{line_number} is missing question_id, arm, or run.")
        records.append(row)
    return records


def execute_pending(
    path: Path,
    jobs: list[Job],
    execute: Callable[[Job], dict[str, Any]],
    concurrency: int,
) -> None:
    """Run each arm before the next. A billing quota skips the rest of that provider."""
    path.parent.mkdir(parents=True, exist_ok=True)
    write_lock = threading.Lock()
    stopped: set[str] = set()
    arm_names = list(dict.fromkeys(job.arm.name for job in jobs))
    for arm_name in arm_names:
        arm_jobs = [
            job
            for job in jobs
            if job.arm.name == arm_name and job.arm.provider not in stopped
        ]
        if not arm_jobs:
            continue
        provider = arm_jobs[0].arm.provider
        if _run_arm(path, arm_jobs, execute, concurrency, write_lock):
            stopped.add(provider)


def execute_turn(
    job: Job,
    *,
    products: list[Product],
    env: dict[str, str],
    search_fn: Callable[..., list[Any]],
    prices: Any,
) -> dict[str, Any]:
    """One golden turn. Quota is flagged on the row so the scheduler can stop."""
    from advisor.llm import client_for_model
    from advisor.pipeline import Advisor

    client = client_for_model(job.arm.model, env)
    try:
        advisor = Advisor(products, client, search_fn=search_fn)
        try:
            result = advisor.run(job.question.as_messages())
        except ModelError as exc:
            return _model_error_row(job, exc, prices)
        except ProviderError as exc:
            return _failure_row(job, provider_error=str(exc), quota=exc.quota)
        return _success_row(job, result, prices)
    finally:
        close = getattr(client, "close", None)
        if close:
            close()


def _run_arm(
    path: Path,
    jobs: list[Job],
    execute: Callable[[Job], dict[str, Any]],
    concurrency: int,
    write_lock: threading.Lock,
) -> bool:
    """Return True when this arm hit a billing quota."""
    quota = False
    pending = iter(jobs)
    inflight: set[Any] = set()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        def submit() -> bool:
            if quota:
                return False
            try:
                job = next(pending)
            except StopIteration:
                return False
            inflight.add(pool.submit(execute, job))
            return True

        for _ in range(concurrency):
            if not submit():
                break
        while inflight:
            done, inflight = wait(inflight, return_when=FIRST_COMPLETED)
            for future in done:
                record = future.result()
                _append(path, record, write_lock)
                if record.get("quota"):
                    quota = True
            if quota:
                for future in inflight:
                    future.cancel()
                if inflight:
                    finished, _ = wait(inflight)
                    for future in finished:
                        if future.cancelled():
                            continue
                        _append(path, future.result(), write_lock)
                break
            while len(inflight) < concurrency:
                if not submit():
                    break
    return quota


def _append(path: Path, record: dict[str, Any], write_lock: threading.Lock) -> None:
    line = json.dumps(record, ensure_ascii=False)
    with write_lock:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def _success_row(job: Job, result: Any, prices: Any) -> dict[str, Any]:
    cost = call_cost(prices, job.arm.model, result.input_tokens, result.output_tokens)
    return _base(job) | {
        "answer": result.answer,
        "recommendations": [
            {
                "product_number": item.product_number,
                "stock": item.stock,
                "price": item.price,
                "category": item.category,
            }
            for item in result.recommendations
        ],
        "retrieved_numbers": list(result.retrieved_numbers),
        "filters": result.filters,
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "latency_seconds": result.latency_seconds,
        "cost_usd": f"{cost:.8f}",
        "malformed_outputs": result.malformed_outputs,
        "invented_numbers": list(result.invented_numbers),
        "not_retrieved_numbers": list(result.not_retrieved_numbers),
        "model_error": None,
        "provider_error": None,
        "quota": False,
    }


def _model_error_row(job: Job, exc: ModelError, prices: Any) -> dict[str, Any]:
    usage = exc.usage
    input_tokens = usage.input_tokens if usage else 0
    output_tokens = usage.output_tokens if usage else 0
    cost = call_cost(prices, job.arm.model, input_tokens, output_tokens)
    row = _failure_row(job, model_error=str(exc))
    row.update(
        {
            "retrieved_numbers": list(exc.retrieved_numbers or []),
            "filters": exc.filters or {},
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": usage.latency_seconds if usage else 0.0,
            "cost_usd": f"{cost:.8f}",
        }
    )
    return row


def _failure_row(
    job: Job,
    *,
    model_error: str | None = None,
    provider_error: str | None = None,
    quota: bool = False,
) -> dict[str, Any]:
    return _base(job) | {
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
        "model_error": model_error,
        "provider_error": provider_error,
        "quota": quota,
    }


def _base(job: Job) -> dict[str, Any]:
    return {
        "question_id": job.question.id,
        "arm": job.arm.name,
        "provider": job.arm.provider,
        "model": job.arm.model,
        "run": job.run,
    }


def _build_index(products: list[Product]) -> None:
    from advisor.index import build_index

    count = build_index(products, EVAL_INDEX)
    print(f"Indexed {count} products.")


def _locked_search() -> Callable[..., list[Any]]:
    from advisor.index import search

    lock = threading.Lock()

    def _search(query: str, k: int, filters: dict[str, Any] | None = None) -> list[Any]:
        with lock:
            return search(query, k, filters, path=EVAL_INDEX)

    return _search


def _resolve_run_id(args: argparse.Namespace, root: Path) -> str:
    if args.extend and args.run_id and args.extend != args.run_id:
        raise SystemExit("--extend and --run-id name different runs.")
    run_id = args.extend or args.run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    if not _RUN_ID.fullmatch(run_id):
        raise SystemExit(f"Run id {run_id!r} must be letters, numbers, dots, or dashes.")
    if args.extend and not (root / "evals" / "runs" / args.extend).is_dir():
        raise SystemExit(f"No run to extend at evals/runs/{args.extend}.")
    return run_id


def _check_flags(args: argparse.Namespace) -> None:
    if args.runs < 1:
        raise SystemExit("--runs must be at least 1.")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1.")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be at least 1.")


def _arm_names(value: str | None) -> list[str] | None:
    if value is None:
        return None
    names = [part.strip() for part in value.split(",") if part.strip()]
    if not names:
        raise SystemExit("--arms needs at least one arm name.")
    return names


if __name__ == "__main__":
    main()
