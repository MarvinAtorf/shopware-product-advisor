"""Export a label sheet and score the judge against human labels.

--export-sheet writes 20 rows and does not call a model. It does not write
evals/human_labels.jsonl. Scoring reads that file after you import a filled
sheet. The judge is used only when there are at least 20 labels, both
classes are present, and Cohen's kappa is at least 0.6.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT
from advisor.anthropic_client import AnthropicClient
from advisor.llm import LLMClient
from advisor.product import Product
from advisor.source import JsonSource
from evals.arms import load_arms
from evals.gold import Question, load_questions
from evals.judge import (
    _api_key,
    _prices,
    _require_temperature_zero,
    judge_record,
    render_dry_run,
)
from evals.run_eval import load_records

SHEET_SIZE = 20
MIN_LIKELY_FAILURES = 6
LABEL_FIELDS = ("question_id", "arm", "run", "quality")
SHEET_FIELDS = (
    "question_id",
    "arm",
    "run",
    "category",
    "conversation",
    "answer",
    "recommendations",
    "quality",
)
LIKELY_KINDS = ("deepseek", "vague", "out_of_stock")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Calibrate the judge against human labels.")
    parser.add_argument("--dry-run", action="store_true", help="Estimate the label judgements.")
    parser.add_argument("--export-sheet", action="store_true", help="Write the 20-row sheet.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument("--sheet", type=Path, default=None)
    parser.add_argument("--labels", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    if args.export_sheet:
        _export(root, args.run_id, args.sheet)
        return
    if args.dry_run:
        _print_label_estimate(root, args.run_id, args.labels)
        return
    _score(root, args.run_id, args.labels)


def select_label_rows(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    *,
    size: int = SHEET_SIZE,
    min_failures: int = MIN_LIKELY_FAILURES,
) -> list[dict[str, Any]]:
    """Twenty rows, stratified by arm and category, with at least six likely failures.

    A likely failure is a deepseek arm, a vague question, or an out-of-stock
    question. Selection is deterministic.
    """
    eligible = [
        record
        for record in records
        if not record.get("provider_error") and str(record["question_id"]) in questions
    ]
    ordered = sorted(eligible, key=lambda record: _sort_key(record, questions))
    if len(ordered) < size:
        raise SystemExit(f"Need {size} scored rows to export a sheet, found {len(ordered)}.")
    chosen = _take_likely_failures(ordered, questions, min_failures)
    chosen_keys = {_key(record) for record in chosen}
    _fill_stratified(chosen, chosen_keys, ordered, questions, size)
    if len(chosen) < size:
        raise SystemExit(f"Could only select {len(chosen)} of {size} sheet rows.")
    return chosen


def write_sheet(
    path: Path,
    rows: list[dict[str, Any]],
    questions: dict[str, Question],
) -> None:
    """Write the sheet. The quality column is empty for a person to fill in."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_FIELDS))
        writer.writeheader()
        for record in rows:
            question = questions[str(record["question_id"])]
            recommendations = json.dumps(
                record.get("recommendations") or [],
                ensure_ascii=False,
            )
            writer.writerow(
                {
                    "question_id": record["question_id"],
                    "arm": record["arm"],
                    "run": record["run"],
                    "category": question.category,
                    "conversation": _conversation(question),
                    "answer": record.get("answer") or "",
                    "recommendations": recommendations,
                    "quality": "",
                }
            )


def confusion(pairs: list[tuple[str, str]]) -> dict[str, int]:
    """Count human label against judge label. Positive class is pass."""
    counts = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for human, judged in pairs:
        if human == "pass" and judged == "pass":
            counts["tp"] += 1
        elif human == "fail" and judged == "fail":
            counts["tn"] += 1
        elif human == "fail" and judged == "pass":
            counts["fp"] += 1
        elif human == "pass" and judged == "fail":
            counts["fn"] += 1
        else:
            raise ValueError(f"Labels must be pass or fail, got {human!r} and {judged!r}.")
    return counts


def true_positive_rate(counts: dict[str, int]) -> float | None:
    """Pass labels the judge also called pass. Undefined when no human pass exists."""
    denominator = counts["tp"] + counts["fn"]
    if denominator == 0:
        return None
    return counts["tp"] / denominator


def true_negative_rate(counts: dict[str, int]) -> float | None:
    """Fail labels the judge also called fail. Undefined when no human fail exists."""
    denominator = counts["tn"] + counts["fp"]
    if denominator == 0:
        return None
    return counts["tn"] / denominator


def cohen_kappa(counts: dict[str, int]) -> float | None:
    """Cohen's kappa from the four confusion counts. No sklearn."""
    total = counts["tp"] + counts["tn"] + counts["fp"] + counts["fn"]
    if total == 0:
        return None
    observed = (counts["tp"] + counts["tn"]) / total
    human_pass = counts["tp"] + counts["fn"]
    human_fail = counts["tn"] + counts["fp"]
    judge_pass = counts["tp"] + counts["fp"]
    judge_fail = counts["tn"] + counts["fn"]
    expected = (human_pass * judge_pass + human_fail * judge_fail) / (total * total)
    if expected == 1:
        return 1.0 if observed == 1 else 0.0
    return (observed - expected) / (1 - expected)


def gate_open(count: int, kappa: float | None, tpr: float | None, tnr: float | None) -> bool:
    """True when the judge may be used in the report."""
    return (
        count >= 20
        and kappa is not None
        and kappa >= 0.6
        and tpr is not None
        and tnr is not None
    )


def format_gate(
    count: int,
    kappa: float | None,
    tpr: float | None,
    tnr: float | None,
) -> str:
    """Text report of the calibration gate."""
    accepted = gate_open(count, kappa, tpr, tnr)
    lines = [
        f"Labels: {count}",
        f"TPR: {_fmt(tpr)}",
        f"TNR: {_fmt(tnr)}",
        f"kappa: {_fmt(kappa)}",
        f"Judge accepted: {'yes' if accepted else 'no'}",
    ]
    if not accepted:
        lines.append(
            "The judge stays out of the report until there are at least 20 labels, "
            "both classes are present, and kappa is at least 0.6."
        )
    return "\n".join(lines)


def likely_failure(record: dict[str, Any], question: Question) -> str | None:
    """The failure bucket for a row, or None when the row is not in that pool."""
    if "deepseek" in str(record.get("arm", "")):
        return "deepseek"
    if question.category == "vague":
        return "vague"
    if question.category == "out_of_stock":
        return "out_of_stock"
    return None


def _export(root: Path, run_id: str, sheet: Path | None) -> None:
    questions = {question.id: question for question in load_questions(_golden_path(root))}
    records = _load_run(root, run_id)
    chosen = select_label_rows(records, questions)
    path = sheet or (root / "evals" / "label_sheet.csv")
    write_sheet(path, chosen, questions)
    failures = sum(
        1
        for record in chosen
        if likely_failure(record, questions[str(record["question_id"])])
    )
    print(f"Wrote {path}")
    print(f"Rows: {len(chosen)}")
    print(f"Likely failures: {failures}")
    print("No requests were sent.")


def _print_label_estimate(root: Path, run_id: str, labels_path: Path | None) -> None:
    labels = load_labels(labels_path or (root / "evals" / "human_labels.jsonl"))
    questions = {question.id: question for question in load_questions(_golden_path(root))}
    by_key = {_key(record): record for record in _load_run(root, run_id)}
    rows = [_row_for_label(label, by_key) for label in labels]
    _arms, judge = load_arms(root / "evals" / "arms.yaml")
    _require_temperature_zero(judge)
    products = {product.product_number: product for product in JsonSource().load_products()}
    print(render_dry_run(judge, rows, questions, products, _prices(root, run_id)))


def _score(root: Path, run_id: str, labels_path: Path | None) -> None:
    labels = load_labels(labels_path or (root / "evals" / "human_labels.jsonl"))
    questions = {question.id: question for question in load_questions(_golden_path(root))}
    by_key = {_key(record): record for record in _load_run(root, run_id)}
    products = {product.product_number: product for product in JsonSource().load_products()}
    _arms, judge = load_arms(root / "evals" / "arms.yaml")
    _require_temperature_zero(judge)
    client = AnthropicClient(_api_key(root), judge.model, send_effort=False, temperature=0)
    try:
        pairs = [_pair(client, label, by_key, questions, products) for label in labels]
    finally:
        client.close()
    counts = confusion(pairs)
    text = format_gate(
        len(pairs),
        cohen_kappa(counts),
        true_positive_rate(counts),
        true_negative_rate(counts),
    )
    print(text)
    out = root / "evals" / "runs" / run_id / "calibration.json"
    out.write_text(
        json.dumps(
            {
                "labels": len(pairs),
                "tpr": true_positive_rate(counts),
                "tnr": true_negative_rate(counts),
                "kappa": cohen_kappa(counts),
                "accepted": gate_open(
                    len(pairs),
                    cohen_kappa(counts),
                    true_positive_rate(counts),
                    true_negative_rate(counts),
                ),
            }
        ),
        encoding="utf-8",
    )
    print(f"Wrote {out}")


def _pair(
    client: LLMClient,
    label: dict[str, Any],
    by_key: dict[tuple[str, str, int], dict[str, Any]],
    questions: dict[str, Question],
    products: dict[str, Product],
) -> tuple[str, str]:
    record = _row_for_label(label, by_key)
    question = questions[str(record["question_id"])]
    verdict = judge_record(client, record, question, products)
    return str(label["quality"]), verdict.value.quality


def load_labels(path: Path) -> list[dict[str, Any]]:
    """Read human labels. This function never creates the file."""
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Fill evals/label_sheet.csv, then run "
            "python -m evals.import_labels."
        )
    labels: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        label = _label(row, path, line_number)
        key = (label["question_id"], label["arm"], int(label["run"]))
        if key in seen:
            raise SystemExit(f"{path}:{line_number} repeats {key}.")
        seen.add(key)
        labels.append(label)
    if not labels:
        raise SystemExit(f"{path} has no labels.")
    return labels


def _label(row: Any, path: Path, line_number: int) -> dict[str, Any]:
    if not isinstance(row, dict) or not set(LABEL_FIELDS) <= set(row):
        raise SystemExit(f"{path}:{line_number} needs question_id, arm, run, and quality.")
    quality = row["quality"]
    if quality not in {"pass", "fail"}:
        raise SystemExit(f"{path}:{line_number} quality must be pass or fail.")
    return {
        "question_id": str(row["question_id"]),
        "arm": str(row["arm"]),
        "run": int(row["run"]),
        "quality": quality,
    }


def _row_for_label(
    label: dict[str, Any],
    by_key: dict[tuple[str, str, int], dict[str, Any]],
) -> dict[str, Any]:
    key = (str(label["question_id"]), str(label["arm"]), int(label["run"]))
    record = by_key.get(key)
    if record is None:
        raise SystemExit(f"No stored row for {key[0]} {key[1]} run {key[2]}.")
    return record


def _take_likely_failures(
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    minimum: int,
) -> list[dict[str, Any]]:
    buckets: dict[str, list[dict[str, Any]]] = {kind: [] for kind in LIKELY_KINDS}
    for record in records:
        kind = likely_failure(record, questions[str(record["question_id"])])
        if kind is not None:
            buckets[kind].append(record)
    chosen: list[dict[str, Any]] = []
    seen: set[tuple[str, str, int]] = set()
    while len(chosen) < minimum:
        progressed = False
        for kind in LIKELY_KINDS:
            while buckets[kind] and _key(buckets[kind][0]) in seen:
                buckets[kind].pop(0)
            if not buckets[kind]:
                continue
            record = buckets[kind].pop(0)
            chosen.append(record)
            seen.add(_key(record))
            progressed = True
            if len(chosen) == minimum:
                break
        if not progressed:
            break
    if len(chosen) < minimum:
        raise SystemExit(
            f"Need at least {minimum} likely failures (deepseek, vague, out_of_stock), "
            f"found {len(chosen)}."
        )
    return chosen


def _fill_stratified(
    chosen: list[dict[str, Any]],
    seen: set[tuple[str, str, int]],
    records: list[dict[str, Any]],
    questions: dict[str, Question],
    size: int,
) -> None:
    cells: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    arms: list[str] = []
    categories: list[str] = []
    for record in records:
        if _key(record) in seen:
            continue
        arm = str(record["arm"])
        category = questions[str(record["question_id"])].category
        if arm not in arms:
            arms.append(arm)
        if category not in categories:
            categories.append(category)
        cells[(arm, category)].append(record)
    while len(chosen) < size:
        progressed = False
        for arm in arms:
            for category in categories:
                pool = cells[(arm, category)]
                if not pool or len(chosen) >= size:
                    continue
                chosen.append(pool.pop(0))
                progressed = True
        if not progressed:
            return


def _conversation(question: Question) -> str:
    return "\n".join(f"{role}: {content}" for role, content in question.messages)


def _sort_key(record: dict[str, Any], questions: dict[str, Question]) -> tuple[str, str, str, int]:
    question = questions[str(record["question_id"])]
    return (str(record["arm"]), question.category, question.id, int(record["run"]))


def _key(record: dict[str, Any]) -> tuple[str, str, int]:
    return (str(record["question_id"]), str(record["arm"]), int(record["run"]))


def _load_run(root: Path, run_id: str) -> list[dict[str, Any]]:
    path = root / "evals" / "runs" / run_id / "results.jsonl"
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    return load_records(path)


def _golden_path(root: Path) -> Path:
    return root / "evals" / "golden_set.jsonl"


def _fmt(value: float | None) -> str:
    if value is None:
        return "undefined"
    return f"{value:.3f}"


if __name__ == "__main__":
    main()
