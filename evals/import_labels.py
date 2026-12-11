"""Turn a filled evals/label_sheet.csv into evals/human_labels.jsonl.

This is the only command that writes the labels file. calibrate.py reads it
and does not create it. No model is called.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT

SHEET_FIELDS = ("question_id", "arm", "run", "quality")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Import a filled label sheet.")
    parser.add_argument("--sheet", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--root", type=Path, default=None)
    args = parser.parse_args(argv)
    root = (args.root or REPO_ROOT).resolve()
    sheet = args.sheet or (root / "evals" / "label_sheet.csv")
    output = args.output or (root / "evals" / "human_labels.jsonl")
    labels = labels_from_sheet(sheet)
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(label, ensure_ascii=False) for label in labels]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {output}")
    print(f"Labels: {len(labels)}")


def labels_from_sheet(path: Path) -> list[dict[str, str | int]]:
    """Read pass/fail from the sheet. A blank quality cell is an error."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not set(SHEET_FIELDS) <= set(reader.fieldnames):
            raise SystemExit(f"{path} needs columns question_id, arm, run, and quality.")
        labels: list[dict[str, str | int]] = []
        seen: set[tuple[str, str, int]] = set()
        for line_number, row in enumerate(reader, start=2):
            label = _label(row, path, line_number)
            key = (str(label["question_id"]), str(label["arm"]), int(label["run"]))
            if key in seen:
                raise SystemExit(f"{path}:{line_number} repeats {key[0]} {key[1]} run {key[2]}.")
            seen.add(key)
            labels.append(label)
    if not labels:
        raise SystemExit(f"{path} has no rows.")
    return labels


def _label(row: dict[str, Any], path: Path, line_number: int) -> dict[str, str | int]:
    quality = (row.get("quality") or "").strip()
    if not quality:
        question_id = row.get("question_id") or f"line {line_number}"
        raise SystemExit(f"{path}:{line_number} {question_id} has an empty quality cell.")
    if quality not in {"pass", "fail"}:
        raise SystemExit(f"{path}:{line_number} quality must be pass or fail.")
    run_text = (row.get("run") or "").strip()
    if not run_text.isdigit():
        raise SystemExit(f"{path}:{line_number} run must be an integer.")
    question_id = (row.get("question_id") or "").strip()
    arm = (row.get("arm") or "").strip()
    if not question_id or not arm:
        raise SystemExit(f"{path}:{line_number} needs question_id and arm.")
    return {
        "question_id": question_id,
        "arm": arm,
        "run": int(run_text),
        "quality": quality,
    }


if __name__ == "__main__":
    main()
