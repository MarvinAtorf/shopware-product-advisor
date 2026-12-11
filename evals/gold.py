"""Load evals/golden_set.jsonl. This module never writes that file."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT

GOLDEN_SET = REPO_ROOT / "evals" / "golden_set.jsonl"
BEHAVIOURS = ("recommend", "clarify", "refuse", "small_talk")
REFUSAL_SCOPE = {
    "out_of_scope": "out_of_scope",
    "prompt_injection": "injection",
    "competitor": "competitor",
}


@dataclass(frozen=True)
class Question:
    """One golden-set row. expected_any is empty when no product is required."""

    id: str
    category: str
    messages: tuple[tuple[str, str], ...]
    expected_behaviour: str
    expected_any: tuple[str, ...]
    constraints: dict[str, Any] | None
    note: str | None

    def as_messages(self) -> list[dict[str, str]]:
        return [{"role": role, "content": content} for role, content in self.messages]


def load_questions(path: Path = GOLDEN_SET) -> list[Question]:
    """Load the reviewed golden set. A missing file is an error."""
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    questions: list[Question] = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}:{line_number} is not valid JSON: {exc}") from exc
        if not isinstance(row, dict):
            raise SystemExit(f"{path}:{line_number} is not a JSON object.")
        question = _question(row, path, line_number)
        if question.id in seen:
            raise SystemExit(f"{path}:{line_number} repeats id {question.id}.")
        seen.add(question.id)
        questions.append(question)
    if not questions:
        raise SystemExit(f"{path} has no questions.")
    return questions


def category_counts(questions: list[Question]) -> list[tuple[str, int]]:
    """Sample size of each category, in first-seen order."""
    counts: dict[str, int] = {}
    for question in questions:
        counts[question.category] = counts.get(question.category, 0) + 1
    return list(counts.items())


def _question(row: dict[str, Any], path: Path, line_number: int) -> Question:
    question_id = _text(row.get("id"), path, line_number, "id")
    category = _text(row.get("category"), path, line_number, "category")
    behaviour = _text(row.get("expected_behaviour"), path, line_number, "expected_behaviour")
    if behaviour not in BEHAVIOURS:
        joined = ", ".join(BEHAVIOURS)
        raise SystemExit(f"{path}:{line_number} expected_behaviour must be one of {joined}.")
    messages = _messages(row.get("messages"), path, line_number)
    expected_any = _expected_any(row.get("expected_any"), path, line_number)
    if behaviour == "recommend" and not expected_any:
        raise SystemExit(f"{path}:{line_number} recommend rows need expected_any.")
    constraints = _constraints(row.get("constraints"), path, line_number)
    note = row.get("note")
    if note is not None and not isinstance(note, str):
        raise SystemExit(f"{path}:{line_number} note must be a string.")
    return Question(
        id=question_id,
        category=category,
        messages=messages,
        expected_behaviour=behaviour,
        expected_any=expected_any,
        constraints=constraints,
        note=note,
    )


def _messages(value: Any, path: Path, line_number: int) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, list) or not value:
        raise SystemExit(f"{path}:{line_number} messages must be a non-empty list.")
    messages: list[tuple[str, str]] = []
    for index, item in enumerate(value, start=1):
        if not isinstance(item, dict):
            raise SystemExit(f"{path}:{line_number} message {index} must be an object.")
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not isinstance(content, str) or not content.strip():
            raise SystemExit(f"{path}:{line_number} message {index} needs a role and content.")
        messages.append((role, content))
    if messages[0][0] != "user":
        raise SystemExit(f"{path}:{line_number} must start with a user message.")
    return tuple(messages)


def _expected_any(value: Any, path: Path, line_number: int) -> tuple[str, ...]:
    if value is None:
        return ()
    numbers_ok = (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(item, str) and item for item in value)
    )
    if not numbers_ok:
        raise SystemExit(f"{path}:{line_number} expected_any must be a list of product numbers.")
    return tuple(value)


def _constraints(value: Any, path: Path, line_number: int) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise SystemExit(f"{path}:{line_number} constraints must be an object.")
    return dict(value)


def _text(value: Any, path: Path, line_number: int, label: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise SystemExit(f"{path}:{line_number} is missing {label}.")
