"""Eval arms loaded from evals/arms.yaml. The judge is never an arm."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class Arm:
    name: str
    provider: str
    model: str


@dataclass(frozen=True)
class JudgeConfig:
    provider: str
    model: str
    temperature: float


def load_arms(path: Path) -> tuple[tuple[Arm, ...], JudgeConfig]:
    """Read the arm list and the separate judge block."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise SystemExit(f"Cannot read {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise SystemExit(f"{path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} must contain a mapping.")
    arms_raw = raw.get("arms")
    if not isinstance(arms_raw, list) or not arms_raw:
        raise SystemExit(f"{path} is missing arms.")
    judge = _judge(raw.get("judge"), path)
    arms: list[Arm] = []
    seen: set[str] = set()
    for index, item in enumerate(arms_raw, start=1):
        arm = _arm(item, path, index)
        if arm.name in seen:
            raise SystemExit(f"{path} lists arm {arm.name} more than once.")
        if arm.name == "judge" or arm.model == judge.model:
            raise SystemExit(f"{path} arm {arm.name} uses the judge and is not allowed.")
        seen.add(arm.name)
        arms.append(arm)
    return tuple(arms), judge


def select_arms(
    arms: tuple[Arm, ...],
    judge: JudgeConfig,
    names: list[str] | None,
) -> tuple[Arm, ...]:
    """Keep arms in file order. Unknown names and the judge are rejected."""
    if not names:
        return arms
    by_name = {arm.name: arm for arm in arms}
    chosen: list[Arm] = []
    for name in names:
        if name == "judge" or name == judge.model:
            raise SystemExit(f"{name} is the judge and is not an arm.")
        arm = by_name.get(name)
        if arm is None:
            known = ", ".join(arm.name for arm in arms)
            raise SystemExit(f"Unknown arm {name}. Known arms: {known}.")
        chosen.append(arm)
    return tuple(chosen)


def _arm(item: Any, path: Path, index: int) -> Arm:
    if not isinstance(item, dict):
        raise SystemExit(f"{path} arm {index} must be a mapping.")
    name = _text(item.get("name"), path, f"arm {index} name")
    provider = _text(item.get("provider"), path, f"arm {index} provider")
    model = _text(item.get("model"), path, f"arm {index} model")
    if provider not in {"anthropic", "melious"}:
        raise SystemExit(f"{path} arm {name} provider must be anthropic or melious.")
    return Arm(name, provider, model)


def _judge(item: Any, path: Path) -> JudgeConfig:
    if not isinstance(item, dict):
        raise SystemExit(f"{path} is missing judge.")
    provider = _text(item.get("provider"), path, "judge provider")
    model = _text(item.get("model"), path, "judge model")
    temperature = item.get("temperature")
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise SystemExit(f"{path} judge temperature must be a number.")
    return JudgeConfig(provider, model, float(temperature))


def _text(value: Any, path: Path, label: str) -> str:
    if isinstance(value, str) and value.strip():
        return value.strip()
    raise SystemExit(f"{path} {label} must be a non-empty string.")
