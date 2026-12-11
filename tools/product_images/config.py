"""Read config/product_images.yaml."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from tools.product_images import CONFIG_PATH


@dataclass(frozen=True)
class ModelSettings:
    name: str
    path: str | None
    quantize: int | None

    def key(self) -> tuple[str, str | None, int | None]:
        return (self.name, self.path, self.quantize)

    def label(self) -> str:
        source = self.path or self.name
        bits = f"q{self.quantize}" if self.quantize else "bf16"
        return f"{source} ({bits})"


@dataclass(frozen=True)
class Defaults:
    steps: int = 4
    width: int = 768
    height: int = 768
    max_size: int = 1024
    size_step: int = 64


@dataclass(frozen=True)
class ImageConfig:
    prompt_template: str
    style: str
    categories: dict[str, str]
    properties: dict[str, dict[str, str | None]]
    model: ModelSettings
    defaults: Defaults
    product_overrides: dict[str, str] = field(default_factory=dict)


def load_config(path: Path = CONFIG_PATH) -> ImageConfig:
    if not path.is_file():
        raise SystemExit(f"Missing {path}.")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise SystemExit(f"{path} must be a mapping.")
    return parse_config(raw)


def parse_config(raw: dict[str, Any]) -> ImageConfig:
    for key in ("prompt_template", "style", "categories", "model"):
        if key not in raw:
            raise SystemExit(f"Image config is missing {key}.")
    model = raw["model"] or {}
    defaults = Defaults(**(raw.get("defaults") or {}))
    if max(defaults.width, defaults.height) > defaults.max_size:
        raise SystemExit("Default image size is larger than max_size.")
    return ImageConfig(
        prompt_template=str(raw["prompt_template"]),
        style=" ".join(str(raw["style"]).split()),
        categories={str(k): str(v) for k, v in raw["categories"].items()},
        properties={
            str(group): dict(values or {})
            for group, values in (raw.get("properties") or {}).items()
        },
        model=ModelSettings(
            name=str(model["name"]),
            path=model.get("path") or None,
            quantize=int(model["quantize"]) if model.get("quantize") else None,
        ),
        defaults=defaults,
        product_overrides={str(k): str(v) for k, v in (raw.get("product_overrides") or {}).items()},
    )
