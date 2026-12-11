"""Generated images on disk: data/product-images/<product_number>/<stamp>-s<seed>.png.

Each PNG has a JSON sidecar with the exact settings, so any image can be
approved later and reproduced from the manifest.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tools.product_images import IMAGES_DIR


@dataclass(frozen=True)
class GenerationParams:
    prompt: str
    seed: int
    steps: int
    width: int
    height: int
    model: str
    model_path: str | None
    quantize: int | None


@dataclass(frozen=True)
class Generation:
    product_number: str
    file: str
    params: GenerationParams
    sha256: str
    seconds: float
    created: str
    mflux_version: str

    @property
    def path(self) -> Path:
        return IMAGES_DIR / self.product_number / self.file

    def path_in(self, root: Path) -> Path:
        return root / self.product_number / self.file


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_generation(
    image: Any,
    product_number: str,
    params: GenerationParams,
    seconds: float,
    mflux_version: str,
    root: Path = IMAGES_DIR,
    now: datetime | None = None,
) -> Generation:
    """Save a PIL image and its sidecar. Returns the stored record."""
    folder = root / product_number
    folder.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S-%f")
    name = f"{stamp}-s{params.seed}.png"
    path = folder / name
    image.save(path, format="PNG")
    generation = Generation(
        product_number=product_number,
        file=name,
        params=params,
        sha256=sha256_file(path),
        seconds=round(seconds, 2),
        created=stamp,
        mflux_version=mflux_version,
    )
    sidecar = path.with_suffix(".json")
    sidecar.write_text(json.dumps(asdict(generation), indent=2) + "\n", encoding="utf-8")
    return generation


def list_generations(product_number: str, root: Path = IMAGES_DIR) -> list[Generation]:
    """Newest first. PNGs without a readable sidecar are skipped."""
    folder = root / product_number
    if not folder.is_dir():
        return []
    found: list[Generation] = []
    for sidecar in folder.glob("*.json"):
        if not sidecar.with_suffix(".png").is_file():
            continue
        try:
            found.append(generation_from_dict(json.loads(sidecar.read_text(encoding="utf-8"))))
        except (ValueError, KeyError, TypeError):
            continue
    return sorted(found, key=lambda item: item.created, reverse=True)


def generation_from_dict(raw: dict[str, Any]) -> Generation:
    return Generation(
        product_number=raw["product_number"],
        file=raw["file"],
        params=GenerationParams(**raw["params"]),
        sha256=raw["sha256"],
        seconds=float(raw["seconds"]),
        created=raw["created"],
        mflux_version=raw["mflux_version"],
    )
