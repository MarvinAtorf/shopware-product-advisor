"""data/product_images_manifest.json: the approved image per product (committed).

The images themselves are gitignored. Every entry holds what is needed to
render the same image again: prompt, seed, steps, size and model.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from tools.product_images import MANIFEST_PATH
from tools.product_images.storage import Generation, GenerationParams

MANIFEST_VERSION = 1


@dataclass(frozen=True)
class ManifestEntry:
    file: str
    sha256: str
    prompt: str
    seed: int
    steps: int
    width: int
    height: int
    model: str
    model_path: str | None
    quantize: int | None
    mflux_version: str

    @classmethod
    def from_generation(cls, generation: Generation) -> ManifestEntry:
        params = generation.params
        return cls(
            file=generation.file,
            sha256=generation.sha256,
            prompt=params.prompt,
            seed=params.seed,
            steps=params.steps,
            width=params.width,
            height=params.height,
            model=params.model,
            model_path=params.model_path,
            quantize=params.quantize,
            mflux_version=generation.mflux_version,
        )

    def params(self) -> GenerationParams:
        return GenerationParams(
            prompt=self.prompt,
            seed=self.seed,
            steps=self.steps,
            width=self.width,
            height=self.height,
            model=self.model,
            model_path=self.model_path,
            quantize=self.quantize,
        )


class Manifest:
    def __init__(self, entries: dict[str, ManifestEntry] | None = None) -> None:
        self.entries: dict[str, ManifestEntry] = dict(entries or {})

    def get(self, product_number: str) -> ManifestEntry | None:
        return self.entries.get(product_number)

    def approve(self, generation: Generation) -> ManifestEntry:
        entry = ManifestEntry.from_generation(generation)
        self.entries[generation.product_number] = entry
        return entry

    def remove(self, product_number: str) -> None:
        self.entries.pop(product_number, None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": MANIFEST_VERSION,
            "products": {number: asdict(self.entries[number]) for number in sorted(self.entries)},
        }


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    if not path.is_file():
        return Manifest()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != MANIFEST_VERSION:
        raise SystemExit(f"{path} is not a version {MANIFEST_VERSION} image manifest.")
    products = raw.get("products") or {}
    return Manifest({number: ManifestEntry(**entry) for number, entry in products.items()})


def save_manifest(manifest: Manifest, path: Path = MANIFEST_PATH) -> None:
    """Write sorted, indented JSON through a temp file, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(manifest.to_dict(), indent=2, ensure_ascii=False) + "\n"
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)
