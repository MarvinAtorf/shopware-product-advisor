"""Export the approved images as small JPEGs that are committed to the repo.

    uv run python -m tools.product_images.export_web [--max-size 512] [--quality 80] [--force]

Reads data/product_images_manifest.json and the PNGs in data/product-images/,
writes data/product-images-web/<product_number>.jpg plus index.json. The index
maps each JPEG to the sha256 of the PNG it came from, so the upload can tell
when an image was approved again but not exported. A JPEG whose PNG has not
changed is left alone, which keeps the git diff small. JPEGs of products that
are no longer in the manifest are removed.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

from tools.product_images import IMAGES_DIR, WEB_DIR
from tools.product_images.manifest import Manifest, load_manifest
from tools.product_images.storage import sha256_file

INDEX_NAME = "index.json"
INDEX_VERSION = 1
DEFAULT_MAX_SIZE = 512
DEFAULT_QUALITY = 80
TARGET_TOTAL_BYTES = 6 * 1024 * 1024


@dataclass(frozen=True)
class WebImage:
    """One committed JPEG: its own sha256 and the sha256 of the approved PNG."""

    source_sha256: str
    sha256: str


@dataclass(frozen=True)
class ExportOutcome:
    product_number: str
    status: str  # exported | unchanged | removed | error
    detail: str = ""


def web_path(web_dir: Path, product_number: str) -> Path:
    return web_dir / f"{product_number}.jpg"


def load_web_index(web_dir: Path = WEB_DIR) -> dict[str, WebImage]:
    path = web_dir / INDEX_NAME
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.get("version") != INDEX_VERSION:
        raise SystemExit(f"{path} is not a version {INDEX_VERSION} web image index.")
    images = raw.get("images") or {}
    return {number: WebImage(**entry) for number, entry in images.items()}


def save_web_index(
    index: dict[str, WebImage], web_dir: Path, *, max_size: int, quality: int
) -> None:
    web_dir.mkdir(parents=True, exist_ok=True)
    body = {
        "version": INDEX_VERSION,
        "max_size": max_size,
        "quality": quality,
        "images": {
            number: {"source_sha256": image.source_sha256, "sha256": image.sha256}
            for number, image in sorted(index.items())
        },
    }
    path = web_dir / INDEX_NAME
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)


def write_jpeg(source: Path, dest: Path, *, max_size: int, quality: int) -> None:
    from PIL import Image

    with Image.open(source) as opened:
        image = opened.convert("RGB")
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    temp = dest.with_suffix(".tmp")
    image.save(temp, "JPEG", quality=quality, optimize=True)
    os.replace(temp, dest)


def export_web(
    manifest: Manifest,
    images_dir: Path = IMAGES_DIR,
    web_dir: Path = WEB_DIR,
    *,
    max_size: int = DEFAULT_MAX_SIZE,
    quality: int = DEFAULT_QUALITY,
    force: bool = False,
) -> list[ExportOutcome]:
    web_dir.mkdir(parents=True, exist_ok=True)
    old_index = load_web_index(web_dir)
    index: dict[str, WebImage] = {}
    outcomes: list[ExportOutcome] = []

    for number in sorted(manifest.entries):
        entry = manifest.entries[number]
        dest = web_path(web_dir, number)
        known = old_index.get(number)
        if (
            not force
            and known is not None
            and known.source_sha256 == entry.sha256
            and dest.is_file()
            and sha256_file(dest) == known.sha256
        ):
            index[number] = known
            outcomes.append(ExportOutcome(number, "unchanged"))
            continue

        source = images_dir / number / entry.file
        if not source.is_file():
            if known is not None:
                index[number] = known  # keep the committed JPEG; the upload reports it as stale
            outcomes.append(ExportOutcome(number, "error", f"missing file {source}"))
            continue
        if sha256_file(source) != entry.sha256:
            if known is not None:
                index[number] = known
            outcomes.append(
                ExportOutcome(number, "error", f"{source.name} does not match manifest sha256")
            )
            continue
        write_jpeg(source, dest, max_size=max_size, quality=quality)
        index[number] = WebImage(source_sha256=entry.sha256, sha256=sha256_file(dest))
        outcomes.append(ExportOutcome(number, "exported", dest.name))

    for path in sorted(web_dir.glob("*.jpg")):
        if path.stem not in manifest.entries:
            path.unlink()
            outcomes.append(ExportOutcome(path.stem, "removed", path.name))

    save_web_index(index, web_dir, max_size=max_size, quality=quality)
    return outcomes


def total_bytes(web_dir: Path) -> int:
    return sum(path.stat().st_size for path in web_dir.glob("*.jpg"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export approved images as small JPEGs.")
    parser.add_argument("--max-size", type=int, default=DEFAULT_MAX_SIZE, help="Longest side.")
    parser.add_argument("--quality", type=int, default=DEFAULT_QUALITY, help="JPEG quality.")
    parser.add_argument("--force", action="store_true", help="Re-encode unchanged images too.")
    args = parser.parse_args(argv)

    manifest = load_manifest()
    if not manifest.entries:
        print("The manifest has no approved images.")
        return 0
    outcomes = export_web(manifest, max_size=args.max_size, quality=args.quality, force=args.force)
    for outcome in outcomes:
        if outcome.status != "unchanged":
            print(f"{outcome.product_number}: {outcome.status} {outcome.detail}".rstrip())
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    size = total_bytes(WEB_DIR)
    print(", ".join(f"{status} {count}" for status, count in sorted(counts.items())))
    print(f"{WEB_DIR}: {size / 1024 / 1024:.2f} MB in {len(list(WEB_DIR.glob('*.jpg')))} files")
    if size > TARGET_TOTAL_BYTES:
        print("Over the 6 MB target. Try a lower --quality or --max-size.")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
