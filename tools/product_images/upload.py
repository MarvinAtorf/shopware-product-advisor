"""Push approved images to Shopware as product covers (Admin API).

    uv run python -m tools.product_images.upload [--dry-run] [--products KB-1001,KB-1002]
    uv run python -m tools.product_images.upload --source web
    uv run python -m tools.product_images.upload --verify

Needs the shop running. Two sources for the same approved images:
- png: the generated PNGs in data/product-images/ (gitignored, this machine only)
- web: the committed JPEGs in data/product-images-web/ (from export_web), so a
  fresh clone can set covers without running FLUX. Default when
  data/product-images/ is missing.

Per approved product:
1. find the product by productNumber, with its cover and media
2. skip it if the cover already is this image
3. create the media entity (product media folder) and upload the file
4. add it as product media at position 0 and set it as cover
5. remove product media rows of earlier images from this tool

Media ids are uuid5 values of product number and the uploaded file's sha256,
so a re-run after a failure picks up where it stopped and never creates
duplicates. A PNG and its JPEG are different files with different ids.
"""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from advisor.source import ID_NAMESPACE
from tools.product_images import IMAGES_DIR, WEB_DIR
from tools.product_images.export_web import WebImage, load_web_index, web_path
from tools.product_images.manifest import Manifest, ManifestEntry, load_manifest
from tools.product_images.storage import sha256_file


class AdminClient(Protocol):
    def search(self, entity: str, criteria: dict[str, Any]) -> dict[str, Any]: ...
    def request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any: ...
    def upload_binary(self, path: str, data: bytes, content_type: str) -> Any: ...


SOURCES = ("png", "web")


@dataclass(frozen=True)
class SourceImage:
    """The file to upload for one product and the sha256 its media id is built from."""

    path: Path
    sha256: str
    extension: str
    content_type: str


@dataclass(frozen=True)
class UploadOutcome:
    product_number: str
    status: str  # uploaded | skipped | would-upload | error
    detail: str = ""


def _uuid(*parts: str) -> str:
    return uuid.uuid5(ID_NAMESPACE, ":".join(parts)).hex


def media_id_for(product_number: str, sha256: str) -> str:
    return _uuid("product-image-media", product_number, sha256)


def product_media_id_for(product_number: str, sha256: str) -> str:
    return _uuid("product-image-product-media", product_number, sha256)


def file_name_for(product_number: str, sha256: str) -> str:
    """Shopware file name, unique per image. Also marks media this tool created."""
    return f"{product_number}-{sha256[:12]}"


def default_source(images_dir: Path = IMAGES_DIR) -> str:
    return "png" if images_dir.is_dir() else "web"


def png_image(product_number: str, entry: ManifestEntry, images_dir: Path) -> SourceImage | str:
    """The approved PNG, or an error text."""
    path = images_dir / product_number / entry.file
    if not path.is_file():
        return f"missing file {path}"
    if sha256_file(path) != entry.sha256:
        return f"{path.name} does not match manifest sha256"
    return SourceImage(path, entry.sha256, "png", "image/png")


def web_image(
    product_number: str, entry: ManifestEntry, web_dir: Path, web_index: dict[str, WebImage]
) -> SourceImage | str:
    """The committed JPEG of the approved PNG, or an error text."""
    known = web_index.get(product_number)
    path = web_path(web_dir, product_number)
    if known is None or not path.is_file():
        return f"no web image {path}; run tools.product_images.export_web"
    if known.source_sha256 != entry.sha256:
        return f"{path.name} is from an earlier approval; run tools.product_images.export_web"
    if sha256_file(path) != known.sha256:
        return f"{path.name} does not match {web_dir.name}/index.json"
    return SourceImage(path, known.sha256, "jpg", "image/jpeg")


class ImageResolver:
    """Find the file to upload for a manifest entry, from one source."""

    def __init__(self, source: str, images_dir: Path = IMAGES_DIR, web_dir: Path = WEB_DIR) -> None:
        if source not in SOURCES:
            raise SystemExit(f"Unknown image source {source!r}; use one of {', '.join(SOURCES)}.")
        self.source = source
        self.images_dir = images_dir
        self.web_dir = web_dir
        self.web_index = load_web_index(web_dir) if source == "web" else {}

    def __call__(self, product_number: str, entry: ManifestEntry) -> SourceImage | str:
        if self.source == "web":
            return web_image(product_number, entry, self.web_dir, self.web_index)
        return png_image(product_number, entry, self.images_dir)


def _rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    data = body.get("data")
    return data if isinstance(data, list) else []


def find_product(client: AdminClient, product_number: str) -> dict[str, Any] | None:
    rows = _rows(
        client.search(
            "product",
            {
                "limit": 2,
                "filter": [{"type": "equals", "field": "productNumber", "value": product_number}],
                "associations": {"cover": {}, "media": {"associations": {"media": {}}}},
            },
        )
    )
    if len(rows) > 1:
        raise SystemExit(f"More than one product has number {product_number}.")
    return rows[0] if rows else None


def product_media_folder_id(client: AdminClient) -> str | None:
    rows = _rows(
        client.search(
            "media-default-folder",
            {
                "limit": 1,
                "filter": [{"type": "equals", "field": "entity", "value": "product"}],
                "associations": {"folder": {}},
            },
        )
    )
    folder = rows[0].get("folder") if rows else None
    return folder.get("id") if isinstance(folder, dict) else None


def _media(client: AdminClient, media_id: str) -> dict[str, Any] | None:
    rows = _rows(
        client.search(
            "media", {"limit": 1, "filter": [{"type": "equals", "field": "id", "value": media_id}]}
        )
    )
    return rows[0] if rows else None


def cover_media_id(product: dict[str, Any]) -> str | None:
    cover = product.get("cover")
    if isinstance(cover, dict) and isinstance(cover.get("mediaId"), str):
        return cover["mediaId"]
    return None


def stale_product_media(product: dict[str, Any], keep_id: str) -> list[str]:
    """Product media rows from earlier images of this tool, by their file name prefix."""
    number = product.get("productNumber", "")
    stale: list[str] = []
    for row in product.get("media") or []:
        media = row.get("media") if isinstance(row, dict) else None
        name = media.get("fileName") if isinstance(media, dict) else None
        if row.get("id") != keep_id and isinstance(name, str) and name.startswith(f"{number}-"):
            stale.append(row["id"])
    return stale


def upload_one(
    client: AdminClient,
    product_number: str,
    image: SourceImage | str,
    folder_id: str | None,
    *,
    dry_run: bool,
) -> UploadOutcome:
    if isinstance(image, str):
        return UploadOutcome(product_number, "error", image)

    product = find_product(client, product_number)
    if product is None:
        return UploadOutcome(product_number, "error", "product not found in the shop")

    media_id = media_id_for(product_number, image.sha256)
    product_media_id = product_media_id_for(product_number, image.sha256)
    if cover_media_id(product) == media_id:
        return UploadOutcome(product_number, "skipped", "cover already matches the manifest")
    if dry_run:
        return UploadOutcome(product_number, "would-upload", image.path.name)

    media = _media(client, media_id)
    if media is None:
        payload: dict[str, Any] = {"id": media_id, "alt": product.get("name") or product_number}
        if folder_id:
            payload["mediaFolderId"] = folder_id
        client.request("POST", "/api/media", payload)
        media = {}
    if not media.get("fileName"):
        name = file_name_for(product_number, image.sha256)
        client.upload_binary(
            f"/api/_action/media/{media_id}/upload?extension={image.extension}&fileName={name}",
            image.path.read_bytes(),
            image.content_type,
        )

    client.request(
        "PATCH",
        f"/api/product/{product['id']}",
        {
            "id": product["id"],
            "media": [{"id": product_media_id, "mediaId": media_id, "position": 0}],
            "coverId": product_media_id,
        },
    )
    stale = stale_product_media(product, product_media_id)
    if stale:
        client.request(
            "POST",
            "/api/_action/sync",
            {
                "remove-old-product-images": {
                    "entity": "product_media",
                    "action": "delete",
                    "payload": [{"id": row_id} for row_id in stale],
                }
            },
        )
    return UploadOutcome(product_number, "uploaded", image.path.name)


def upload_approved(
    client: AdminClient,
    manifest: Manifest,
    images_dir: Path = IMAGES_DIR,
    only: set[str] | None = None,
    *,
    dry_run: bool = False,
    source: str = "png",
    web_dir: Path = WEB_DIR,
) -> list[UploadOutcome]:
    numbers = [n for n in sorted(manifest.entries) if only is None or n in only]
    if not numbers:
        return []
    resolve = ImageResolver(source, images_dir, web_dir)
    folder_id = product_media_folder_id(client)
    return [
        upload_one(client, n, resolve(n, manifest.entries[n]), folder_id, dry_run=dry_run)
        for n in numbers
    ]


def verify_covers(
    client: AdminClient,
    manifest: Manifest,
    only: set[str] | None = None,
    *,
    source: str = "png",
    images_dir: Path = IMAGES_DIR,
    web_dir: Path = WEB_DIR,
) -> list[UploadOutcome]:
    """Check that each approved product's cover is the source's image and its URL loads.

    Only the ids are compared, so the local files need not be present for png.
    """
    import urllib.request

    web_index = load_web_index(web_dir) if source == "web" else {}
    outcomes: list[UploadOutcome] = []
    for number in sorted(manifest.entries):
        if only is not None and number not in only:
            continue
        entry = manifest.entries[number]
        if source == "web":
            known = web_index.get(number)
            if known is None or known.source_sha256 != entry.sha256:
                outcomes.append(UploadOutcome(number, "error", "no current web image"))
                continue
            sha = known.sha256
        else:
            sha = entry.sha256
        product = find_product(client, number)
        expected = media_id_for(number, sha)
        if product is None or cover_media_id(product) != expected:
            outcomes.append(UploadOutcome(number, "error", "cover is not the manifest image"))
            continue
        media = _media(client, expected) or {}
        url = media.get("url")
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                status = response.status
        except Exception as exc:  # reported per product, not raised
            outcomes.append(UploadOutcome(number, "error", f"{url}: {exc}"))
            continue
        outcomes.append(UploadOutcome(number, "ok", f"{url} ({status})"))
    return outcomes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload approved product images to Shopware.")
    parser.add_argument("--products", help="Comma-separated product numbers. Default: all.")
    parser.add_argument("--dry-run", action="store_true", help="Show what would be uploaded.")
    parser.add_argument("--verify", action="store_true", help="Only check the covers in the shop.")
    parser.add_argument(
        "--source",
        choices=SOURCES,
        help="png: data/product-images/, web: committed JPEGs in data/product-images-web/. "
        "Default: png if data/product-images/ exists, else web.",
    )
    args = parser.parse_args(argv)
    source = args.source or default_source()

    from advisor.shopware_admin import ShopwareClient

    manifest = load_manifest()
    only = {n.strip() for n in args.products.split(",")} if args.products else None
    if not manifest.entries:
        print("The manifest has no approved images.")
        return 0
    client = ShopwareClient.from_env()
    if args.verify:
        outcomes = verify_covers(client, manifest, only, source=source)
    else:
        outcomes = upload_approved(client, manifest, only=only, dry_run=args.dry_run, source=source)
    print(f"source: {source}")
    for outcome in outcomes:
        print(f"{outcome.product_number}: {outcome.status} {outcome.detail}".rstrip())
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    print(", ".join(f"{status} {count}" for status, count in sorted(counts.items())) or "nothing")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
