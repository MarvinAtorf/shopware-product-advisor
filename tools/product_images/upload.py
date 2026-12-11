"""Push approved images to Shopware as product covers (Admin API).

    uv run python -m tools.product_images.upload [--dry-run] [--products KB-1001,KB-1002]
    uv run python -m tools.product_images.upload --verify

Needs the shop running. Per approved product:
1. find the product by productNumber, with its cover and media
2. skip it if the cover already is the manifest's image
3. create the media entity (product media folder) and upload the PNG
4. add it as product media at position 0 and set it as cover
5. remove product media rows of earlier images from this tool

Media ids are uuid5 values of product number and image sha256, so a re-run
after a failure picks up where it stopped and never creates duplicates.
"""

from __future__ import annotations

import argparse
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from advisor.source import ID_NAMESPACE
from tools.product_images import IMAGES_DIR
from tools.product_images.manifest import Manifest, ManifestEntry, load_manifest
from tools.product_images.storage import sha256_file


class AdminClient(Protocol):
    def search(self, entity: str, criteria: dict[str, Any]) -> dict[str, Any]: ...
    def request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any: ...
    def upload_binary(self, path: str, data: bytes, content_type: str) -> Any: ...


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
    entry: ManifestEntry,
    images_dir: Path,
    folder_id: str | None,
    *,
    dry_run: bool,
) -> UploadOutcome:
    path = images_dir / product_number / entry.file
    if not path.is_file():
        return UploadOutcome(product_number, "error", f"missing file {path}")
    if sha256_file(path) != entry.sha256:
        return UploadOutcome(product_number, "error", f"{path.name} does not match manifest sha256")

    product = find_product(client, product_number)
    if product is None:
        return UploadOutcome(product_number, "error", "product not found in the shop")

    media_id = media_id_for(product_number, entry.sha256)
    product_media_id = product_media_id_for(product_number, entry.sha256)
    if cover_media_id(product) == media_id:
        return UploadOutcome(product_number, "skipped", "cover already matches the manifest")
    if dry_run:
        return UploadOutcome(product_number, "would-upload", entry.file)

    media = _media(client, media_id)
    if media is None:
        payload: dict[str, Any] = {"id": media_id, "alt": product.get("name") or product_number}
        if folder_id:
            payload["mediaFolderId"] = folder_id
        client.request("POST", "/api/media", payload)
        media = {}
    if not media.get("fileName"):
        name = file_name_for(product_number, entry.sha256)
        client.upload_binary(
            f"/api/_action/media/{media_id}/upload?extension=png&fileName={name}",
            path.read_bytes(),
            "image/png",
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
    return UploadOutcome(product_number, "uploaded", entry.file)


def upload_approved(
    client: AdminClient,
    manifest: Manifest,
    images_dir: Path = IMAGES_DIR,
    only: set[str] | None = None,
    *,
    dry_run: bool = False,
) -> list[UploadOutcome]:
    numbers = [n for n in sorted(manifest.entries) if only is None or n in only]
    if not numbers:
        return []
    folder_id = product_media_folder_id(client)
    return [
        upload_one(client, n, manifest.entries[n], images_dir, folder_id, dry_run=dry_run)
        for n in numbers
    ]


def verify_covers(
    client: AdminClient, manifest: Manifest, only: set[str] | None = None
) -> list[UploadOutcome]:
    """Check that each approved product's cover is the manifest image and its URL loads."""
    import urllib.request

    outcomes: list[UploadOutcome] = []
    for number in sorted(manifest.entries):
        if only is not None and number not in only:
            continue
        entry = manifest.entries[number]
        product = find_product(client, number)
        expected = media_id_for(number, entry.sha256)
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
    args = parser.parse_args(argv)

    from advisor.shopware_admin import ShopwareClient

    manifest = load_manifest()
    only = {n.strip() for n in args.products.split(",")} if args.products else None
    if not manifest.entries:
        print("The manifest has no approved images.")
        return 0
    client = ShopwareClient.from_env()
    if args.verify:
        outcomes = verify_covers(client, manifest, only)
    else:
        outcomes = upload_approved(client, manifest, only=only, dry_run=args.dry_run)
    for outcome in outcomes:
        print(f"{outcome.product_number}: {outcome.status} {outcome.detail}".rstrip())
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
    print(", ".join(f"{status} {count}" for status, count in sorted(counts.items())) or "nothing")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
