"""Upload of approved images against a fake Admin API."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from PIL import Image

from tools.product_images.export_web import export_web, load_web_index
from tools.product_images.manifest import Manifest
from tools.product_images.storage import GenerationParams, save_generation
from tools.product_images.upload import (
    default_source,
    file_name_for,
    media_id_for,
    product_media_id_for,
    upload_approved,
    verify_covers,
)

PARAMS = GenerationParams("p", 7, 4, 768, 768, "flux2-klein-4b", None, 4)
FOLDER_ID = "folder-product"


class FakeAdmin:
    """Just enough of the Admin API: product, media, product_media, default folder."""

    def __init__(self, numbers: list[str]) -> None:
        self.products = {
            n: {"id": f"pid-{n}", "productNumber": n, "name": f"Name {n}", "coverId": None}
            for n in numbers
        }
        self.media: dict[str, dict[str, Any]] = {}
        self.product_media: dict[str, dict[str, Any]] = {}
        self.calls: list[tuple[str, str]] = []
        self.uploads: list[tuple[str, str]] = []

    def _product_view(self, product: dict[str, Any]) -> dict[str, Any]:
        rows = [
            {**row, "media": self.media.get(row["mediaId"])}
            for row in self.product_media.values()
            if row["productId"] == product["id"]
        ]
        cover = self.product_media.get(product["coverId"]) if product["coverId"] else None
        return {**product, "cover": cover, "media": rows}

    def search(self, entity: str, criteria: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(("search", entity))
        value = criteria["filter"][0]["value"]
        if entity == "product":
            found = [self._product_view(p) for p in self.products.values()]
            return {"data": [p for p in found if p["productNumber"] == value]}
        if entity == "media":
            return {"data": [self.media[value]] if value in self.media else []}
        if entity == "media-default-folder":
            return {"data": [{"entity": "product", "folder": {"id": FOLDER_ID}}]}
        raise AssertionError(entity)

    def request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any:
        self.calls.append((method, path))
        if (method, path) == ("POST", "/api/media"):
            self.media[payload["id"]] = {**payload, "fileName": None, "url": None}
        elif method == "PATCH" and path.startswith("/api/product/"):
            product = next(p for p in self.products.values() if p["id"] == payload["id"])
            for row in payload["media"]:
                self.product_media[row["id"]] = {**row, "productId": product["id"]}
            product["coverId"] = payload["coverId"]
        elif (method, path) == ("POST", "/api/_action/sync"):
            for operation in payload.values():
                assert operation["entity"] == "product_media"
                for row in operation["payload"]:
                    self.product_media.pop(row["id"])
        else:
            raise AssertionError((method, path))
        return None

    def upload_binary(self, path: str, data: bytes, content_type: str) -> Any:
        self.calls.append(("UPLOAD", path))
        magic = {"image/png": b"\x89PNG", "image/jpeg": b"\xff\xd8"}[content_type]
        assert data.startswith(magic)
        self.uploads.append((path, content_type))
        media_id = path.split("/")[4]
        extension = path.split("extension=")[1].split("&")[0]
        name = path.split("fileName=")[1]
        self.media[media_id].update(fileName=name, url=f"http://shop/media/{name}.{extension}")


def approved(tmp_path, numbers: list[str], color=(10, 20, 30)) -> Manifest:
    manifest = Manifest()
    for index, number in enumerate(numbers):
        image = Image.new("RGB", (8, 8), color)
        generation = save_generation(
            image, number, PARAMS, 1.0, "0.24.0", root=tmp_path,
            now=datetime(2026, 12, 11, 10, 0, index, color[0]),
        )  # fmt: skip
        manifest.approve(generation)
    return manifest


def test_upload_creates_media_uploads_file_and_sets_cover(tmp_path):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path, ["KB-1"])
    entry = manifest.get("KB-1")

    outcomes = upload_approved(client, manifest, images_dir=tmp_path)

    assert [(o.product_number, o.status) for o in outcomes] == [("KB-1", "uploaded")]
    media_id = media_id_for("KB-1", entry.sha256)
    assert client.media[media_id]["mediaFolderId"] == FOLDER_ID
    assert client.media[media_id]["fileName"] == file_name_for("KB-1", entry.sha256)
    assert client.products["KB-1"]["coverId"] == product_media_id_for("KB-1", entry.sha256)
    writes = [call for call in client.calls if call[0] != "search"]
    assert [method for method, _ in writes] == ["POST", "UPLOAD", "PATCH"]


def test_second_run_skips_products_whose_cover_matches(tmp_path):
    client = FakeAdmin(["KB-1", "KB-2"])
    manifest = approved(tmp_path, ["KB-1", "KB-2"])
    upload_approved(client, manifest, images_dir=tmp_path)
    client.calls.clear()

    outcomes = upload_approved(client, manifest, images_dir=tmp_path)

    assert {o.status for o in outcomes} == {"skipped"}
    assert all(call[0] == "search" for call in client.calls)


def test_new_approval_replaces_cover_and_removes_the_old_product_media(tmp_path):
    client = FakeAdmin(["KB-1"])
    first = approved(tmp_path, ["KB-1"], color=(1, 1, 1))
    upload_approved(client, first, images_dir=tmp_path)
    second = approved(tmp_path, ["KB-1"], color=(2, 2, 2))

    outcomes = upload_approved(client, second, images_dir=tmp_path)

    assert outcomes[0].status == "uploaded"
    new_id = product_media_id_for("KB-1", second.get("KB-1").sha256)
    assert list(client.product_media) == [new_id]
    assert client.products["KB-1"]["coverId"] == new_id
    assert len(client.media) == 2  # the old file stays in the media library


def test_resume_after_partial_failure_does_not_upload_twice(tmp_path):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path, ["KB-1"])
    entry = manifest.get("KB-1")
    media_id = media_id_for("KB-1", entry.sha256)
    client.media[media_id] = {"id": media_id, "fileName": file_name_for("KB-1", entry.sha256)}

    outcomes = upload_approved(client, manifest, images_dir=tmp_path)

    assert outcomes[0].status == "uploaded"
    writes = [method for method, _ in client.calls if method != "search"]
    assert writes == ["PATCH"]


def test_dry_run_writes_nothing(tmp_path):
    client = FakeAdmin(["KB-1"])
    outcomes = upload_approved(client, approved(tmp_path, ["KB-1"]), tmp_path, dry_run=True)
    assert outcomes[0].status == "would-upload"
    assert all(call[0] == "search" for call in client.calls)


def test_errors_for_missing_file_changed_file_and_unknown_product(tmp_path):
    client = FakeAdmin(["KB-1", "KB-2"])
    manifest = approved(tmp_path, ["KB-1", "KB-2", "KB-3"])
    (tmp_path / "KB-1" / manifest.get("KB-1").file).unlink()
    (tmp_path / "KB-2" / manifest.get("KB-2").file).write_bytes(b"\x89PNG changed")

    outcomes = {o.product_number: o for o in upload_approved(client, manifest, tmp_path)}

    assert outcomes["KB-1"].status == "error" and "missing file" in outcomes["KB-1"].detail
    assert outcomes["KB-2"].status == "error" and "sha256" in outcomes["KB-2"].detail
    assert outcomes["KB-3"].status == "error" and "not found" in outcomes["KB-3"].detail
    assert not client.media


def test_only_filter_limits_the_products(tmp_path):
    client = FakeAdmin(["KB-1", "KB-2"])
    outcomes = upload_approved(
        client, approved(tmp_path, ["KB-1", "KB-2"]), tmp_path, only={"KB-2"}
    )
    assert [o.product_number for o in outcomes] == ["KB-2"]


def test_web_source_uploads_the_committed_jpeg(tmp_path):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path, ["KB-1"])
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    jpeg_sha = load_web_index(web_dir)["KB-1"].sha256

    outcomes = upload_approved(client, manifest, tmp_path, source="web", web_dir=web_dir)

    assert [(o.status, o.detail) for o in outcomes] == [("uploaded", "KB-1.jpg")]
    [(path, content_type)] = client.uploads
    assert content_type == "image/jpeg" and "extension=jpg&" in path
    media_id = media_id_for("KB-1", jpeg_sha)
    assert client.media[media_id]["fileName"] == file_name_for("KB-1", jpeg_sha)
    assert client.products["KB-1"]["coverId"] == product_media_id_for("KB-1", jpeg_sha)

    again = upload_approved(client, manifest, tmp_path, source="web", web_dir=web_dir)
    assert [o.status for o in again] == ["skipped"]


def test_web_source_works_without_the_pngs(tmp_path):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path / "png", ["KB-1"])
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path / "png", web_dir)
    missing = tmp_path / "fresh-clone-has-no-pngs"

    assert default_source(missing) == "web"
    assert default_source(tmp_path / "png") == "png"
    outcomes = upload_approved(client, manifest, missing, source="web", web_dir=web_dir)
    assert [o.status for o in outcomes] == ["uploaded"]


def test_web_source_replaces_a_png_cover_from_this_tool(tmp_path):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path, ["KB-1"])
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    upload_approved(client, manifest, tmp_path)

    outcomes = upload_approved(client, manifest, tmp_path, source="web", web_dir=web_dir)

    assert [o.status for o in outcomes] == ["uploaded"]
    jpeg_sha = load_web_index(web_dir)["KB-1"].sha256
    assert list(client.product_media) == [product_media_id_for("KB-1", jpeg_sha)]


def test_web_source_errors_for_missing_and_outdated_exports(tmp_path):
    client = FakeAdmin(["KB-1", "KB-2", "KB-3"])
    first = approved(tmp_path, ["KB-1", "KB-2", "KB-3"], color=(1, 1, 1))
    web_dir = tmp_path / "web"
    export_web(first, tmp_path, web_dir)
    second = approved(tmp_path, ["KB-1"], color=(2, 2, 2))  # approved again, not exported
    manifest = Manifest({**first.entries, "KB-1": second.get("KB-1")})
    (web_dir / "KB-2.jpg").unlink()
    (web_dir / "KB-3.jpg").write_bytes(b"\xff\xd8 edited")

    outcomes = {
        o.product_number: o
        for o in upload_approved(client, manifest, tmp_path, source="web", web_dir=web_dir)
    }

    assert "earlier approval" in outcomes["KB-1"].detail
    assert "no web image" in outcomes["KB-2"].detail
    assert "index.json" in outcomes["KB-3"].detail
    assert {o.status for o in outcomes.values()} == {"error"}
    assert not client.media


def test_verify_covers_checks_the_web_image_ids(tmp_path, monkeypatch):
    client = FakeAdmin(["KB-1"])
    manifest = approved(tmp_path, ["KB-1"])
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    upload_approved(client, manifest, tmp_path, source="web", web_dir=web_dir)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr("urllib.request.urlopen", lambda url, timeout: Response())

    web = verify_covers(client, manifest, source="web", web_dir=web_dir)
    png = verify_covers(client, manifest, source="png")
    assert [o.status for o in web] == ["ok"]
    assert [o.status for o in png] == ["error"]  # the cover is the JPEG, not the PNG
