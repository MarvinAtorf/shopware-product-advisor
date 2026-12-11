"""Export of approved PNGs to the committed web JPEGs. No model calls."""

from __future__ import annotations

from datetime import datetime

from PIL import Image

from tools.product_images.export_web import export_web, load_web_index, total_bytes
from tools.product_images.manifest import Manifest
from tools.product_images.storage import GenerationParams, save_generation, sha256_file

PARAMS = GenerationParams("p", 7, 4, 768, 768, "flux2-klein-4b", None, 4)


def approve(manifest: Manifest, root, number: str, color, size=(768, 768)) -> None:
    generation = save_generation(
        Image.new("RGB", size, color), number, PARAMS, 1.0, "0.24.0", root=root,
        now=datetime(2026, 12, 11, 10, 0, 0, color[0]),
    )  # fmt: skip
    manifest.approve(generation)


def statuses(outcomes) -> dict[str, str]:
    return {o.product_number: o.status for o in outcomes}


def test_exports_small_jpegs_and_an_index(tmp_path):
    manifest = Manifest()
    approve(manifest, tmp_path, "KB-1", (10, 20, 30))
    approve(manifest, tmp_path, "KB-2", (40, 50, 60), size=(1024, 768))
    web_dir = tmp_path / "web"

    outcomes = export_web(manifest, tmp_path, web_dir, max_size=512, quality=80)

    assert statuses(outcomes) == {"KB-1": "exported", "KB-2": "exported"}
    with Image.open(web_dir / "KB-1.jpg") as image:
        assert (image.format, image.size) == ("JPEG", (512, 512))
    with Image.open(web_dir / "KB-2.jpg") as image:
        assert image.size == (512, 384)
    index = load_web_index(web_dir)
    assert index["KB-1"].source_sha256 == manifest.get("KB-1").sha256
    assert index["KB-1"].sha256 == sha256_file(web_dir / "KB-1.jpg")
    assert total_bytes(web_dir) > 0


def test_second_run_leaves_unchanged_images_alone(tmp_path):
    manifest = Manifest()
    approve(manifest, tmp_path, "KB-1", (10, 20, 30))
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    before = (web_dir / "KB-1.jpg").stat().st_mtime_ns

    outcomes = export_web(manifest, tmp_path, web_dir)

    assert statuses(outcomes) == {"KB-1": "unchanged"}
    assert (web_dir / "KB-1.jpg").stat().st_mtime_ns == before


def test_new_approval_is_exported_again(tmp_path):
    manifest = Manifest()
    approve(manifest, tmp_path, "KB-1", (10, 20, 30))
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    approve(manifest, tmp_path, "KB-1", (200, 20, 30))

    outcomes = export_web(manifest, tmp_path, web_dir)

    assert statuses(outcomes) == {"KB-1": "exported"}
    assert load_web_index(web_dir)["KB-1"].source_sha256 == manifest.get("KB-1").sha256


def test_removes_jpegs_of_products_no_longer_approved(tmp_path):
    manifest = Manifest()
    approve(manifest, tmp_path, "KB-1", (10, 20, 30))
    approve(manifest, tmp_path, "KB-2", (40, 50, 60))
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    manifest.remove("KB-2")

    outcomes = export_web(manifest, tmp_path, web_dir)

    assert statuses(outcomes) == {"KB-1": "unchanged", "KB-2": "removed"}
    assert not (web_dir / "KB-2.jpg").exists()
    assert set(load_web_index(web_dir)) == {"KB-1"}


def test_missing_png_is_an_error_and_keeps_the_committed_jpeg(tmp_path):
    manifest = Manifest()
    approve(manifest, tmp_path, "KB-1", (10, 20, 30))
    web_dir = tmp_path / "web"
    export_web(manifest, tmp_path, web_dir)
    old = load_web_index(web_dir)["KB-1"]
    approve(manifest, tmp_path, "KB-1", (99, 20, 30))
    (tmp_path / "KB-1" / manifest.get("KB-1").file).unlink()

    outcomes = export_web(manifest, tmp_path, web_dir)

    assert statuses(outcomes) == {"KB-1": "error"}
    assert load_web_index(web_dir)["KB-1"] == old
    assert (web_dir / "KB-1.jpg").is_file()
