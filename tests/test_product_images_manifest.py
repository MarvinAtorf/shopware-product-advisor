"""Manifest and image storage for tools/product_images."""

import json
from datetime import datetime

import pytest
from PIL import Image

from tools.product_images.manifest import Manifest, load_manifest, save_manifest
from tools.product_images.storage import (
    GenerationParams,
    list_generations,
    save_generation,
    sha256_file,
)

PARAMS = GenerationParams(
    prompt="a grinder. Studio photo.",
    seed=42,
    steps=4,
    width=768,
    height=768,
    model="flux2-klein-4b",
    model_path="mlx-community/flux2-klein-4b-4bit",
    quantize=4,
)


def save(tmp_path, number="KB-1", seed=42, second=0):
    image = Image.new("RGB", (16, 16), (seed % 255, 0, 0))
    params = GenerationParams(**{**PARAMS.__dict__, "seed": seed})
    return save_generation(
        image, number, params, 12.345, "0.24.0", root=tmp_path,
        now=datetime(2026, 12, 11, 10, 0, second),
    )  # fmt: skip


def test_save_generation_writes_png_and_sidecar(tmp_path):
    generation = save(tmp_path)
    png = tmp_path / "KB-1" / generation.file
    assert png.is_file()
    assert generation.file == "20261211-100000-000000-s42.png"
    assert generation.sha256 == sha256_file(png)
    assert generation.seconds == 12.35
    sidecar = json.loads(png.with_suffix(".json").read_text())
    assert sidecar["params"]["seed"] == 42
    assert sidecar["params"]["model_path"] == "mlx-community/flux2-klein-4b-4bit"


def test_list_generations_newest_first_and_ignores_orphans(tmp_path):
    save(tmp_path, seed=1, second=1)
    save(tmp_path, seed=2, second=2)
    (tmp_path / "KB-1" / "broken.json").write_text("{}")
    (tmp_path / "KB-1" / "broken.png").write_bytes(b"")
    seeds = [g.params.seed for g in list_generations("KB-1", root=tmp_path)]
    assert seeds == [2, 1]
    assert list_generations("KB-404", root=tmp_path) == []


def test_manifest_round_trip_keeps_everything_needed_to_reproduce(tmp_path):
    generation = save(tmp_path)
    manifest = Manifest()
    manifest.approve(generation)
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)

    loaded = load_manifest(path)
    entry = loaded.get("KB-1")
    assert entry is not None
    assert entry.file == generation.file
    assert entry.sha256 == generation.sha256
    assert entry.mflux_version == "0.24.0"
    assert entry.params() == generation.params


def test_manifest_file_is_sorted_and_stable(tmp_path):
    manifest = Manifest()
    manifest.approve(save(tmp_path, number="KB-2"))
    manifest.approve(save(tmp_path, number="KB-1"))
    path = tmp_path / "manifest.json"
    save_manifest(manifest, path)
    first = path.read_text()
    save_manifest(load_manifest(path), path)
    assert path.read_text() == first
    assert list(json.loads(first)["products"]) == ["KB-1", "KB-2"]
    assert first.endswith("\n")
    assert not (tmp_path / "manifest.json.tmp").exists()


def test_approving_again_replaces_the_entry(tmp_path):
    manifest = Manifest()
    manifest.approve(save(tmp_path, seed=1, second=1))
    manifest.approve(save(tmp_path, seed=2, second=2))
    assert manifest.get("KB-1").seed == 2
    manifest.remove("KB-1")
    assert manifest.get("KB-1") is None


def test_missing_manifest_is_empty_and_wrong_version_fails(tmp_path):
    assert load_manifest(tmp_path / "none.json").entries == {}
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"version": 99, "products": {}}))
    with pytest.raises(SystemExit):
        load_manifest(bad)
