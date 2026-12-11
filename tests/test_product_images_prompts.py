"""Prompt building for tools/product_images. No model is loaded."""

import pytest

from advisor.product import Product
from tools.product_images.config import load_config, parse_config
from tools.product_images.prompts import (
    build_prompt,
    item_name,
    load_products,
    short_description,
    visual_details,
)

RAW = {
    "prompt_template": "{subject} ({item}){details}. {style}",
    "style": "Studio   photo,\n grey background. No text.",
    "categories": {"Espresso machines": "an espresso machine", "Coffee beans": "a coffee bag"},
    "product_overrides": {"KB-9": "a special tamper"},
    "properties": {
        "Housing colour": {"default": "{value} housing"},
        "Milk system": {"none": None, "manual steam wand": "with a steam wand"},
        "Controls": {"app": None, "default": None},
    },
    "model": {"name": "flux2-klein-4b", "path": "mlx-community/flux2-klein-4b-4bit", "quantize": 4},
}


def product(**changes) -> Product:
    values = {
        "id": "x",
        "product_number": "KB-1",
        "name": "Oakmere Lumen 5",
        "manufacturer": "Oakmere",
        "category": "Espresso machines",
        "price_gross": 499.0,
        "stock": 3,
        "properties": {
            "Housing colour": "stainless steel",
            "Milk system": "manual steam wand",
            "Controls": "rotary dial",
            "Price range": "€300–700",
        },
        "description": "The Oakmere Lumen 5 is an espresso machine from Oakmere for enthusiasts. "
        "It costs 499 EUR.",
    }
    values.update(changes)
    return Product(**values)


def test_prompt_has_subject_details_and_shared_style():
    config = parse_config(RAW)
    prompt = build_prompt(product(), config)
    assert prompt == (
        "an espresso machine (Lumen 5), stainless steel housing, with a steam wand. "
        "Studio photo, grey background. No text."
    )


def test_prompt_never_contains_brand_price_or_unlisted_properties():
    prompt = build_prompt(product(), parse_config(RAW))
    assert "Oakmere" not in prompt
    assert "499" not in prompt and "€" not in prompt
    assert "rotary dial" not in prompt  # Controls default maps to null


def test_null_mapping_drops_the_property():
    details = visual_details(product(properties={"Milk system": "none"}), parse_config(RAW))
    assert details == []


def test_product_override_replaces_category_subject():
    prompt = build_prompt(product(product_number="KB-9"), parse_config(RAW))
    assert prompt.startswith("a special tamper (Lumen 5)")


def test_unknown_category_is_an_error():
    with pytest.raises(SystemExit, match="no subject"):
        build_prompt(product(category="Teapots"), parse_config(RAW))


def test_item_name_and_short_description_strip_the_brand():
    item = product(name="Brindle & Care Tamper 58", manufacturer="Brindle & Care")
    assert item_name(item) == "Tamper 58"
    assert short_description(product()) == "an espresso machine"


def test_short_description_is_available_to_the_template():
    raw = dict(RAW, prompt_template="{short}. {style}")
    assert build_prompt(product(), parse_config(raw)).startswith("an espresso machine. Studio")


def test_repo_template_keeps_the_product_name_out():
    config = load_config()
    aroma = next(p for p in load_products() if p.product_number == "KB-1001")
    assert "Aroma 200" not in build_prompt(aroma, config)


def test_repo_config_covers_every_seed_product():
    config = load_config()
    products = load_products()
    assert len(products) == 104
    prompts = {p.product_number: build_prompt(p, config) for p in products}
    for p in products:
        assert p.manufacturer not in prompts[p.product_number]
        assert config.style in prompts[p.product_number]
    assert config.model.name == "flux2-klein-4b"
    assert config.model.quantize == 4
    assert (config.defaults.width, config.defaults.height) == (768, 768)
    assert config.defaults.max_size == 1024
