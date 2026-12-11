"""Build one image prompt per product from the seed data and the shared style."""

from __future__ import annotations

import re

from advisor.product import Product
from advisor.source import JsonSource
from tools.product_images.config import ImageConfig

_SHORT = re.compile(r"\bis (an? [^.]*?)(?: from | for |\.|$)")


def load_products() -> list[Product]:
    """Seed catalog, the same products scripts/seed_products.py writes to the shop."""
    return JsonSource().load_products()


def item_name(product: Product) -> str:
    """Product name without the manufacturer, so no brand reaches the prompt."""
    name = product.name
    if name.lower().startswith(product.manufacturer.lower()):
        name = name[len(product.manufacturer) :]
    name = name.replace(product.manufacturer, "")
    return " ".join(name.split()) or product.category


def short_description(product: Product) -> str:
    """The "is a ..." phrase of the first sentence, e.g. "a capsule machine"."""
    first = product.description.split(". ", 1)[0]
    match = _SHORT.search(first)
    if not match:
        return ""
    return match.group(1).replace(product.manufacturer, "").strip()


def visual_details(product: Product, config: ImageConfig) -> list[str]:
    details: list[str] = []
    for group, mapping in config.properties.items():
        value = product.properties.get(group)
        if value is None:
            continue
        phrase = mapping[value] if value in mapping else mapping.get("default")
        if phrase:
            details.append(phrase.format(value=value))
    return details


def build_prompt(product: Product, config: ImageConfig) -> str:
    subject = config.product_overrides.get(product.product_number)
    if subject is None:
        subject = config.categories.get(product.category)
    if subject is None:
        raise SystemExit(
            f"{product.product_number}: category {product.category!r} has no subject in the "
            "image config."
        )
    details = visual_details(product, config)
    prompt = config.prompt_template.format(
        subject=subject,
        item=item_name(product),
        details="".join(f", {detail}" for detail in details),
        short=short_description(product),
        style=config.style,
    )
    return " ".join(prompt.split())
