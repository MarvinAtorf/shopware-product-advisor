"""Seed products from JSON match the same products from the Store API."""

import httpx
import pytest

from advisor import REPO_ROOT
from advisor.source import (
    SHOPWARE_ENV_KEYS,
    JsonSource,
    ShopwareSource,
    parse_root_category_ids,
    read_env_file,
)


def test_json_and_shopware_agree_on_seed_products():
    try:
        values = read_env_file(REPO_ROOT / ".env")
    except SystemExit as exc:
        pytest.skip(str(exc))
    if any(not values.get(key) for key in SHOPWARE_ENV_KEYS):
        pytest.skip("Shopware URL, access key, or root category ids are not configured.")
    try:
        shop_products = ShopwareSource(
            values["SHOPWARE_URL"],
            values["SHOPWARE_SALES_CHANNEL_ACCESS_KEY"],
            parse_root_category_ids(values["SHOPWARE_ROOT_CATEGORY_IDS"]),
        ).load_products()
    except httpx.TransportError as exc:
        pytest.skip(f"Shopware is not reachable: {exc}")

    json_products = {product.product_number: product for product in JsonSource().load_products()}
    shop_by_number = {product.product_number: product for product in shop_products}
    assert sorted(shop_by_number) == sorted(json_products)

    for number, expected in json_products.items():
        actual = shop_by_number[number]
        assert actual.id == expected.id
        assert actual.name == expected.name
        assert actual.manufacturer == expected.manufacturer
        assert actual.category == expected.category
        assert round(actual.price_gross, 2) == round(expected.price_gross, 2)
        assert actual.stock == expected.stock
        assert actual.properties == expected.properties
        assert actual.description == expected.description
        assert actual.url is None or actual.url.startswith(values["SHOPWARE_URL"].rstrip("/"))
