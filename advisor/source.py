"""Load products from the seed file or the Shopware Store API."""

from __future__ import annotations

import json
import re
import uuid
from abc import ABC, abstractmethod
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from advisor import REPO_ROOT
from advisor.product import Product

# Same namespace as scripts/seed_products.py so JSON ids match the shop.
ID_NAMESPACE = uuid.UUID("f0c0ffee-6b7a-4c1e-9d11-0a1b2c3d4e5f")
SEED_PATH = REPO_ROOT / "data" / "seed_products.json"
ENV_PATH = REPO_ROOT / ".env"
STORE_PAGE_SIZE = 100
# The widget tile is 56px. A 112px thumbnail stays sharp at that size.
COVER_THUMBNAIL_MIN_WIDTH = 112
SHOPWARE_ENV_KEYS = (
    "SHOPWARE_URL",
    "SHOPWARE_SALES_CHANNEL_ACCESS_KEY",
    "SHOPWARE_ROOT_CATEGORY_IDS",
)
_WHITESPACE = re.compile(r"\s+")


def product_id(product_number: str) -> str:
    """Return the Shopware id for a product number.

    This is the uuid5 hex digest of ``product:{product_number}`` in the seed
    namespace, which is how scripts/seed_products.py assigns product ids.
    """
    return uuid.uuid5(ID_NAMESPACE, f"product:{product_number}").hex


class _TextExtractor(HTMLParser):
    """Collect visible text and drop tags."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def strip_html(value: str) -> str:
    """Return plain text with tags removed, entities decoded, and whitespace collapsed."""
    parser = _TextExtractor()
    parser.feed(value)
    parser.close()
    return _WHITESPACE.sub(" ", "".join(parser.parts)).strip()


def read_env_file(path: Path = ENV_PATH) -> dict[str, str]:
    """Read KEY=VALUE lines. Blank lines and comments are ignored."""
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Copy .env.example to .env and fill in the Shopware keys."
        )
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


class ProductSource(ABC):
    """Something that can load the catalog as Product rows."""

    @abstractmethod
    def load_products(self) -> list[Product]:
        """Return every product this source can see."""


class JsonSource(ProductSource):
    """Read data/seed_products.json. Product ids match the seed script."""

    def __init__(self, path: Path = SEED_PATH) -> None:
        self.path = path

    def load_products(self) -> list[Product]:
        if not self.path.is_file():
            raise SystemExit(f"Missing seed file {self.path}.")
        catalog = json.loads(self.path.read_text(encoding="utf-8"))
        rows = catalog.get("products") if isinstance(catalog, dict) else None
        if not isinstance(rows, list) or not rows:
            raise SystemExit("Seed file has no products.")
        return [_product_from_seed(row) for row in rows]


def _product_from_seed(row: dict[str, Any]) -> Product:
    number = row.get("productNumber")
    if not isinstance(number, str) or not number:
        raise SystemExit("Seed product is missing productNumber.")
    properties = row.get("properties")
    if not isinstance(properties, dict):
        raise SystemExit(f"{number} is missing properties.")
    return Product(
        id=product_id(number),
        product_number=number,
        name=_required_str(row, "name", number),
        manufacturer=_required_str(row, "manufacturer", number),
        category=_required_str(row, "category", number),
        price_gross=float(row["priceGross"]),
        stock=int(row["stock"]),
        properties={str(key): str(value) for key, value in properties.items()},
        description=strip_html(str(row.get("description") or "")),
        url=None,
    )


def _required_str(row: dict[str, Any], key: str, number: str) -> str:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise SystemExit(f"{number} is missing {key}.")
    return value


def parse_root_category_ids(value: str) -> list[str]:
    """Split a comma-separated list of Shopware category ids."""
    ids = [part.strip() for part in value.split(",") if part.strip()]
    if not ids:
        raise SystemExit("SHOPWARE_ROOT_CATEGORY_IDS is empty.")
    return ids


class ShopwareSource(ProductSource):
    """Load storefront products in the configured root categories and their children.

    Shopware 6.7 Store API: POST /store-api/product with the sw-access-key
    header. SEO paths are included only when sw-include-seo-urls is 1.
    Price is calculatedPrice.unitPrice, which is gross for the storefront
    tax state. categoryTree keeps products in those roots and in categories
    below them, and leaves the demo catalog out.
    """

    def __init__(
        self,
        base_url: str,
        access_key: str,
        root_category_ids: list[str],
        client: httpx.Client | None = None,
    ) -> None:
        if not root_category_ids:
            raise ValueError("root_category_ids must not be empty.")
        self.base_url = base_url.rstrip("/")
        self.access_key = access_key
        self.root_category_ids = list(root_category_ids)
        self._client = client

    @classmethod
    def from_env(cls, env_path: Path = ENV_PATH) -> ShopwareSource:
        values = read_env_file(env_path)
        missing = [key for key in SHOPWARE_ENV_KEYS if not values.get(key)]
        if missing:
            raise SystemExit(f".env is missing {', '.join(missing)}.")
        return cls(
            values["SHOPWARE_URL"],
            values["SHOPWARE_SALES_CHANNEL_ACCESS_KEY"],
            parse_root_category_ids(values["SHOPWARE_ROOT_CATEGORY_IDS"]),
        )

    def load_products(self) -> list[Product]:
        if self._client is not None:
            return self._load(self._client)
        with httpx.Client(base_url=self.base_url, timeout=60.0) as client:
            return self._load(client)

    def _load(self, client: httpx.Client) -> list[Product]:
        navigation_id = self._navigation_category_id(client)
        products: list[Product] = []
        page = 1
        total: int | None = None
        while True:
            body = self._request(
                client,
                "POST",
                "/store-api/product",
                {
                    "limit": STORE_PAGE_SIZE,
                    "page": page,
                    "total-count-mode": 1,
                    "sort": [{"field": "id", "order": "ASC"}],
                    "filter": [
                        {
                            "type": "equalsAny",
                            "field": "categoryTree",
                            "value": self.root_category_ids,
                        }
                    ],
                    "associations": {
                        "manufacturer": {},
                        "categories": {},
                        "properties": {"associations": {"group": {}}},
                        "seoUrls": {},
                        "cover": {"associations": {"media": {"associations": {"thumbnails": {}}}}},
                    },
                },
            )
            elements = body.get("elements")
            if not isinstance(elements, list):
                raise SystemExit("Store API product response did not contain elements.")
            reported = body.get("total")
            if not isinstance(reported, int):
                raise SystemExit("Store API product response did not contain total.")
            total = reported
            products.extend(self._to_product(element, navigation_id) for element in elements)
            if not elements or len(products) >= total:
                break
            page += 1
        if total is not None and len(products) != total:
            raise SystemExit(f"Store API returned {len(products)} products, expected {total}.")
        return products

    def _navigation_category_id(self, client: httpx.Client) -> str:
        body = self._request(client, "GET", "/store-api/context", None)
        sales_channel = body.get("salesChannel") if isinstance(body, dict) else None
        navigation_id = None
        if isinstance(sales_channel, dict):
            navigation_id = sales_channel.get("navigationCategoryId")
        if not isinstance(navigation_id, str) or not navigation_id:
            raise SystemExit("Store API context has no navigation category.")
        return navigation_id

    def _request(
        self,
        client: httpx.Client,
        method: str,
        path: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        try:
            response = client.request(method, path, headers=self._headers(), json=payload)
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            detail = exc.response.text[:500]
            raise SystemExit(
                f"Shopware {method} {path} failed ({exc.response.status_code}): {detail}"
            ) from exc
        body = response.json()
        if not isinstance(body, dict):
            raise SystemExit(f"Shopware {method} {path} returned a non-object response.")
        return body

    def _headers(self) -> dict[str, str]:
        return {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "sw-access-key": self.access_key,
            "sw-include-seo-urls": "1",
        }

    def _to_product(self, element: dict[str, Any], navigation_id: str) -> Product:
        number = element.get("productNumber")
        if not isinstance(number, str) or not number:
            raise SystemExit("Store API product is missing productNumber.")
        product_identifier = element.get("id")
        if not isinstance(product_identifier, str) or not product_identifier:
            raise SystemExit(f"{number} is missing id.")
        price = element.get("calculatedPrice")
        unit_price = price.get("unitPrice") if isinstance(price, dict) else None
        if not isinstance(unit_price, (int, float)):
            raise SystemExit(f"{number} is missing calculatedPrice.unitPrice.")
        stock = element.get("stock")
        if not isinstance(stock, int):
            raise SystemExit(f"{number} is missing stock.")
        manufacturer = element.get("manufacturer")
        manufacturer_name = _text(manufacturer, "name") if isinstance(manufacturer, dict) else None
        if not manufacturer_name:
            raise SystemExit(f"{number} is missing manufacturer.")
        name = _text(element, "name")
        if not name:
            raise SystemExit(f"{number} is missing name.")
        return Product(
            id=product_identifier,
            product_number=number,
            name=name,
            manufacturer=manufacturer_name,
            category=_category_name(element, navigation_id, number),
            price_gross=float(unit_price),
            stock=stock,
            properties=_properties(element, number),
            description=strip_html(_text(element, "description") or ""),
            url=_product_url(self.base_url, element),
            image_url=_cover_image_url(element),
        )


def _text(entity: dict[str, Any], field: str) -> str | None:
    """Read a translated field. Variants often leave the top-level value empty."""
    direct = entity.get(field)
    if isinstance(direct, str) and direct.strip():
        return direct
    translated = entity.get("translated")
    if isinstance(translated, dict):
        value = translated.get(field)
        if isinstance(value, str) and value.strip():
            return value
    return None


def _category_name(element: dict[str, Any], navigation_id: str, number: str) -> str:
    """Pick the storefront category.

    Seed categories are direct children of the sales-channel navigation.
    Demo products such as Men and Women sit deeper, and those keep their
    only assigned category so the full visible catalog can still be indexed.
    """
    categories = element.get("categories")
    if not isinstance(categories, list):
        raise SystemExit(f"{number} is missing categories.")
    under_navigation = [
        category
        for category in categories
        if isinstance(category, dict)
        and category.get("parentId") == navigation_id
        and _text(category, "name")
    ]
    if len(under_navigation) == 1:
        return str(_text(under_navigation[0], "name"))
    if len(under_navigation) > 1:
        raise SystemExit(
            f"{number} has {len(under_navigation)} categories under the storefront navigation."
        )
    named = [
        category
        for category in categories
        if isinstance(category, dict) and _text(category, "name")
    ]
    if len(named) == 1:
        return str(_text(named[0], "name"))
    raise SystemExit(
        f"{number} has {len(named)} categories and none directly under the storefront navigation."
    )


def _properties(element: dict[str, Any], number: str) -> dict[str, str]:
    raw = element.get("properties")
    if not isinstance(raw, list):
        raise SystemExit(f"{number} is missing properties.")
    grouped: dict[str, list[str]] = {}
    for option in raw:
        if not isinstance(option, dict):
            raise SystemExit(f"{number} has a property that is not an object.")
        group = option.get("group")
        group_name = _text(group, "name") if isinstance(group, dict) else None
        value = _text(option, "name")
        if not group_name or not value:
            raise SystemExit(f"{number} has a property without a group name or value.")
        values = grouped.setdefault(group_name, [])
        if value not in values:
            values.append(value)
    # One scalar per group. Seed products have a single option; demo variants can have several.
    return {name: ", ".join(sorted(values)) for name, values in grouped.items()}


def _cover_image_url(element: dict[str, Any]) -> str | None:
    """Store API cover thumbnail, or the media URL when no thumbnail is wide enough."""
    cover = element.get("cover")
    media = cover.get("media") if isinstance(cover, dict) else None
    if not isinstance(media, dict):
        return None
    sized: list[tuple[int, str]] = []
    thumbnails = media.get("thumbnails")
    if isinstance(thumbnails, list):
        for thumbnail in thumbnails:
            if not isinstance(thumbnail, dict):
                continue
            url = _http_url(thumbnail.get("url"))
            width = _pixel_width(thumbnail.get("width"))
            if url and width is not None:
                sized.append((width, url))
    wide = sorted(item for item in sized if item[0] >= COVER_THUMBNAIL_MIN_WIDTH)
    if wide:
        return wide[0][1]
    if sized:
        return max(sized)[1]
    return _http_url(media.get("url"))


def _http_url(value: object) -> str | None:
    if not isinstance(value, str) or not value:
        return None
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return value
    return None


def _pixel_width(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    return int(value)


def _product_url(base_url: str, element: dict[str, Any]) -> str | None:
    seo_urls = element.get("seoUrls")
    if not isinstance(seo_urls, list):
        return None
    canonical = next(
        (
            seo
            for seo in seo_urls
            if isinstance(seo, dict) and seo.get("isCanonical") is True and seo.get("seoPathInfo")
        ),
        None,
    )
    if not isinstance(canonical, dict):
        return None
    path = str(canonical["seoPathInfo"]).lstrip("/")
    if not path:
        return None
    return f"{base_url.rstrip('/')}/{path}"
