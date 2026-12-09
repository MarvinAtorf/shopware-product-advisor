"""Import data/seed_products.json into Shopware through the Sync API.

Credentials are read from .env in the repository root (SHOPWARE_URL,
SHOPWARE_ACCESS_KEY_ID, SHOPWARE_SECRET_ACCESS_KEY). Re-runs upsert the same
rows: every id is a uuid5 hex digest, and product ids are derived from the
product number.
"""

from __future__ import annotations

import argparse
import json
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEED_PATH = ROOT / "data" / "seed_products.json"
ENV_PATH = ROOT / ".env"
# Fixed namespace so ids stay stable across machines and re-runs.
ID_NAMESPACE = uuid.UUID("f0c0ffee-6b7a-4c1e-9d11-0a1b2c3d4e5f")
PRODUCT_BATCH = 20
VISIBILITY_ALL = 30
ENV_KEYS = ("SHOPWARE_URL", "SHOPWARE_ACCESS_KEY_ID", "SHOPWARE_SECRET_ACCESS_KEY")


def entity_id(*parts: str) -> str:
    """Return a 32-character Shopware id for a stable natural key."""
    digest = uuid.uuid5(ID_NAMESPACE, ":".join(parts)).hex
    if len(digest) != 32:
        raise RuntimeError(f"uuid5 hex digest had length {len(digest)}")
    return digest


def load_env(path: Path) -> dict[str, str]:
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
    missing = [key for key in ENV_KEYS if not values.get(key)]
    if missing:
        raise SystemExit(f".env is missing {', '.join(missing)}.")
    return {key: values[key] for key in ENV_KEYS}


def load_seed(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"Missing seed file {path}.")
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(catalog, dict):
        raise SystemExit("Seed file must be a JSON object.")
    return catalog


def validate_seed(catalog: dict[str, Any]) -> str:
    prefix = catalog.get("productNumberPrefix")
    if not isinstance(prefix, str) or not prefix:
        raise SystemExit("Seed file has no productNumberPrefix.")
    manufacturers = catalog.get("manufacturers")
    categories = catalog.get("categories")
    groups = catalog.get("propertyGroups")
    products = catalog.get("products")
    if not isinstance(manufacturers, list) or not manufacturers:
        raise SystemExit("Seed file has no manufacturers.")
    if not isinstance(categories, list) or not categories:
        raise SystemExit("Seed file has no categories.")
    if not isinstance(groups, list) or not groups:
        raise SystemExit("Seed file has no propertyGroups.")
    if not isinstance(products, list) or not products:
        raise SystemExit("Seed file has no products.")

    manufacturer_names = {item["name"] for item in manufacturers}
    category_names = set(categories)
    options: dict[str, set[str]] = {}
    for group in groups:
        name = group["name"]
        if name in options:
            raise SystemExit(f"Duplicate property group {name}.")
        options[name] = set(group["options"])

    numbers: set[str] = set()
    for product in products:
        number = product["productNumber"]
        if number in numbers:
            raise SystemExit(f"Duplicate product number {number}.")
        numbers.add(number)
        if not str(number).startswith(prefix):
            raise SystemExit(f"{number} does not start with prefix {prefix}.")
        if product["manufacturer"] not in manufacturer_names:
            raise SystemExit(f"{number} uses unknown manufacturer {product['manufacturer']}.")
        if product["category"] not in category_names:
            raise SystemExit(f"{number} uses unknown category {product['category']}.")
        for group_name, value in product["properties"].items():
            if group_name not in options or value not in options[group_name]:
                raise SystemExit(
                    f"{number} has property {group_name}={value!r} outside the seed options."
                )
    return prefix


class ShopwareClient:
    """Minimal Admin API client. The access token is kept in memory only."""

    def __init__(self, base_url: str, access_key_id: str, secret: str) -> None:
        self.base_url = base_url.rstrip("/")
        self._access_key_id = access_key_id
        self._secret = secret
        self._token: str | None = None

    def authenticate(self) -> None:
        body = self._send(
            "POST",
            "/api/oauth/token",
            {
                "grant_type": "client_credentials",
                "client_id": self._access_key_id,
                "client_secret": self._secret,
            },
            auth=False,
        )
        token = body.get("access_token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not token:
            raise SystemExit("Admin API token response did not contain access_token.")
        self._token = token

    def request(self, method: str, path: str, payload: dict[str, Any] | None) -> Any:
        if self._token is None:
            self.authenticate()
        return self._send(method, path, payload, auth=True)

    def _send(self, method: str, path: str, payload: dict[str, Any] | None, *, auth: bool) -> Any:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if auth:
            if self._token is None:
                raise RuntimeError("authenticate() must run before an authorized request.")
            headers["Authorization"] = f"Bearer {self._token}"
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.base_url + path,
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = _error_detail(exc.read().decode("utf-8", errors="replace"))
            raise SystemExit(f"Shopware {method} {path} failed ({exc.code}): {detail}") from exc
        except urllib.error.URLError as exc:
            raise SystemExit(f"Could not reach {self.base_url}: {exc.reason}") from exc
        if not raw:
            return None
        return json.loads(raw)

    def search(self, entity: str, criteria: dict[str, Any]) -> dict[str, Any]:
        body = self.request("POST", f"/api/search/{entity}", criteria)
        if not isinstance(body, dict):
            raise SystemExit(f"Unexpected search response for {entity}.")
        return body

    def sync(self, operations: dict[str, Any]) -> None:
        self.request("POST", "/api/_action/sync", operations)


def _error_detail(raw: str) -> str:
    try:
        body = json.loads(raw)
    except json.JSONDecodeError:
        return raw[:500]
    errors = body.get("errors") if isinstance(body, dict) else None
    if isinstance(errors, list) and errors and isinstance(errors[0], dict):
        detail = errors[0].get("detail") or errors[0].get("title") or errors[0]
        return str(detail)[:500]
    return raw[:500]


def _rows(body: dict[str, Any]) -> list[dict[str, Any]]:
    data = body.get("data")
    if not isinstance(data, list):
        raise SystemExit("Shopware search response did not contain a data list.")
    return data


def resolve_shop(client: ShopwareClient) -> dict[str, Any]:
    """Look up the live ids a storefront product needs. Fail if a lookup is ambiguous."""
    currencies = _rows(
        client.search(
            "currency",
            {"limit": 5, "filter": [{"type": "equals", "field": "isoCode", "value": "EUR"}]},
        )
    )
    default_eur = [row for row in currencies if row.get("isSystemDefault") is True]
    if len(default_eur) != 1:
        raise SystemExit(f"Expected one system-default EUR currency, found {len(default_eur)}.")

    taxes = _rows(
        client.search(
            "tax",
            {"limit": 10, "filter": [{"type": "equals", "field": "taxRate", "value": 19}]},
        )
    )
    if len(taxes) != 1:
        raise SystemExit(f"Expected one tax rate of 19, found {len(taxes)}.")

    channels = _rows(
        client.search(
            "sales-channel",
            {"limit": 20, "associations": {"type": {}}},
        )
    )
    storefront = [
        channel
        for channel in channels
        if channel.get("active")
        and channel.get("name") == "Storefront"
        and (channel.get("type") or {}).get("name") == "Storefront"
    ]
    if len(storefront) != 1:
        found = [channel.get("name") for channel in channels]
        raise SystemExit(f"Expected one active Storefront sales channel, found {found}.")
    channel = storefront[0]
    navigation_id = channel.get("navigationCategoryId")
    if not isinstance(navigation_id, str) or not navigation_id:
        raise SystemExit("Storefront sales channel has no navigation category.")

    listing = _exactly_named_cms(client, "Default listing layout", "product_list")
    detail = _exactly_named_cms(client, "Default product page Layout", "product_detail")
    config = client.request("GET", "/api/_info/config", None)
    worker = config.get("adminWorker") if isinstance(config, dict) else None
    worker_enabled = bool(isinstance(worker, dict) and worker.get("enableAdminWorker"))

    return {
        "currency_id": default_eur[0]["id"],
        "tax_id": taxes[0]["id"],
        "sales_channel_id": channel["id"],
        "navigation_category_id": navigation_id,
        "listing_cms_page_id": listing["id"],
        "product_cms_page_id": detail["id"],
        "admin_worker_enabled": worker_enabled,
    }


def _exactly_named_cms(client: ShopwareClient, name: str, page_type: str) -> dict[str, Any]:
    rows = _rows(
        client.search(
            "cms-page",
            {
                "limit": 5,
                "filter": [
                    {"type": "equals", "field": "name", "value": name},
                    {"type": "equals", "field": "type", "value": page_type},
                ],
            },
        )
    )
    if len(rows) != 1:
        raise SystemExit(f"Expected one CMS page {name!r} ({page_type}), found {len(rows)}.")
    return rows[0]


def build_operations(
    catalog: dict[str, Any],
    shop: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    manufacturers = [
        {
            "id": entity_id("manufacturer", item["name"]),
            "name": item["name"],
            "description": item["profile"],
        }
        for item in catalog["manufacturers"]
    ]
    groups = []
    options = []
    for group in catalog["propertyGroups"]:
        group_id = entity_id("property-group", group["name"])
        groups.append(
            {
                "id": group_id,
                "name": group["name"],
                "displayType": "text",
                "sortingType": "position",
                "filterable": True,
                "visibleOnProductDetailPage": True,
            }
        )
        for position, option in enumerate(group["options"], start=1):
            options.append(
                {
                    "id": entity_id("property-option", group["name"], option),
                    "groupId": group_id,
                    "name": option,
                    "position": position,
                }
            )
    categories = [
        {
            "id": entity_id("category", name),
            "name": name,
            "parentId": shop["navigation_category_id"],
            "active": True,
            "visible": True,
            "type": "page",
            "productAssignmentType": "product",
            "displayNestedProducts": True,
            "cmsPageId": shop["listing_cms_page_id"],
        }
        for name in catalog["categories"]
    ]
    products = [_product_payload(product, shop) for product in catalog["products"]]
    operations: list[tuple[str, dict[str, Any]]] = [
        ("upsert-manufacturers", _upsert("product_manufacturer", manufacturers)),
        ("upsert-property-groups", _upsert("property_group", groups)),
        ("upsert-property-options", _upsert("property_group_option", options)),
        ("upsert-categories", _upsert("category", categories)),
    ]
    for index, start in enumerate(range(0, len(products), PRODUCT_BATCH), start=1):
        batch = products[start : start + PRODUCT_BATCH]
        operations.append((f"upsert-products-{index}", _upsert("product", batch)))
    return operations


def _upsert(entity: str, payload: list[dict[str, Any]]) -> dict[str, Any]:
    return {"entity": entity, "action": "upsert", "payload": payload}


def _product_payload(product: dict[str, Any], shop: dict[str, Any]) -> dict[str, Any]:
    number = product["productNumber"]
    return {
        "id": entity_id("product", number),
        "productNumber": number,
        "name": product["name"],
        "description": product["description"],
        "stock": product["stock"],
        "active": True,
        "isCloseout": False,
        "taxId": shop["tax_id"],
        "manufacturerId": entity_id("manufacturer", product["manufacturer"]),
        "cmsPageId": shop["product_cms_page_id"],
        "price": [
            {
                "currencyId": shop["currency_id"],
                "gross": product["priceGross"],
                "net": product["priceNet"],
                "linked": True,
            }
        ],
        "categories": [{"id": entity_id("category", product["category"])}],
        "properties": [
            {"id": entity_id("property-option", group_name, value)}
            for group_name, value in product["properties"].items()
        ],
        "visibilities": [
            {
                "id": entity_id("visibility", number),
                "salesChannelId": shop["sales_channel_id"],
                "visibility": VISIBILITY_ALL,
            }
        ],
    }


def count_products(client: ShopwareClient, prefix: str) -> int:
    body = client.search(
        "product",
        {
            "limit": 1,
            "total-count-mode": 1,
            "filter": [{"type": "prefix", "field": "productNumber", "value": prefix}],
        },
    )
    total = body.get("total")
    if not isinstance(total, int):
        raise SystemExit("Admin API product count response did not contain total.")
    return total


def find_seed_products(client: ShopwareClient, prefix: str) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    page = 1
    while True:
        body = client.search(
            "product",
            {
                "limit": 100,
                "page": page,
                "total-count-mode": 1,
                "filter": [{"type": "prefix", "field": "productNumber", "value": prefix}],
            },
        )
        rows = _rows(body)
        found.extend(rows)
        if len(rows) < 100:
            return found
        page += 1


def print_dry_run(operations: list[tuple[str, dict[str, Any]]], shop: dict[str, Any]) -> None:
    print("Dry run. No Sync API write.")
    print(f"Currency {shop['currency_id']}")
    print(f"Tax {shop['tax_id']}")
    print(f"Storefront sales channel {shop['sales_channel_id']}")
    print(f"Navigation category {shop['navigation_category_id']}")
    for name, operation in operations:
        print(f"{name}: {operation['action']} {len(operation['payload'])} {operation['entity']}")
    product_ops = [operation for _, operation in operations if operation["entity"] == "product"]
    sample = product_ops[0]["payload"][0]
    print("Sample product payload:")
    print(json.dumps(sample, indent=2, ensure_ascii=False))


def print_index_hint(worker_enabled: bool) -> None:
    if worker_enabled:
        print(
            "The admin worker is enabled, so category trees and the storefront search "
            "index can lag. Open the Administration so the worker runs, or run "
            "`bin/console dal:refresh:index` in the Shopware container if the new "
            "products are missing from the storefront."
        )
        return
    print(
        "If the new products are missing from the storefront, run "
        "`bin/console dal:refresh:index` in the Shopware container."
    )


def import_catalog(client: ShopwareClient, catalog: dict[str, Any], *, dry_run: bool) -> None:
    shop = resolve_shop(client)
    operations = build_operations(catalog, shop)
    if dry_run:
        print_dry_run(operations, shop)
        return
    for name, operation in operations:
        client.sync({name: operation})
        print(f"{name}: upserted {len(operation['payload'])} {operation['entity']}")
    prefix = catalog["productNumberPrefix"]
    total = count_products(client, prefix)
    print(f"Admin API products with prefix {prefix}: {total}")
    expected = len(catalog["products"])
    if total != expected:
        raise SystemExit(f"Expected {expected} products with prefix {prefix}, found {total}.")
    print_index_hint(bool(shop["admin_worker_enabled"]))


def delete_catalog(client: ShopwareClient, prefix: str, *, dry_run: bool) -> None:
    rows = find_seed_products(client, prefix)
    print(f"Products with prefix {prefix}: {len(rows)}")
    if dry_run:
        print("Dry run. No products deleted.")
        for row in rows:
            print(row.get("productNumber", row.get("id")))
        return
    if not rows:
        print("Admin API products deleted: 0")
        return
    for start in range(0, len(rows), PRODUCT_BATCH):
        batch = rows[start : start + PRODUCT_BATCH]
        client.sync(
            {
                "delete-seed-products": {
                    "entity": "product",
                    "action": "delete",
                    "payload": [{"id": row["id"]} for row in batch],
                }
            }
        )
    remaining = count_products(client, prefix)
    print(f"Admin API products deleted: {len(rows)}")
    print(f"Admin API products with prefix {prefix}: {remaining}")
    if remaining != 0:
        raise SystemExit(f"Prefix {prefix} still matches {remaining} products after delete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upsert the coffee seed catalog into Shopware.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve live ids and print operations.",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Delete only products whose product number starts with the seed prefix.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = load_seed(SEED_PATH)
    prefix = validate_seed(catalog)
    env = load_env(ENV_PATH)
    client = ShopwareClient(
        env["SHOPWARE_URL"],
        env["SHOPWARE_ACCESS_KEY_ID"],
        env["SHOPWARE_SECRET_ACCESS_KEY"],
    )
    if args.delete:
        delete_catalog(client, prefix, dry_run=args.dry_run)
        return
    import_catalog(client, catalog, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
