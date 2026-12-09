"""Build the local Chroma product index from JSON or the Shopware Store API."""

from __future__ import annotations

import argparse

import httpx

from advisor.index import build_index
from advisor.source import JsonSource, ShopwareSource


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the product Chroma index.")
    parser.add_argument("--source", required=True, choices=("json", "shopware"))
    args = parser.parse_args()
    if args.source == "json":
        products = JsonSource().load_products()
    else:
        try:
            products = ShopwareSource.from_env().load_products()
        except httpx.TransportError as exc:
            raise SystemExit(f"Could not reach Shopware: {exc}") from exc
    count = build_index(products)
    print(f"Indexed {count} products from {args.source}.")


if __name__ == "__main__":
    main()
