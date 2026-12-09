"""Print, or write, expected_any for budget rows from the seed catalog."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "data" / "seed_products.json"
CANDIDATES = ROOT / "evals" / "candidates.jsonl"


def matches(product: dict[str, Any], filters: dict[str, Any]) -> bool:
    """True when the product meets category, price, and property filters."""
    if filters.get("category") and product["category"] != filters["category"]:
        return False
    max_price = filters.get("max_price")
    if max_price is not None and product["priceGross"] > max_price:
        return False
    min_price = filters.get("min_price")
    if min_price is not None and product["priceGross"] < min_price:
        return False
    for name, value in (filters.get("properties") or {}).items():
        if product["properties"].get(name) != value:
            return False
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Fill budget expected_any from the seed file.")
    parser.add_argument(
        "--write",
        action="store_true",
        help="Write expected_any back to the candidate file.",
    )
    args = parser.parse_args()
    products = json.loads(SEED.read_text(encoding="utf-8"))["products"]
    rows = [
        json.loads(line)
        for line in CANDIDATES.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    names = {product["productNumber"]: product["name"] for product in products}
    for row in rows:
        if row.get("type") != "budget":
            continue
        found = [
            product["productNumber"]
            for product in products
            if matches(product, row["filters"])
        ]
        row["expected_any"] = found
        print(row["id"])
        for number in found:
            print(f"  {number}  {names[number]}")
    if args.write:
        text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n"
        CANDIDATES.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
