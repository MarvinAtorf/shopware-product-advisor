"""Catalog product shared by the JSON file and the Shopware Store API."""

from pydantic import BaseModel


class Product(BaseModel):
    """One storefront product, with a plain-text description and a flat property map."""

    id: str
    product_number: str
    name: str
    manufacturer: str
    category: str
    price_gross: float
    stock: int
    properties: dict[str, str]
    description: str
    url: str | None = None
    image_url: str | None = None
