"""Build and search the local Chroma product index.

The embedding model is Chroma's default local function, the ONNX port of
``all-MiniLM-L6-v2``. It does not call an API. Keep this model fixed for
later experiments: changing it would make retrieval scores incomparable.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from advisor import REPO_ROOT
from advisor.product import Product

# Chroma DefaultEmbeddingFunction delegates to ONNXMiniLM_L6_V2.
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
COLLECTION_NAME = "products"
CHROMA_PATH = REPO_ROOT / ".chroma"
_PROPERTY_KEY = re.compile(r"[^a-z0-9]+")
_FILTER_KEYS = {"max_price", "min_price", "category", "manufacturer", "in_stock", "properties"}


def property_metadata_key(name: str) -> str:
    """Turn a property group name into a scalar metadata key.

    ``Water tank`` becomes ``prop_water_tank``. The option text, such as
    ``1.5 l``, stays the value so later filters can match the catalog.
    """
    slug = _PROPERTY_KEY.sub("_", name.strip().lower()).strip("_")
    if not slug:
        raise ValueError(f"Property name {name!r} has no metadata key.")
    return f"prop_{slug}"


def to_document(product: Product) -> str:
    """Render one product with the fixed document template. Properties are sorted by name."""
    lines = [
        product.name,
        f"Manufacturer: {product.manufacturer}",
        f"Category: {product.category}",
        f"Price: {product.price_gross:.2f} EUR",
    ]
    for name in sorted(product.properties):
        lines.append(f"{name}: {product.properties[name]}")
    lines.append(product.description)
    return "\n".join(lines)


def to_metadata(product: Product) -> dict[str, str | int | float | bool]:
    """Scalar Chroma metadata. Nested values are not allowed."""
    metadata: dict[str, str | int | float | bool] = {
        "product_number": product.product_number,
        "category": product.category,
        "manufacturer": product.manufacturer,
        "price_gross": float(product.price_gross),
        "stock": int(product.stock),
        "in_stock": product.stock > 0,
    }
    for name, value in product.properties.items():
        key = property_metadata_key(name)
        if key in metadata:
            raise ValueError(f"{product.product_number} property key {key} is duplicated.")
        metadata[key] = value
    return metadata


def filters_to_where(filters: dict[str, Any] | None) -> dict[str, Any] | None:
    """Translate search filters into a Chroma ``where`` clause."""
    if not filters:
        return None
    unknown = sorted(set(filters) - _FILTER_KEYS)
    if unknown:
        raise ValueError(f"Unknown filters: {', '.join(unknown)}.")
    clauses: list[dict[str, Any]] = []
    if filters.get("max_price") is not None:
        clauses.append({"price_gross": {"$lte": float(filters["max_price"])}})
    if filters.get("min_price") is not None:
        clauses.append({"price_gross": {"$gte": float(filters["min_price"])}})
    if filters.get("category"):
        clauses.append({"category": str(filters["category"])})
    if filters.get("manufacturer"):
        clauses.append({"manufacturer": str(filters["manufacturer"])})
    if filters.get("in_stock") is not None:
        clauses.append({"in_stock": bool(filters["in_stock"])})
    properties = filters.get("properties") or {}
    if not isinstance(properties, dict):
        raise ValueError("filters['properties'] must be a mapping of group name to value.")
    for name, value in properties.items():
        clauses.append({property_metadata_key(str(name)): str(value)})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


@dataclass(frozen=True)
class SearchHit:
    """One vector-search result."""

    product_id: str
    product_number: str
    distance: float
    metadata: dict[str, Any]


def build_index(products: list[Product], path: Path = CHROMA_PATH) -> int:
    """Replace the products collection with these products. A second run writes the same rows."""
    import chromadb
    from chromadb.errors import NotFoundError
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    ids = [product.id for product in products]
    if len(ids) != len(set(ids)):
        raise ValueError("Product ids are not unique.")
    path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(COLLECTION_NAME)
    except NotFoundError:
        pass
    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )
    if products:
        collection.add(
            ids=ids,
            documents=[to_document(product) for product in products],
            metadatas=[to_metadata(product) for product in products],
        )
    return len(products)


def index_count(path: Path = CHROMA_PATH) -> int:
    """Return stored products, or 0 when the directory or collection is missing."""
    if not path.exists():
        return 0
    import chromadb
    from chromadb.errors import NotFoundError

    client = chromadb.PersistentClient(path=str(path))
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
    except NotFoundError:
        return 0
    return int(collection.count())


def ensure_index(products: list[Product], path: Path = CHROMA_PATH) -> int:
    """Open the persisted collection. Build it only when it is missing or empty."""
    count = index_count(path)
    if count > 0:
        return count
    return build_index(products, path)


def search(
    query: str,
    k: int,
    filters: dict[str, Any] | None = None,
    path: Path = CHROMA_PATH,
) -> list[SearchHit]:
    """Vector search over the products collection, restricted by metadata filters."""
    import chromadb
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    if k < 1:
        raise ValueError("k must be at least 1.")
    client = chromadb.PersistentClient(path=str(path))
    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=DefaultEmbeddingFunction(),
    )
    where = filters_to_where(filters)
    result = collection.query(
        query_texts=[query],
        n_results=k,
        where=where,
    )
    ids = result.get("ids") or [[]]
    metadatas = result.get("metadatas") or [[]]
    distances = result.get("distances") or [[]]
    hits: list[SearchHit] = []
    for index, product_id in enumerate(ids[0]):
        metadata = dict(metadatas[0][index] or {})
        distance = distances[0][index] if index < len(distances[0]) else 0.0
        hits.append(
            SearchHit(
                product_id=str(product_id),
                product_number=str(metadata.get("product_number", "")),
                distance=float(distance),
                metadata=metadata,
            )
        )
    return hits
