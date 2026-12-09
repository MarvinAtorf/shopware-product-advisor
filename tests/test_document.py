"""Fixed document and metadata for one seed product."""

from advisor.index import (
    EMBEDDING_MODEL,
    filters_to_where,
    to_document,
    to_metadata,
)
from advisor.source import JsonSource


def _aroma_200():
    products = JsonSource().load_products()
    return next(product for product in products if product.product_number == "KB-1001")


def test_to_document_hearthline_aroma_200():
    product = _aroma_200()
    expected = "\n".join(
        [
            "Hearthline Aroma 200",
            "Manufacturer: Hearthline",
            "Category: Fully automatic machines",
            "Price: 449.00 EUR",
            "Controls: buttons",
            "Grinder type: conical burr",
            "Housing colour: black",
            "Intended user: beginners",
            "Milk system: manual steam wand",
            "Power: 1450 W",
            "Price range: €300–700",
            "Water tank: 1.5 l",
            product.description,
        ]
    )
    assert to_document(product) == expected
    assert product.description.startswith("The Hearthline Aroma 200 is a fully automatic")


def test_metadata_for_hearthline_aroma_200():
    product = _aroma_200()
    metadata = to_metadata(product)
    assert metadata["product_number"] == "KB-1001"
    assert metadata["category"] == "Fully automatic machines"
    assert metadata["manufacturer"] == "Hearthline"
    assert metadata["price_gross"] == 449.0
    assert metadata["stock"] == 14
    assert metadata["in_stock"] is True
    assert metadata["prop_water_tank"] == "1.5 l"
    assert metadata["prop_grinder_type"] == "conical burr"
    assert metadata["prop_milk_system"] == "manual steam wand"
    assert all(isinstance(value, (str, int, float, bool)) for value in metadata.values())
    assert not any(isinstance(value, dict) for value in metadata.values())


def test_embedding_model_is_chroma_default_minilm():
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    assert ONNXMiniLM_L6_V2.MODEL_NAME == EMBEDDING_MODEL == "all-MiniLM-L6-v2"


def test_filters_combine_price_category_and_property():
    where = filters_to_where(
        {
            "max_price": 500,
            "category": "Grinders",
            "in_stock": True,
            "properties": {"Water tank": "1.5 l"},
        }
    )
    assert where == {
        "$and": [
            {"price_gross": {"$lte": 500.0}},
            {"category": "Grinders"},
            {"in_stock": True},
            {"prop_water_tank": "1.5 l"},
        ]
    }
    assert filters_to_where({"category": "Grinders"}) == {"category": "Grinders"}
    assert filters_to_where(None) is None
    assert filters_to_where({}) is None
