"""JsonSource reads the committed seed catalog."""

from advisor.source import JsonSource, product_id, strip_html


def test_json_source_loads_every_seed_product():
    products = JsonSource().load_products()
    by_number = {product.product_number: product for product in products}
    assert len(products) == 104
    assert len(by_number) == 104
    aroma = by_number["KB-1001"]
    assert aroma.name == "Hearthline Aroma 200"
    assert aroma.manufacturer == "Hearthline"
    assert aroma.category == "Fully automatic machines"
    assert aroma.price_gross == 449.0
    assert aroma.stock == 14
    assert aroma.properties["Water tank"] == "1.5 l"
    assert aroma.properties["Grinder type"] == "conical burr"
    assert aroma.url is None
    assert "<" not in aroma.description
    assert aroma.description.startswith("The Hearthline Aroma 200 is a fully automatic")


def test_product_id_matches_seed_script():
    from scripts.seed_products import entity_id

    assert product_id("KB-1001") == entity_id("product", "KB-1001")


def test_strip_html_removes_tags_and_collapses_whitespace():
    assert strip_html("<p>Hello</p> <b>there</b>") == "Hello there"
    assert strip_html("Plain already") == "Plain already"
