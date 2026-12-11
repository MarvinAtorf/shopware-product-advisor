"""The Streamlit UI renders without errors. No model is loaded."""

import pytest

pytest.importorskip("streamlit", reason="needs uv sync --group images")

from streamlit.testing.v1 import AppTest  # noqa: E402

from advisor import REPO_ROOT  # noqa: E402

APP = str(REPO_ROOT / "tools" / "product_images" / "app.py")


def test_app_renders_product_and_batch_tabs():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Product images"
    assert app.selectbox(key="selected_product").value == "KB-1001"
    assert "Clean studio product photo" in app.text_area(key="KB-1001:prompt").value
    assert any(button.label == "Start batch" for button in app.button)


def test_category_filter_limits_the_product_list():
    app = AppTest.from_file(APP, default_timeout=30)
    app.run()
    app.sidebar.multiselect[0].select("Grinders").run()
    assert not app.exception
    assert app.selectbox(key="selected_product").value == "KB-1063"
