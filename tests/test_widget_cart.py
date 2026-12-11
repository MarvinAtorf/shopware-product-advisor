"""Cart field builder for the storefront widget. No model calls."""

import shutil
import subprocess
from pathlib import Path

import pytest

_CART_LINE_TEST = (
    Path(__file__).resolve().parents[1]
    / "shopware-plugin"
    / "ProductAdvisorWidget"
    / "src"
    / "Resources"
    / "app"
    / "storefront"
    / "src"
    / "product-advisor-widget"
    / "cart-line.test.js"
)


def test_cart_line_fields_and_no_button_cases() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--experimental-detect-module", "--test", str(_CART_LINE_TEST)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
