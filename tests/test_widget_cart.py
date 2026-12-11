"""Storefront widget JS helpers: cart fields and offcanvas state. No model calls."""

import shutil
import subprocess
from pathlib import Path

import pytest

_WIDGET_DIR = (
    Path(__file__).resolve().parents[1]
    / "shopware-plugin"
    / "ProductAdvisorWidget"
    / "src"
    / "Resources"
    / "app"
    / "storefront"
    / "src"
    / "product-advisor-widget"
)
_JS_TESTS = [_WIDGET_DIR / "cart-line.test.js", _WIDGET_DIR / "offcanvas.test.js"]


def test_widget_js_helpers() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, "--experimental-detect-module", "--test", *map(str, _JS_TESTS)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
