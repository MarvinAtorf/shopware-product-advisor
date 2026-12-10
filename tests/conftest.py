"""Skip live model calls unless the run selects the live marker."""

from __future__ import annotations

import pytest


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Leave live tests skipped until someone passes -m live."""
    markexpr = config.getoption("markexpr") or ""
    if "live" in markexpr.split():
        return
    skip = pytest.mark.skip(reason="live test; run pytest -m live to call the model APIs")
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip)
