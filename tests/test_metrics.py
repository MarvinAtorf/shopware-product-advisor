"""Hand-calculated Hit Rate and MRR."""

import pytest

from evals.metrics import hit_rate_at_k, mrr

# B is first relevant at rank 2, the second question misses, A is relevant at rank 1.
RANKINGS = [
    ["A", "B", "C"],
    ["A", "B"],
    ["A", "B", "C"],
]
RELEVANT = [
    {"B"},
    {"C"},
    {"A", "C"},
]


def test_hit_rate_at_2_is_two_thirds():
    assert hit_rate_at_k(RANKINGS, RELEVANT, k=2) == pytest.approx(2 / 3)


def test_hit_rate_at_1_is_one_third():
    assert hit_rate_at_k(RANKINGS, RELEVANT, k=1) == pytest.approx(1 / 3)


def test_mrr_is_one_half():
    # (1/2 + 0 + 1) / 3 = 0.5
    assert mrr(RANKINGS, RELEVANT) == pytest.approx(0.5)
