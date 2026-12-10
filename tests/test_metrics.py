"""Hand-calculated Hit Rate and MRR."""

import pytest

from advisor.pipeline import leaked_tool_markup
from evals.metrics import hit_rate_at_k, malformed_output_count, malformed_output_rate, mrr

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


# The live answer ended with this tool field. recommendations was empty.
LEAKED_ANSWER = '</answer>\n<parameter name="recommendations">[...]'


def test_malformed_outputs_count_the_leaked_answer():
    flags = [
        leaked_tool_markup("A plain answer."),
        leaked_tool_markup(LEAKED_ANSWER),
        False,
    ]
    assert flags == [False, True, False]
    assert malformed_output_count(flags) == 1
    assert malformed_output_rate(flags) == pytest.approx(1 / 3)


def test_malformed_output_count_rejects_an_empty_list():
    with pytest.raises(ValueError, match="malformed"):
        malformed_output_count([])
