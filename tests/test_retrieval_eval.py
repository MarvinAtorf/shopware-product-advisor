"""The retrieval scorer stays free unless filter extraction is actually requested."""

from advisor.llm import LLMResult
from advisor.pipeline import ExtractedFilters
from evals.retrieval_eval import load_questions, main


def test_extract_filters_dry_run_sends_nothing(monkeypatch, capsys):
    def fail_build(*args, **kwargs):
        raise AssertionError("index should not be built")

    def fail_client(*args, **kwargs):
        raise AssertionError("model client should not be built")

    monkeypatch.setattr("evals.retrieval_eval.build_index", fail_build)
    monkeypatch.setattr("evals.retrieval_eval.client_for_model", fail_client)
    main(["--extract-filters", "--dry-run", "--model", "claude-haiku-5-5"])
    output = capsys.readouterr().out
    count = len(load_questions())
    assert f"Retrieval questions: {count}" in output
    assert f"Filter-extraction calls: {count}" in output
    assert "Answer calls: 0" in output
    assert "Model: claude-haiku-5-5" in output
    assert "No requests were sent." in output
    assert count == 15


def test_extract_filters_ranks_with_advisor_retrieve(monkeypatch, capsys):
    calls = {"retrieve": 0}

    class _Client:
        model = "claude-haiku-5-5"

    class _Advisor:
        client = _Client()

        def extract(self, messages):
            value = ExtractedFilters(
                category=None,
                max_price=None,
                min_price=None,
                required_properties={},
                product_name="Hearthline Aroma 200",
                needs_clarification=False,
                search_query="Hearthline Aroma 200",
                scope="in_scope",
            )
            return LLMResult(
                value=value,
                model="claude-haiku-5-5",
                input_tokens=1,
                output_tokens=1,
                latency_seconds=0.0,
            )

        def filters_for_search(self, extracted):
            return {}

        def retrieve(self, extracted):
            calls["retrieve"] += 1
            assert extracted.product_name == "Hearthline Aroma 200"
            assert extracted.search_query == "Hearthline Aroma 200"

            class _Hit:
                product_number = "KB-1001"

            return [_Hit()]

    def fail_search(*args, **kwargs):
        raise AssertionError("extract-filters must rank advisor.retrieve(), not search() directly")

    class _Row:
        product_number = "KB-1001"
        name = "Hearthline Aroma 200"

    monkeypatch.setattr("evals.retrieval_eval.build_index", lambda products: 1)
    monkeypatch.setattr("evals.retrieval_eval._products", lambda source: [_Row()])
    monkeypatch.setattr("evals.retrieval_eval._advisor", lambda products, model: _Advisor())
    monkeypatch.setattr("evals.retrieval_eval.search", fail_search)
    main(["--extract-filters", "--model", "claude-haiku-5-5"])
    output = capsys.readouterr().out
    assert calls["retrieve"] == len(load_questions())
    assert "Ranking uses advisor retrieval: name match, then search." in output
    assert "Name matching is not used." not in output
