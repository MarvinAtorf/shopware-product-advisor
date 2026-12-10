"""The retrieval scorer stays free unless filter extraction is actually requested."""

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
