"""Persisted Chroma index is rebuilt only when it is missing or empty."""

from advisor.index import COLLECTION_NAME, ensure_index, index_count


def test_index_count_missing_directory_is_zero(tmp_path):
    missing = tmp_path / "chroma"
    assert index_count(missing) == 0
    assert not missing.exists()


def test_index_count_empty_collection_is_zero(tmp_path):
    import chromadb

    client = chromadb.PersistentClient(path=str(tmp_path))
    client.create_collection(COLLECTION_NAME)
    del client
    assert index_count(tmp_path) == 0


def test_ensure_index_skips_a_populated_collection(monkeypatch, tmp_path):
    monkeypatch.setattr("advisor.index.index_count", lambda path: 4)

    def fail_build(*args, **kwargs):
        raise AssertionError("build_index should not run")

    monkeypatch.setattr("advisor.index.build_index", fail_build)
    assert ensure_index([], tmp_path) == 4


def test_ensure_index_builds_when_empty(monkeypatch, tmp_path):
    monkeypatch.setattr("advisor.index.index_count", lambda path: 0)
    seen: dict = {}

    def fake_build(products, path):
        seen["path"] = path
        seen["products"] = products
        return 2

    monkeypatch.setattr("advisor.index.build_index", fake_build)
    assert ensure_index(["row"], tmp_path) == 2
    assert seen["path"] == tmp_path
    assert seen["products"] == ["row"]
