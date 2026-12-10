import sqlite3
import warnings

import numpy as np
import pytest

from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.exceptions import ConfigurationError, VectorStoreError
from leangraph_ai.vector_store import ChromaVectorStore, SQLiteVectorStore, VectorRecord


def record(record_id, value, **metadata):
    return VectorRecord(record_id, value, np.array([1, 0, 0], dtype=np.float32), metadata)


def test_supported_filter_operators_and_logical_filters(tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        store.add([record("a", "a", n=1, group="x"), record("b", "b", n=3, group="y")])
        assert [x.id for x in store.search(np.array([1, 0, 0], dtype=np.float32), where={"n": {"$gte": 3}})] == ["b"]
        assert [x.id for x in store.search(np.array([1, 0, 0], dtype=np.float32), where={"group": {"$in": ["y"]}})] == ["b"]
        assert [x.id for x in store.search(np.array([1, 0, 0], dtype=np.float32), where={"$or": [{"n": 1}, {"n": 3}]})] == ["a", "b"]
    finally:
        store.close()


def test_invalid_filter_is_rejected(tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        store.add([record("a", "a", n=1)])
        with pytest.raises(VectorStoreError):
            store.search(np.array([1, 0, 0], dtype=np.float32), where={"n": {"$unknown": 1}})
    finally:
        store.close()


def test_legacy_chroma_state_is_not_overwritten(tmp_path):
    (tmp_path / "chroma.sqlite3").write_bytes(b"legacy")
    with pytest.raises(ConfigurationError, match="legacy Chroma"):
        SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    assert (tmp_path / "chroma.sqlite3").read_bytes() == b"legacy"


def test_malformed_persisted_embedding_fails_closed(tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    store.add([record("a", "a")])
    store.close()
    connection = sqlite3.connect(tmp_path / "vectors.sqlite3")
    connection.execute("UPDATE vectors SET embedding=?", (b"bad",))
    connection.commit()
    connection.close()
    reopened = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        with pytest.raises(VectorStoreError, match="Stored vector state"):
            reopened.search(np.array([1, 0, 0], dtype=np.float32))
        with pytest.raises(VectorStoreError, match="Stored vector state"):
            reopened.get(["a"])
    finally:
        reopened.close()


@pytest.mark.parametrize("embedding", [np.array([np.nan, 0, 0], dtype=np.float32), np.zeros(3, dtype=np.float32)])
def test_invalid_persisted_embedding_fails_closed_in_get(tmp_path, embedding):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    store.add([record("a", "a")]); store.close()
    connection = sqlite3.connect(tmp_path / "vectors.sqlite3")
    connection.execute("UPDATE vectors SET embedding=?", (embedding.tobytes(),)); connection.commit(); connection.close()
    reopened = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        with pytest.raises(VectorStoreError, match="Stored vector state"):
            reopened.get(["a"])
    finally: reopened.close()


@pytest.mark.parametrize("mutator", [
    lambda c: c.execute("UPDATE collections SET metadata=?", ("{",)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ("[]",)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ('{"embedding_model":"other","embedding_dimensions":3,"embedding_revision":"unspecified","distance_metric":"cosine","schema_version":1}',)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ('{"embedding_model":"model","embedding_dimensions":4,"embedding_revision":"unspecified","distance_metric":"cosine","schema_version":1}',)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ('{"embedding_model":"model","embedding_dimensions":3,"embedding_revision":"changed","distance_metric":"cosine","schema_version":1}',)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ('{"embedding_model":"model","embedding_dimensions":3,"embedding_revision":"unspecified","distance_metric":"euclidean","schema_version":1}',)),
    lambda c: c.execute("UPDATE collections SET metadata=?", ('{"embedding_model":"model","embedding_dimensions":3,"embedding_revision":"unspecified","distance_metric":"cosine","schema_version":99}',)),
])
def test_corrupt_collection_metadata_rejected_on_reopen(tmp_path, mutator):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path)); store.close()
    connection = sqlite3.connect(tmp_path / "vectors.sqlite3"); mutator(connection); connection.commit(); connection.close()
    with pytest.raises(VectorStoreError, match="Persisted collection metadata"):
        SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))


def test_write_preserves_original_failure_when_rollback_fails(monkeypatch, tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    original = store._connection
    class FailingConnection:
        def execute(self, sql, *args):
            if sql == "COMMIT": raise sqlite3.OperationalError("original commit failure")
            if sql == "ROLLBACK": raise sqlite3.OperationalError("rollback failure")
            return original.execute(sql, *args)
        def executemany(self, sql, *args): return original.executemany(sql, *args)
        def close(self): return original.close()
    store._connection = FailingConnection()
    try:
        with pytest.raises(VectorStoreError, match="Database write failed: original commit failure") as caught:
            store.add([record("a", "a")])
        assert isinstance(caught.value.__cause__, sqlite3.OperationalError)
        assert "original commit failure" in str(caught.value.__cause__)
    finally: store.close()


def test_search_uses_bounded_fetchmany_and_top_k(monkeypatch, tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        store.add([record(str(i), str(i), n=i) for i in range(300)])
        original = store._connection.execute
        class Cursor:
            def __init__(self, inner): self.inner = inner; self.fetchall_called = False; self.max_batch = 0
            def fetchmany(self, size): self.max_batch = max(self.max_batch, size); return self.inner.fetchmany(size)
            def fetchall(self): self.fetchall_called = True; raise AssertionError("search must not fetchall")
        cursor = Cursor(original("SELECT id,text,embedding,metadata FROM vectors WHERE collection=?", (store.config.collection_name,)))
        monkeypatch.setattr(store, "_rows", lambda: cursor)
        results = store.search(np.array([1, 0, 0], dtype=np.float32), top_k=3)
        assert len(results) == 3
        assert cursor.max_batch == 128
        assert not cursor.fetchall_called
    finally:
        store.close()


def test_public_chroma_name_is_explicit_compatibility_wrapper(tmp_path):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        store = ChromaVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        assert isinstance(store, SQLiteVectorStore)
        assert any("ChromaDB is no longer used" in str(item.message) for item in caught)
    finally:
        store.close()


def test_corrupt_metadata_is_rejected_by_get_and_inspector(tmp_path):
    store = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    store.add([record("a", "a")])
    store.close()
    connection = sqlite3.connect(tmp_path / "vectors.sqlite3")
    connection.execute("UPDATE vectors SET metadata=?", ("[]",))
    connection.commit(); connection.close()
    reopened = SQLiteVectorStore("model", 3, VectorStoreConfig(persist_directory=tmp_path))
    try:
        with pytest.raises(VectorStoreError, match="Stored metadata"):
            reopened.get(["a"])
        with pytest.raises(VectorStoreError, match="Stored metadata"):
            reopened.inspect_vector("a")
    finally:
        reopened.close()
