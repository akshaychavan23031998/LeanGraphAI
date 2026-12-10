"""SQLite vector-store security and persistence contracts after Chroma removal."""
import numpy as np

from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.vector_store import SQLiteVectorStore, VectorRecord


def test_sqlite_store_has_no_ambient_provider_configuration(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")
    config = VectorStoreConfig(persist_directory=tmp_path / "db", collection_name="security_test")
    store = SQLiteVectorStore("synthetic", 3, config=config)
    try:
        store.add([VectorRecord(id="one", text="synthetic", embedding=np.array([1, 0, 0], dtype=np.float32), metadata={})])
        assert store.search(np.array([1, 0, 0], dtype=np.float32))[0].id == "one"
    finally:
        store.close()
    reopened = SQLiteVectorStore("synthetic", 3, config=config)
    try:
        assert reopened.get(["one"])[0].text == "synthetic"
    finally:
        reopened.close()


def test_sqlite_store_uses_private_database_file(tmp_path):
    store = SQLiteVectorStore("synthetic", 3, VectorStoreConfig(persist_directory=tmp_path / "db"))
    try:
        assert store.database_path.name == "vectors.sqlite3"
        assert store.info().distance_metric == "cosine"
    finally:
        store.close()
