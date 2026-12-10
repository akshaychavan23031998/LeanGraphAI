"""Embedded Chroma configuration boundary; no exploit payloads or remote calls."""
import numpy as np
import pytest
from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.vector_store import ChromaVectorStore, VectorRecord
from leangraph_ai.vector_store.chroma_store import _embedded_settings


@pytest.mark.parametrize("source", ["environment", "dotenv"])
def test_ambient_settings_are_ignored(monkeypatch, tmp_path, source):
    values = {
        "CHROMA_API_IMPL": "chromadb.api.fastapi.FastAPI",
        "CHROMA_SERVER_HOST": "example.invalid",
        "CHROMA_CLIENT_AUTH_PROVIDER": "unused.placeholder",
        "CHROMA_PRODUCT_TELEMETRY_IMPL": "unused.placeholder",
        "CHROMA_SERVER_AUTHZ_PROVIDER": "unused.placeholder",
        "ALLOW_RESET": "true",
        "ANONYMIZED_TELEMETRY": "true",
    }
    monkeypatch.chdir(tmp_path)
    if source == "environment":
        for key, value in values.items():
            monkeypatch.setenv(key, value)
    else:
        (tmp_path / ".env").write_text("\n".join(f"{k}={v}" for k, v in values.items()), encoding="utf-8")
    settings = _embedded_settings()
    assert settings.chroma_api_impl == "chromadb.api.rust.RustBindingsAPI"
    assert settings.chroma_server_host is None
    assert settings.chroma_client_auth_provider is None
    assert settings.chroma_server_authz_provider is None
    assert settings.chroma_product_telemetry_impl == "chromadb.telemetry.product.posthog.Posthog"
    assert settings.allow_reset is False
    assert settings.anonymized_telemetry is False


def test_embedded_persistence_with_ambient_override(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_API_IMPL", "chromadb.api.fastapi.FastAPI")
    monkeypatch.setenv("CHROMA_SERVER_HOST", "example.invalid")
    monkeypatch.setenv("ALLOW_RESET", "true")
    config = VectorStoreConfig(persist_directory=tmp_path / "db", collection_name="security_test")
    store = ChromaVectorStore("synthetic", 3, config=config)
    try:
        settings = store._client.get_settings()
        assert settings.chroma_api_impl == "chromadb.api.rust.RustBindingsAPI"
        assert settings.is_persistent and not settings.allow_reset
        store.add([VectorRecord(id="one", text="synthetic", embedding=np.array([1, 0, 0], dtype=np.float32), metadata={})])
        assert store.search(np.array([1, 0, 0], dtype=np.float32))[0].id == "one"
    finally:
        store._client.close()
    reopened = ChromaVectorStore("synthetic", 3, config=config)
    try:
        assert reopened.get(["one"])[0].text == "synthetic"
        reopened.delete(["one"])
        assert reopened.count() == 0
    finally:
        reopened._client.close()
