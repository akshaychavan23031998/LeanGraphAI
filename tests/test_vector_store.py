"""Unit and integration tests for vector storage."""

import subprocess
import sys

import numpy as np
import pytest

from leangraph_ai import (
    BaseEmbeddingProvider,
    EmbeddingEngine,
)

from leangraph_ai.config import (
    VectorStoreConfig,
)

from leangraph_ai.exceptions import (
    VectorStoreError,
)

from leangraph_ai.vector_store import (
    ChromaVectorStore,
    Document,
    VectorRecord,
    VectorStoreEngine,
)


def make_record(
    record_id="doc-001",
    text="Artificial intelligence",
    embedding=None,
    metadata=None,
):

    vector = (
        [1, 0, 0]
        if embedding is None
        else embedding
    )

    return VectorRecord(
        id=record_id,
        text=text,

        embedding=np.asarray(
            vector,
            dtype=np.float32,
        ),

        metadata=(
            {"category": "technology"}
            if metadata is None
            else metadata
        ),
    )


@pytest.fixture
def store(tmp_path):

    return ChromaVectorStore(
        embedding_model="test-embedding-model",

        embedding_dimensions=3,

        config=VectorStoreConfig(
            persist_directory=tmp_path / "vector_db",
            collection_name="test_collection",
        ),
    )


def test_empty_collection(store):

    assert store.count() == 0


def test_add_document(store):

    store.add(
        [make_record()]
    )

    assert store.count() == 1


def test_add_multiple_documents(store):

    store.add(
        [
            make_record("doc-001"),
            make_record("doc-002"),
            make_record("doc-003"),
        ]
    )

    assert store.count() == 3


def test_get_document(store):

    store.add(
        [make_record()]
    )

    results = store.get(
        ["doc-001"]
    )

    assert len(results) == 1

    assert results[0].id == "doc-001"

    assert (
        results[0].text
        == "Artificial intelligence"
    )


def test_get_missing_document(store):

    results = store.get(
        ["missing-doc"]
    )

    assert results == []


def test_duplicate_document(store):

    store.add(
        [make_record()]
    )

    with pytest.raises(VectorStoreError):

        store.add(
            [make_record()]
        )


def test_upsert_existing_document(store):

    store.add(
        [make_record()]
    )

    store.upsert(
        [
            make_record(
                text="Updated artificial intelligence"
            )
        ]
    )

    assert store.count() == 1

    results = store.get(
        ["doc-001"]
    )

    assert (
        results[0].text
        == "Updated artificial intelligence"
    )


def test_upsert_new_document(store):

    store.upsert(
        [make_record()]
    )

    assert store.count() == 1


def test_delete_document(store):

    store.add(
        [make_record()]
    )

    store.delete(
        ["doc-001"]
    )

    assert store.count() == 0


def test_delete_missing_document(store):

    store.delete(
        ["missing-doc"]
    )

    assert store.count() == 0


def test_empty_search(store):

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        )
    )

    assert results == []


def test_vector_search(store):

    store.add(
        [
            make_record(
                "doc-001",
                embedding=[1, 0, 0],
            ),

            make_record(
                "doc-002",
                embedding=[0, 1, 0],
            ),

            make_record(
                "doc-003",
                embedding=[-1, 0, 0],
            ),
        ]
    )

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),

        top_k=3,
    )

    assert len(results) == 3

    assert results[0].id == "doc-001"

    assert results[0].similarity == pytest.approx(
        1.0,
        abs=1e-5,
    )

    assert results[-1].id == "doc-003"

    assert results[-1].similarity == pytest.approx(
        -1.0,
        abs=1e-5,
    )


def test_top_k_limit(store):

    store.add(
        [
            make_record("doc-001"),
            make_record("doc-002"),
            make_record("doc-003"),
        ]
    )

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),
        top_k=2,
    )

    assert len(results) == 2


def test_top_k_larger_than_collection(store):

    store.add(
        [make_record()]
    )

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),
        top_k=100,
    )

    assert len(results) == 1


def test_metadata_filter(store):

    store.add(
        [
            make_record(
                "doc-001",

                metadata={
                    "category": "technology"
                },
            ),

            make_record(
                "doc-002",

                metadata={
                    "category": "sports"
                },
            ),
        ]
    )

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),

        where={
            "category": "sports"
        },
    )

    assert len(results) == 1

    assert results[0].id == "doc-002"


def test_metadata_filter_no_matches(store):

    store.add(
        [make_record()]
    )

    results = store.search(
        np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),

        where={
            "category": "unknown"
        },
    )

    assert results == []


def test_invalid_dimensions(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    embedding=[1, 0]
                )
            ]
        )


def test_zero_vector(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    embedding=[0, 0, 0]
                )
            ]
        )


def test_invalid_vector_values(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    embedding=[
                        np.nan,
                        0,
                        1,
                    ]
                )
            ]
        )


def test_empty_document_text(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    text=""
                )
            ]
        )


def test_empty_record_id(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    record_id=""
                )
            ]
        )


def test_invalid_metadata(store):

    with pytest.raises(VectorStoreError):

        store.add(
            [
                make_record(
                    metadata={
                        "invalid": {
                            "nested": "value"
                        }
                    }
                )
            ]
        )


def test_empty_metadata(store):

    store.add(
        [
            make_record(
                metadata={}
            )
        ]
    )

    results = store.get(
        ["doc-001"]
    )

    assert results[0].metadata == {}


def test_invalid_top_k(store):

    with pytest.raises(VectorStoreError):

        store.search(
            np.array(
                [1, 0, 0],
                dtype=np.float32,
            ),
            top_k=0,
        )


def test_collection_info(store):

    info = store.info()

    assert info.name == "test_collection"

    assert info.embedding_dimensions == 3

    assert (
        info.embedding_model
        == "test-embedding-model"
    )

    assert info.distance_metric == "cosine"


def test_model_compatibility(tmp_path):

    config = VectorStoreConfig(
        persist_directory=tmp_path / "compatibility_db",

        collection_name="compatibility_test",
    )

    original = ChromaVectorStore(
        embedding_model="model-a",
        embedding_dimensions=3,
        config=config,
    )

    original.add(
        [make_record()]
    )

    with pytest.raises(VectorStoreError):

        ChromaVectorStore(
            embedding_model="model-b",
            embedding_dimensions=3,
            config=config,
        )


def test_dimension_compatibility(tmp_path):

    config = VectorStoreConfig(
        persist_directory=tmp_path / "dimension_db",

        collection_name="dimension_test",
    )

    ChromaVectorStore(
        embedding_model="model-a",
        embedding_dimensions=3,
        config=config,
    )

    with pytest.raises(VectorStoreError):

        ChromaVectorStore(
            embedding_model="model-a",
            embedding_dimensions=384,
            config=config,
        )


def test_revision_compatibility(tmp_path):

    config = VectorStoreConfig(
        persist_directory=tmp_path / "revision_db",

        collection_name="revision_test",
    )

    ChromaVectorStore(
        embedding_model="model-a",
        embedding_dimensions=3,
        embedding_revision="revision-1",
        config=config,
    )

    with pytest.raises(VectorStoreError):

        ChromaVectorStore(
            embedding_model="model-a",
            embedding_dimensions=3,
            embedding_revision="revision-2",
            config=config,
        )


def test_persistent_storage(tmp_path):

    config = VectorStoreConfig(
        persist_directory=tmp_path / "persistent_db",

        collection_name="persistent_test",
    )

    first_store = ChromaVectorStore(
        embedding_model="test-model",
        embedding_dimensions=3,
        config=config,
    )

    first_store.add(
        [make_record()]
    )

    second_store = ChromaVectorStore(
        embedding_model="test-model",
        embedding_dimensions=3,
        config=config,
    )

    assert second_store.count() == 1

    results = second_store.get(
        ["doc-001"]
    )

    assert results[0].id == "doc-001"


def test_persistence_across_processes(tmp_path):

    db_path = tmp_path / "process_db"

    common_code = f"""
from pathlib import Path
import numpy as np
from leangraph_ai.config import VectorStoreConfig
from leangraph_ai.vector_store import ChromaVectorStore, VectorRecord

store = ChromaVectorStore(
    embedding_model="process-test-model",
    embedding_dimensions=3,
    config=VectorStoreConfig(
        persist_directory=Path({str(db_path)!r}),
        collection_name="process_test",
    ),
)
"""

    write_code = common_code + """
store.add([
    VectorRecord(
        id="persistent-001",
        text="Persistent document",
        embedding=np.array(
            [1, 0, 0],
            dtype=np.float32,
        ),
    )
])
"""

    read_code = common_code + """
assert store.count() == 1

result = store.get(["persistent-001"])

assert result[0].text == "Persistent document"
"""

    subprocess.run(
        [sys.executable, "-c", write_code],
        check=True,
        timeout=120,
    )

    subprocess.run(
        [sys.executable, "-c", read_code],
        check=True,
        timeout=120,
    )


class FakeEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic provider for engine integration tests."""

    @property
    def model_name(self):
        return "fake-vector-model"

    @property
    def dimensions(self):
        return 3

    def load(self):
        pass

    def embed(self, text):

        if "cricket" in text.lower():

            return np.array(
                [0, 1, 0],
                dtype=np.float32,
            )

        return np.array(
            [1, 0, 0],
            dtype=np.float32,
        )

    def embed_batch(self, texts):

        return np.asarray(
            [
                self.embed(text)
                for text in texts
            ],
            dtype=np.float32,
        )

    def unload(self):
        pass


@pytest.fixture
def engine(tmp_path):

    return VectorStoreEngine(
        embedding_engine=EmbeddingEngine(
            provider=FakeEmbeddingProvider()
        ),

        config=VectorStoreConfig(
            persist_directory=tmp_path / "engine_db",
            collection_name="engine_test",
        ),
    )


def test_engine_document_ingestion(engine):

    count = engine.add_documents(
        [
            Document(
                id="doc-001",
                text="Artificial intelligence",
            ),

            Document(
                id="doc-002",
                text="Cricket match",
            ),
        ]
    )

    assert count == 2

    assert engine.count() == 2


def test_engine_semantic_search(engine):

    engine.add_documents(
        [
            Document(
                id="ai-001",
                text="Artificial intelligence",
            ),

            Document(
                id="sport-001",
                text="Cricket match",
            ),
        ]
    )

    results = engine.search(
        "AI Engineering",
        top_k=1,
    )

    assert len(results) == 1

    assert results[0].id == "ai-001"


def test_engine_upsert(engine):

    engine.add_documents(
        [
            Document(
                id="doc-001",
                text="Old text",
            )
        ]
    )

    engine.upsert_documents(
        [
            Document(
                id="doc-001",
                text="Updated text",
            )
        ]
    )

    assert engine.count() == 1

    result = engine.get_documents(
        ["doc-001"]
    )

    assert result[0].text == "Updated text"


def test_engine_delete(engine):

    engine.add_documents(
        [
            Document(
                id="doc-001",
                text="Artificial intelligence",
            )
        ]
    )

    engine.delete_documents(
        ["doc-001"]
    )

    assert engine.count() == 0


def test_engine_invalid_query(engine):

    with pytest.raises(VectorStoreError):

        engine.search("")


def test_engine_duplicate_documents(engine):

    with pytest.raises(VectorStoreError):

        engine.add_documents(
            [
                Document(
                    id="duplicate",
                    text="First document",
                ),

                Document(
                    id="duplicate",
                    text="Second document",
                ),
            ]
        )