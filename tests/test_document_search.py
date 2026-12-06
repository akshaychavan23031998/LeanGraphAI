"""Integration tests for indexed document retrieval."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from leangraph_ai import (
    BaseEmbeddingProvider,
    EmbeddingEngine,
)

from leangraph_ai.config import (
    CacheConfig,
    IndexConfig,
    VectorStoreConfig,
)

from leangraph_ai.documents import (
    DocumentChunk,
    DocumentRecord,
    ProcessingResult,
)

from leangraph_ai.exceptions import RetrievalError

from leangraph_ai.indexing import IndexEngine

from leangraph_ai.retrieval.citations import (
    build_evidence,
)

from leangraph_ai.retrieval.document_search import (
    DocumentSearch,
)

from leangraph_ai.vector_store import (
    SearchResult,
    VectorStoreEngine,
)


class FakeEmbeddingProvider(BaseEmbeddingProvider):

    @property
    def model_name(self):
        return "fake-model"

    @property
    def dimensions(self):
        return 3

    def load(self):
        pass

    def unload(self):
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

        return np.stack([
            self.embed(text)
            for text in texts
        ])


class FakeDocumentEngine:

    def __init__(self):

        self.config = SimpleNamespace(
            tokenizer_model="fake-model"
        )

        self.documents = {}

    def put(
        self,
        filename,
        text,
        version=1,
    ):

        self.documents[filename] = (
            text,
            version,
        )

    def process(
        self,
        path,
        force_reprocess=False,
    ):

        filename = Path(path).name

        text, version = self.documents[filename]

        content_hash = f"{filename}-{version}"

        record = DocumentRecord(
            document_id=filename,
            source_path=str(path),
            filename=filename,
            content_hash=content_hash,
            processing_signature="test-signature",
            version=version,
            page_count=1,
            chunk_count=1,
            file_size_bytes=len(text),
            created_at=0,
            updated_at=0,
        )

        chunk = DocumentChunk(
            id=f"{filename}-{version}-chunk",
            document_id=filename,
            document_version=version,
            content_hash=content_hash,
            filename=filename,
            page_number=1,
            chunk_index=0,
            start_char=0,
            end_char=len(text),
            token_count=len(text.split()),
            text=text,
        )

        return ProcessingResult(
            record=record,
            chunks=[chunk],
            status="created",
            corpus_version=version,
            execution_time_ms=0,
        )


@pytest.fixture
def system(tmp_path):

    documents = FakeDocumentEngine()

    documents.put(
        "ai.pdf",
        "Artificial intelligence",
    )

    documents.put(
        "ml.pdf",
        "Machine learning",
    )

    documents.put(
        "sports.pdf",
        "Cricket match",
    )

    vectors = VectorStoreEngine(
        embedding_engine=EmbeddingEngine(
            provider=FakeEmbeddingProvider()
        ),

        config=VectorStoreConfig(
            persist_directory=tmp_path / "vectors",
            collection_name="leangraph_pdf_documents",
        ),
    )

    index = IndexEngine(
        document_engine=documents,
        vector_engine=vectors,

        config=IndexConfig(
            registry_path=tmp_path / "index.sqlite3",
        ),
    )

    search = DocumentSearch(
        index_engine=index,

        cache_config=CacheConfig(
            database_path=tmp_path / "cache.sqlite3",
        ),
    )

    return documents, vectors, index, search


def test_first_index(system):

    _, vectors, index, _ = system

    response = index.index(Path("ai.pdf"))

    assert response.status == "indexed"

    assert response.indexed_chunks == 1

    assert index.snapshot().chunk_count == 1

    assert vectors.count() == 1


def test_unchanged_index_skips_embeddings(system):

    _, _, index, _ = system

    index.index(Path("ai.pdf"))

    response = index.index(Path("ai.pdf"))

    assert response.status == "unchanged"

    assert response.embedding_calls == 0

    assert response.corpus_version == 1


def test_multi_document_search(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    index.index(Path("ml.pdf"))

    response = search.search("AI")

    assert response.document_count == 2

    assert len(response.evidence) == 2


def test_citation_provenance(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    response = search.search("AI")

    citation = response.evidence[0].citation

    assert citation.filename == "ai.pdf"

    assert citation.page_number == 1

    assert citation.document_version == 1

    assert citation.citation_id == "S1"


def test_document_filter(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    index.index(Path("ml.pdf"))

    response = search.search(
        "AI",
        document_ids=["ai.pdf"],
    )

    assert response.document_count == 1

    assert response.evidence[0].citation.filename == "ai.pdf"


def test_empty_document_filter(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    response = search.search(
        "AI",
        document_ids=[],
    )

    assert response.evidence == []


def test_empty_corpus(system):

    _, _, _, search = system

    response = search.search("AI")

    assert response.evidence == []

    assert response.metrics.embedding_calls == 0


def test_relevance_filter(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    index.index(Path("sports.pdf"))

    response = search.search("AI")

    assert response.document_count == 1

    assert response.evidence[0].citation.filename == "ai.pdf"


def test_exact_cache_hit(system):

    _, _, index, search = system

    index.index(Path("ai.pdf"))

    search.search("AI")

    response = search.search("AI")

    assert response.source == "exact_cache"

    assert response.metrics.embedding_calls == 0

    assert response.metrics.vector_store_queries == 0


def test_update_invalidates_old_cache(system):

    documents, vectors, index, search = system

    index.index(Path("ai.pdf"))

    original = search.search("AI")

    documents.put(
        "ai.pdf",
        "Updated artificial intelligence",
        version=2,
    )

    index.index(Path("ai.pdf"))

    updated = search.search("AI")

    assert updated.source == "vector_store"

    assert updated.corpus_version > original.corpus_version

    assert updated.evidence[0].text == (
        "Updated artificial intelligence"
    )

    assert updated.evidence[0].citation.document_version == 2

    assert vectors.count() == 1


def test_delete_invalidates_cache(system):

    _, vectors, index, search = system

    index.index(Path("ai.pdf"))

    index.index(Path("ml.pdf"))

    search.search("AI")

    index.delete_document("ai.pdf")

    response = search.search("AI")

    assert response.source == "vector_store"

    assert response.document_count == 1

    assert response.evidence[0].citation.filename == "ml.pdf"

    assert vectors.count() == 1


def test_missing_citation_metadata():

    result = SearchResult(
        id="record-1",
        text="AI",
        similarity=0.9,
        distance=0.1,
        metadata={},
    )

    with pytest.raises(RetrievalError):

        build_evidence([result])


def test_failed_update_keeps_published_version(
    system,
    monkeypatch,
):

    documents, vectors, index, search = system

    index.index(Path("ai.pdf"))

    documents.put(
        "ai.pdf",
        "Updated artificial intelligence",
        version=2,
    )

    original_add = vectors.add_documents

    def failed_write(batch):

        original_add(batch)

        raise RuntimeError(
            "Simulated indexing failure"
        )

    monkeypatch.setattr(
        vectors,
        "add_documents",
        failed_write,
    )

    with pytest.raises(RuntimeError):

        index.index(Path("ai.pdf"))

    assert index.snapshot().corpus_version == 1

    response = search.search("AI")

    assert response.evidence[0].citation.document_version == 1

    assert vectors.count() == 1


def test_failed_first_index_not_searchable(
    system,
    monkeypatch,
):

    _, vectors, index, search = system

    def fail(batch):

        raise RuntimeError("Embedding failure")

    monkeypatch.setattr(
        vectors,
        "add_documents",
        fail,
    )

    with pytest.raises(RuntimeError):

        index.index(Path("ai.pdf"))

    assert index.snapshot().corpus_version == 0

    assert search.search("AI").evidence == []


def test_forced_reindex(system):

    _, vectors, index, _ = system

    index.index(Path("ai.pdf"))

    response = index.index(
        Path("ai.pdf"),
        force=True,
    )

    assert response.status == "updated"

    assert response.corpus_version == 2

    assert vectors.count() == 1


def test_staged_vectors_are_excluded(system):

    _, vectors, index, search = system

    index.index(Path("ai.pdf"))

    from leangraph_ai.vector_store import Document

    vectors.add_documents([
        Document(
            id="unpublished-vector",
            text="Artificial intelligence unpublished",
            metadata={
                "index_batch_id": "unpublished-batch"
            },
        )
    ])

    response = search.search("AI")

    assert len(response.evidence) == 1

    assert response.evidence[0].text == (
        "Artificial intelligence"
    )