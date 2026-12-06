"""Unit and integration tests for retrieval caching."""

from dataclasses import replace
from time import time
from types import SimpleNamespace

import numpy as np
import pytest

from leangraph_ai.cache import (
    CacheEngine,
    CacheEntry,
    CacheScope,
    SQLiteExactCache,
    build_context_key,
    build_exact_key,
    build_scope_key,
)

from leangraph_ai.config import CacheConfig

from leangraph_ai.exceptions import CacheCompatibilityError

from leangraph_ai.retrieval import (
    SearchRequest,
    SemanticSearch,
)

from leangraph_ai.vector_store import SearchResult


def make_scope():

    return CacheScope(
        collection_name="test_collection",

        corpus_version="v1",

        embedding_model="fake-model",

        embedding_revision="revision-1",

        embedding_dimensions=3,

        namespace="test-database",

        principal_id="test-user",
    )


def make_entry(
    key="test-key",
    expires_at=None,
    scope_key="test-scope",
):

    now = time()

    return CacheEntry(
        key=key,

        scope_key=scope_key,

        context_key="test-context",

        query="What is AI?",

        results=[
            SearchResult(
                id="doc-001",

                text="Artificial intelligence",

                distance=0.1,

                similarity=0.9,
            )
        ],

        candidates=[],

        query_embedding=None,

        candidate_embeddings=None,

        created_at=now,

        expires_at=(
            expires_at

            if expires_at is not None

            else now + 3600
        ),
    )


@pytest.fixture
def backend(tmp_path):

    return SQLiteExactCache(
        config=CacheConfig(
            database_path=(
                tmp_path / "cache.sqlite3"
            ),
        )
    )


def test_exact_cache_miss(backend):

    assert backend.get("missing") is None


def test_exact_cache_hit(backend):

    backend.put(
        make_entry()
    )

    entry = backend.get("test-key")

    assert entry is not None

    assert entry.results[0].id == "doc-001"


def test_cache_count(backend):

    backend.put(
        make_entry("key-1")
    )

    backend.put(
        make_entry("key-2")
    )

    assert backend.count() == 2


def test_expired_entry(backend):

    backend.put(
        make_entry(
            expires_at=time() - 10
        )
    )

    assert backend.get("test-key") is None

    assert backend.count() == 0


def test_purge_expired(backend):

    backend.put(
        make_entry(
            expires_at=time() - 10
        )
    )

    backend.purge_expired()

    assert backend.count() == 0


def test_scope_invalidation(backend):

    backend.put(
        make_entry("key-1", scope_key="scope-a")
    )

    backend.put(
        make_entry("key-2", scope_key="scope-b")
    )

    deleted = backend.invalidate_scope("scope-a")

    assert deleted == 1

    assert backend.get("key-1") is None

    assert backend.get("key-2") is not None


def test_cache_persistence(tmp_path):

    config = CacheConfig(
        database_path=tmp_path / "persistent.sqlite3"
    )

    first = SQLiteExactCache(config)

    first.put(make_entry())

    second = SQLiteExactCache(config)

    assert second.get("test-key") is not None


def test_cache_capacity(tmp_path):

    backend = SQLiteExactCache(
        CacheConfig(
            database_path=tmp_path / "bounded.sqlite3",

            max_entries=2,
        )
    )

    backend.put(make_entry("key-1"))

    backend.put(make_entry("key-2"))

    backend.put(make_entry("key-3"))

    assert backend.count() == 2

    assert backend.get("key-1") is None


def test_exact_key_is_deterministic():

    assert (
        build_exact_key("context", "What is AI?")

        == build_exact_key("context", "What is AI?")
    )


def test_different_queries_have_different_keys():

    assert (
        build_exact_key("context", "What is AI?")

        != build_exact_key("context", "What is SQL?")
    )


def test_query_case_is_preserved():

    assert (
        build_exact_key("context", "US")

        != build_exact_key("context", "us")
    )


@pytest.mark.parametrize(
    "changed_field, new_value",
    [
        ("corpus_version", "v2"),
        ("collection_name", "other_collection"),
        ("embedding_model", "other-model"),
        ("embedding_revision", "revision-2"),
        ("embedding_dimensions", 384),
        ("principal_id", "other-user"),
        ("namespace", "other-database"),
    ],
)
def test_scope_isolation(changed_field, new_value):

    original = make_scope()

    modified = replace(
        original,

        **{
            changed_field: new_value
        },
    )

    assert (
        build_scope_key(original)

        != build_scope_key(modified)
    )


def test_top_k_isolation():

    scope = make_scope()

    first = build_context_key(
        scope,

        SearchRequest(query="AI", top_k=1),

        {},
    )

    second = build_context_key(
        scope,

        SearchRequest(query="AI", top_k=5),

        {},
    )

    assert first != second


def test_metadata_filter_isolation():

    scope = make_scope()

    first = build_context_key(
        scope,

        SearchRequest(
            query="AI",

            where={
                "category": "technology"
            },
        ),

        {},
    )

    second = build_context_key(
        scope,

        SearchRequest(
            query="AI",

            where={
                "category": "sports"
            },
        ),

        {},
    )

    assert first != second


def test_threshold_isolation():

    scope = make_scope()

    first = build_context_key(
        scope,

        SearchRequest(
            query="AI",

            min_similarity=0.25,
        ),

        {},
    )

    second = build_context_key(
        scope,

        SearchRequest(
            query="AI",

            min_similarity=0.9,
        ),

        {},
    )

    assert first != second


class FakeVectorEngine:
    """Deterministic search engine for cache testing."""

    embedding_revision = "revision-1"

    def __init__(self):

        self.embedding_calls = 0

        self.vector_queries = 0

        self.embedding_engine = self

        self.store = self

    def count(self):

        return 2

    def info(self):

        return SimpleNamespace(
            name="test_collection",

            embedding_model="fake-model",

            embedding_dimensions=3,
        )

    @staticmethod
    def vector_for(text):

        if "cricket" in text.lower():

            return np.array(
                [0, 1, 0],

                dtype=np.float32,
            )

        return np.array(
            [1, 0, 0],

            dtype=np.float32,
        )

    def embed(self, text):

        self.embedding_calls += 1

        return SimpleNamespace(
            vector=self.vector_for(text)
        )

    def embed_batch(self, texts):

        self.embedding_calls += 1

        return SimpleNamespace(
            vectors=np.stack(
                [
                    self.vector_for(text)

                    for text in texts
                ]
            )
        )

    def search(
        self,
        query_embedding,
        top_k,
        where=None,
    ):

        self.vector_queries += 1

        documents = [
            ("ai-001", "Artificial intelligence"),
            ("sport-001", "Cricket match"),
        ]

        results = []

        for record_id, text in documents:

            similarity = float(
                np.dot(
                    query_embedding,

                    self.vector_for(text),
                )
            )

            results.append(
                SearchResult(
                    id=record_id,

                    text=text,

                    distance=1 - similarity,

                    similarity=similarity,
                )
            )

        results.sort(
            key=lambda result: (
                -result.similarity,

                result.id,
            )
        )

        return results[:top_k]


@pytest.fixture
def fake_engine():

    return FakeVectorEngine()


@pytest.fixture
def cache(tmp_path, fake_engine):

    return CacheEngine(
        search_service=SemanticSearch(
            fake_engine
        ),

        scope=make_scope(),

        config=CacheConfig(
            database_path=tmp_path / "engine.sqlite3",

            semantic_cache_enabled=True,

            semantic_similarity_threshold=0.97,
        ),
    )


def test_first_request_uses_vector_store(
    cache,
    fake_engine,
):

    response = cache.search(
        SearchRequest(
            query="What is AI?",

            top_k=1,
        )
    )

    assert response.source == "vector_store"

    assert fake_engine.vector_queries == 1


def test_exact_hit_skips_inference(
    cache,
    fake_engine,
):

    request = SearchRequest(
        query="What is AI?",

        top_k=1,
    )

    cache.search(request)

    previous_calls = fake_engine.embedding_calls

    response = cache.search(request)

    assert response.source == "exact_cache"

    assert response.metrics.embedding_calls == 0

    assert response.metrics.vector_store_queries == 0

    assert fake_engine.embedding_calls == previous_calls

    assert fake_engine.vector_queries == 1


def test_semantic_cache_hit(
    cache,
    fake_engine,
):

    cache.search(
        SearchRequest(
            query="What is AI?",

            top_k=1,

            allow_semantic_cache=True,
        )
    )

    response = cache.search(
        SearchRequest(
            query="Explain artificial intelligence",

            top_k=1,

            allow_semantic_cache=True,
        )
    )

    assert response.source == "semantic_cache"

    assert response.approximate is True

    assert response.metrics.embedding_calls == 1

    assert response.metrics.vector_store_queries == 0

    assert response.results[0].id == "ai-001"

    assert fake_engine.vector_queries == 1


def test_semantic_cache_rejects_dissimilar_query(
    cache,
    fake_engine,
):

    cache.search(
        SearchRequest(
            query="What is AI?",

            top_k=1,

            allow_semantic_cache=True,
        )
    )

    response = cache.search(
        SearchRequest(
            query="Cricket match",

            top_k=1,

            allow_semantic_cache=True,
        )
    )

    assert response.source == "vector_store"

    assert response.results[0].id == "sport-001"

    assert fake_engine.vector_queries == 2


def test_semantic_cache_requires_opt_in(
    cache,
    fake_engine,
):

    cache.search(
        SearchRequest(
            query="What is AI?",

            top_k=1,

            allow_semantic_cache=True,
        )
    )

    response = cache.search(
        SearchRequest(
            query="Explain AI",

            top_k=1,

            allow_semantic_cache=False,
        )
    )

    assert response.source == "vector_store"

    assert fake_engine.vector_queries == 2


def test_invalidation_forces_fresh_retrieval(
    cache,
    fake_engine,
):

    request = SearchRequest(
        query="What is AI?",

        top_k=1,
    )

    cache.search(request)

    assert cache.invalidate() == 1

    response = cache.search(request)

    assert response.source == "vector_store"

    assert fake_engine.vector_queries == 2


def test_corpus_version_prevents_stale_hit(
    cache,
    fake_engine,
):

    request = SearchRequest(
        query="What is AI?",

        top_k=1,
    )

    cache.search(request)

    new_cache = CacheEngine(
        search_service=cache.search_service,

        scope=replace(
            make_scope(),

            corpus_version="v2",
        ),

        config=cache.config,

        backend=cache.backend,
    )

    response = new_cache.search(request)

    assert response.source == "vector_store"

    assert fake_engine.vector_queries == 2


def test_incompatible_scope_is_rejected(
    cache,
):

    with pytest.raises(CacheCompatibilityError):

        CacheEngine(
            search_service=cache.search_service,

            scope=replace(
                make_scope(),

                embedding_model="wrong-model",
            ),

            config=cache.config,
        )


def test_disabled_cache(
    cache,
    fake_engine,
):

    disabled = CacheEngine(
        search_service=cache.search_service,

        scope=make_scope(),

        config=replace(
            cache.config,

            enabled=False,
        ),

        backend=cache.backend,
    )

    request = SearchRequest(
        query="What is AI?",

        top_k=1,
    )

    disabled.search(request)

    disabled.search(request)

    assert fake_engine.vector_queries == 2


def test_no_results_can_be_cached(cache):

    request = SearchRequest(
        query="What is AI?",

        top_k=1,

        min_similarity=1.0,
    )

    # Only the orthogonal document is below threshold.
    # Use a fake retrieval response with no candidates.

    original = (
        cache.search_service.retrieve_candidates
    )

    cache.search_service.retrieve_candidates = (
        lambda request, query_embedding: []
    )

    try:

        first = cache.search(request)

        second = cache.search(request)

        assert first.results == []

        assert second.results == []

        assert second.source == "exact_cache"

    finally:

        cache.search_service.retrieve_candidates = original