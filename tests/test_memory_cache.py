"""Unit tests for the in-memory LRU cache."""

from time import time

import numpy as np
import pytest

from leangraph_ai.cache import (
    CacheEntry,
    MemoryCache,
)

from leangraph_ai.config import CacheConfig

from leangraph_ai.exceptions import ConfigurationError

from leangraph_ai.vector_store import SearchResult


def make_entry(
    key="key-1",
    scope_key="scope-1",
    expires_at=None,
    text="Artificial intelligence",
):

    now = time()

    return CacheEntry(
        key=key,

        scope_key=scope_key,

        context_key="context-1",

        query="What is AI?",

        results=[
            SearchResult(
                id="doc-001",
                text=text,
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
def cache():

    return MemoryCache(
        CacheConfig(
            memory_cache_max_entries=3,
        )
    )


def test_memory_cache_miss(cache):

    assert cache.get("missing") is None


def test_memory_cache_hit(cache):

    cache.put(make_entry())

    result = cache.get("key-1")

    assert result is not None

    assert result.results[0].id == "doc-001"


def test_memory_cache_count(cache):

    cache.put(make_entry("key-1"))

    cache.put(make_entry("key-2"))

    assert cache.count() == 2


def test_memory_cache_expired_entry(cache):

    cache.put(
        make_entry(
            expires_at=time() - 1
        )
    )

    assert cache.get("key-1") is None

    assert cache.count() == 0


def test_memory_cache_lru_eviction(cache):

    cache.put(make_entry("key-1"))

    cache.put(make_entry("key-2"))

    cache.put(make_entry("key-3"))

    cache.get("key-1")

    cache.put(make_entry("key-4"))

    assert cache.get("key-2") is None

    assert cache.get("key-1") is not None

    assert cache.count() == 3


def test_memory_cache_update(cache):

    cache.put(make_entry())

    cache.put(
        make_entry(
            text="Updated text"
        )
    )

    assert cache.count() == 1

    assert (
        cache.get("key-1").results[0].text
        == "Updated text"
    )


def test_memory_cache_scope_invalidation(cache):

    cache.put(
        make_entry(
            "key-1",
            scope_key="scope-a",
        )
    )

    cache.put(
        make_entry(
            "key-2",
            scope_key="scope-b",
        )
    )

    assert cache.invalidate_scope("scope-a") == 1

    assert cache.get("key-1") is None

    assert cache.get("key-2") is not None


def test_memory_cache_clear(cache):

    cache.put(make_entry())

    cache.clear()

    assert cache.count() == 0

    assert (
        cache.stats()["estimated_payload_bytes"]
        == 0
    )


def test_memory_cache_statistics(cache):

    cache.put(make_entry())

    cache.get("key-1")

    cache.get("missing")

    stats = cache.stats()

    assert stats["hits"] == 1

    assert stats["misses"] == 1

    assert stats["hit_rate"] == pytest.approx(0.5)


def test_memory_cache_byte_limit():

    cache = MemoryCache(
        CacheConfig(
            memory_cache_max_bytes=100,
        )
    )

    accepted = cache.put(
        make_entry(
            text="A" * 1000
        )
    )

    assert accepted is False

    assert cache.count() == 0


def test_memory_cache_byte_based_eviction():

    first = make_entry("key-1")

    entry_size = MemoryCache._estimate_size(first)

    cache = MemoryCache(
        CacheConfig(
            memory_cache_max_entries=100,

            memory_cache_max_bytes=entry_size + 20,
        )
    )

    assert cache.put(first) is True

    assert cache.put(
        make_entry("key-2")
    ) is True

    assert cache.count() == 1

    assert cache.get("key-1") is None

    assert cache.get("key-2") is not None


def test_memory_cache_numpy_payload(cache):

    entry = make_entry()

    entry.query_embedding = np.array(
        [1, 0, 0],
        dtype=np.float32,
    )

    cache.put(entry)

    result = cache.get("key-1")

    assert np.array_equal(
        result.query_embedding,
        entry.query_embedding,
    )


def test_memory_cache_protects_original_entry(cache):

    entry = make_entry()

    cache.put(entry)

    entry.results[0].text = "Modified externally"

    assert (
        cache.get("key-1").results[0].text
        == "Artificial intelligence"
    )


def test_memory_cache_protects_returned_entry(cache):

    cache.put(make_entry())

    result = cache.get("key-1")

    result.results[0].text = "Modified result"

    assert (
        cache.get("key-1").results[0].text
        == "Artificial intelligence"
    )


@pytest.mark.parametrize(
    "settings",
    [
        {"memory_cache_max_entries": 0},
        {"memory_cache_max_bytes": 0},
    ],
)
def test_invalid_memory_cache_configuration(settings):

    with pytest.raises(ConfigurationError):

        MemoryCache(
            CacheConfig(**settings)
        )