"""Integration tests for tiered retrieval caching."""

from dataclasses import replace
from time import time

import numpy as np
import pytest

from leangraph_ai.cache import (
    CacheEntry,
    SQLiteExactCache,
    TieredCache,
)

from leangraph_ai.config import CacheConfig

from leangraph_ai.vector_store import SearchResult


def make_entry(
    key="key-1",
    scope_key="scope-1",
    expires_at=None,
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
def config(tmp_path):

    return CacheConfig(
        database_path=tmp_path / "tiered.sqlite3",

        memory_cache_max_entries=3,
    )


@pytest.fixture
def cache(config):

    return TieredCache(config)


def test_tiered_cache_miss(cache):

    assert cache.get("missing") is None

    assert cache.stats()["misses"] == 1


def test_tiered_l1_hit(cache):

    cache.put(make_entry())

    assert cache.get("key-1") is not None

    stats = cache.stats()

    assert stats["l1_hits"] == 1

    assert stats["l2_hits"] == 0


def test_tiered_l2_hit(cache):

    cache.put(make_entry())

    cache.clear_memory()

    assert cache.get("key-1") is not None

    assert cache.stats()["l2_hits"] == 1


def test_tiered_l2_promotion(cache):

    cache.put(make_entry())

    cache.clear_memory()

    cache.get("key-1")

    cache.get("key-1")

    stats = cache.stats()

    assert stats["l2_hits"] == 1

    assert stats["l1_hits"] == 1


def test_tiered_persistent_storage(config):

    first = TieredCache(config)

    first.put(make_entry())

    second = TieredCache(config)

    assert second.memory.count() == 0

    assert second.get("key-1") is not None

    assert second.stats()["l2_hits"] == 1


def test_tiered_scope_invalidation(cache):

    cache.put(make_entry())

    cache.invalidate_scope("scope-1")

    assert cache.memory.count() == 0

    assert cache.persistent.count() == 0

    assert cache.get("key-1") is None


def test_tiered_scope_isolation(cache):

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

    cache.invalidate_scope("scope-a")

    assert cache.get("key-1") is None

    assert cache.get("key-2") is not None


def test_tiered_expired_entry(cache):

    cache.put(
        make_entry(
            expires_at=time() - 1
        )
    )

    assert cache.get("key-1") is None

    assert cache.count() == 0


def test_tiered_memory_eviction_preserves_disk(cache):

    for index in range(4):

        cache.put(
            make_entry(f"key-{index}")
        )

    assert cache.memory.count() == 3

    assert cache.persistent.count() == 4

    assert cache.get("key-0") is not None

    assert cache.stats()["l2_hits"] == 1


def test_tiered_disabled_memory(config):

    cache = TieredCache(
        replace(
            config,
            memory_cache_enabled=False,
        )
    )

    cache.put(make_entry())

    assert cache.memory.count() == 0

    cache.get("key-1")

    cache.get("key-1")

    assert cache.stats()["l1_hits"] == 0

    assert cache.stats()["l2_hits"] == 2


def test_tiered_semantic_candidates(cache):

    entry = make_entry()

    entry.query_embedding = np.array(
        [1, 0, 0],
        dtype=np.float32,
    )

    entry.candidate_embeddings = np.array(
        [[1, 0, 0]],
        dtype=np.float32,
    )

    entry.candidates = entry.results.copy()

    cache.put(entry)

    # L1 stores exact payloads only.

    memory_entry = cache.memory.get("key-1")

    assert memory_entry.query_embedding is None

    assert memory_entry.candidate_embeddings is None

    # Semantic candidates are retained on disk.

    candidates = cache.candidates(
        context_key="context-1",

        limit=10,
    )

    assert len(candidates) == 1

    assert candidates[0].candidate_embeddings.shape == (
        1,
        3,
    )


def test_tiered_l1_does_not_access_disk(
    cache,
    monkeypatch,
):

    cache.put(make_entry())

    def unexpected_disk_access(key):

        pytest.fail(
            "L1 cache hit accessed persistent storage."
        )

    monkeypatch.setattr(
        cache.persistent,

        "get",

        unexpected_disk_access,
    )

    assert cache.get("key-1") is not None


def test_sqlite_cache_read_does_not_update_access_time(
    config,
):

    backend = SQLiteExactCache(config)

    backend.put(make_entry())

    with backend._connection() as connection:

        before = connection.execute(
            """
            SELECT last_accessed
            FROM retrieval_cache
            WHERE cache_key = ?
            """,
            ("key-1",),
        ).fetchone()[0]

    backend.get("key-1")

    with backend._connection() as connection:

        after = connection.execute(
            """
            SELECT last_accessed
            FROM retrieval_cache
            WHERE cache_key = ?
            """,
            ("key-1",),
        ).fetchone()[0]

    assert before == after


def test_sqlite_wal_mode(config):

    backend = SQLiteExactCache(config)

    with backend._connection() as connection:

        mode = connection.execute(
            "PRAGMA journal_mode"
        ).fetchone()[0]

    assert mode.lower() == "wal"


def test_tiered_updated_entry(cache):

    entry = make_entry()

    cache.put(entry)

    updated = make_entry()

    updated.results[0].text = "Updated document"

    cache.put(updated)

    assert (
        cache.get("key-1").results[0].text
        == "Updated document"
    )

    cache.clear_memory()

    assert (
        cache.get("key-1").results[0].text
        == "Updated document"
    )


def test_tiered_clear_memory_preserves_persistence(cache):

    cache.put(make_entry())

    cache.clear_memory()

    assert cache.memory.count() == 0

    assert cache.count() == 1