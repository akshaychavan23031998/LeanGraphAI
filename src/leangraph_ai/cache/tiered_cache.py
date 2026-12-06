"""Tiered memory and persistent retrieval cache."""

from dataclasses import replace
from threading import RLock

from leangraph_ai.config import CacheConfig

from .base import BaseCache

from .exact_cache import SQLiteExactCache

from .memory_cache import MemoryCache

from .schemas import CacheEntry


class TieredCache(BaseCache):
    """L1 memory cache backed by L2 persistent storage."""

    def __init__(
        self,
        config: CacheConfig | None = None,
        persistent_backend: BaseCache | None = None,
    ) -> None:

        self.config = config or CacheConfig()

        self.memory = MemoryCache(
            self.config
        )

        self.persistent = (
            persistent_backend
            if persistent_backend is not None
            else SQLiteExactCache(self.config)
        )

        self._lock = RLock()

        self._l1_hits = 0

        self._l2_hits = 0

        self._misses = 0

    @staticmethod
    def _exact_only(
        entry: CacheEntry,
    ) -> CacheEntry:
        """Store only exact retrieval payloads in L1."""

        return replace(
            entry,

            query_embedding=None,

            candidate_embeddings=None,

            candidates=[],
        )

    def get(
        self,
        key: str,
    ) -> CacheEntry | None:

        with self._lock:

            if self.config.memory_cache_enabled:

                entry = self.memory.get(key)

                if entry is not None:

                    self._l1_hits += 1

                    return entry

            entry = self.persistent.get(key)

            if entry is not None:

                self._l2_hits += 1

                if self.config.memory_cache_enabled:

                    self.memory.put(
                        self._exact_only(entry)
                    )

                return entry

            self._misses += 1

            return None

    def put(
        self,
        entry: CacheEntry,
    ) -> None:

        with self._lock:

            # Persist first. If persistence fails,
            # do not populate the new memory entry.

            self.persistent.put(entry)

            if self.config.memory_cache_enabled:

                self.memory.put(
                    self._exact_only(entry)
                )

    def candidates(
        self,
        context_key: str,
        limit: int,
    ) -> list[CacheEntry]:

        # Semantic candidates remain in persistent
        # storage to avoid duplicating embedding
        # matrices in the memory cache.

        with self._lock:

            return self.persistent.candidates(
                context_key=context_key,

                limit=limit,
            )

    def invalidate_scope(
        self,
        scope_key: str,
    ) -> int:

        with self._lock:

            # Remove memory entries even if the
            # persistent invalidation subsequently fails.

            self.memory.invalidate_scope(
                scope_key
            )

            return self.persistent.invalidate_scope(
                scope_key
            )

    def purge_expired(self) -> int:

        with self._lock:

            self.memory.purge_expired()

            return self.persistent.purge_expired()

    def count(self) -> int:
        """Return active persistent entry count."""

        with self._lock:

            return self.persistent.count()

    def clear_memory(self) -> None:
        """Clear only L1, preserving persistent entries."""

        with self._lock:

            self.memory.clear()

    def stats(self) -> dict:

        with self._lock:

            total = (
                self._l1_hits
                + self._l2_hits
                + self._misses
            )

            return {
                "l1_hits": self._l1_hits,

                "l2_hits": self._l2_hits,

                "misses": self._misses,

                "total_lookups": total,

                "hit_rate": (
                    (self._l1_hits + self._l2_hits)
                    / total
                    if total
                    else 0.0
                ),

                "memory": self.memory.stats(),
            }