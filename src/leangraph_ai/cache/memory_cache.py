"""Bounded in-memory LRU retrieval cache."""

import json

from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
from threading import RLock
from time import time

from leangraph_ai.config import CacheConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
)

from .schemas import CacheEntry


class MemoryCache:
    """Thread-safe, bounded in-memory exact cache."""

    def __init__(
        self,
        config: CacheConfig | None = None,
    ) -> None:

        self.config = config or CacheConfig()

        if self.config.memory_cache_max_entries < 1:

            raise ConfigurationError(
                "Memory cache capacity must be positive."
            )

        if self.config.memory_cache_max_bytes < 1:

            raise ConfigurationError(
                "Memory cache byte budget must be positive."
            )

        self._entries = OrderedDict()

        self._lock = RLock()

        self._current_bytes = 0

        self._hits = 0

        self._misses = 0

        self._evictions = 0

    @staticmethod
    def _estimate_size(
        entry: CacheEntry,
    ) -> int:
        """Estimate serialized payload size."""

        payload = {
            "key": entry.key,
            "scope_key": entry.scope_key,
            "context_key": entry.context_key,
            "query": entry.query,

            "results": [
                asdict(result)
                for result in entry.results
            ],

            "candidates": [
                asdict(result)
                for result in entry.candidates
            ],

            "created_at": entry.created_at,
            "expires_at": entry.expires_at,
        }

        size = len(
            json.dumps(
                payload,
                ensure_ascii=False,
                allow_nan=False,
            ).encode("utf-8")
        )

        if entry.query_embedding is not None:

            size += entry.query_embedding.nbytes

        if entry.candidate_embeddings is not None:

            size += entry.candidate_embeddings.nbytes

        return size

    def _remove(
        self,
        key: str,
    ) -> bool:

        item = self._entries.pop(
            key,
            None,
        )

        if item is None:
            return False

        _, size = item

        self._current_bytes -= size

        return True

    def get(
        self,
        key: str,
    ) -> CacheEntry | None:

        with self._lock:

            item = self._entries.get(key)

            if item is None:

                self._misses += 1

                return None

            entry, _ = item

            if entry.expires_at <= time():

                self._remove(key)

                self._misses += 1

                return None

            self._entries.move_to_end(key)

            self._hits += 1

            # Prevent caller mutations from corrupting
            # the original cached entry.

            return deepcopy(entry)

    def put(
        self,
        entry: CacheEntry,
    ) -> bool:

        with self._lock:

            self._remove(entry.key)

            if entry.expires_at <= time():

                return False

            size = self._estimate_size(entry)

            if (
                size
                > self.config.memory_cache_max_bytes
            ):

                return False

            self.purge_expired()

            while self._entries and (
                len(self._entries)
                >= self.config.memory_cache_max_entries

                or self._current_bytes + size
                > self.config.memory_cache_max_bytes
            ):

                oldest_key = next(
                    iter(self._entries)
                )

                self._remove(oldest_key)

                self._evictions += 1

            self._entries[entry.key] = (
                deepcopy(entry),
                size,
            )

            self._current_bytes += size

            return True

    def invalidate_scope(
        self,
        scope_key: str,
    ) -> int:

        with self._lock:

            keys = [

                key

                for key, (entry, _) in
                self._entries.items()

                if entry.scope_key == scope_key
            ]

            for key in keys:

                self._remove(key)

            return len(keys)

    def purge_expired(self) -> int:

        with self._lock:

            now = time()

            expired_keys = [

                key

                for key, (entry, _) in
                self._entries.items()

                if entry.expires_at <= now
            ]

            for key in expired_keys:

                self._remove(key)

            return len(expired_keys)

    def clear(self) -> None:

        with self._lock:

            self._entries.clear()

            self._current_bytes = 0

    def count(self) -> int:

        with self._lock:

            self.purge_expired()

            return len(self._entries)

    def stats(self) -> dict:

        with self._lock:

            self.purge_expired()

            requests = (
                self._hits + self._misses
            )

            return {
                "entries": len(self._entries),

                "estimated_payload_bytes": (
                    self._current_bytes
                ),

                "max_entries": (
                    self.config.memory_cache_max_entries
                ),

                "max_bytes": (
                    self.config.memory_cache_max_bytes
                ),

                "hits": self._hits,

                "misses": self._misses,

                "evictions": self._evictions,

                "hit_rate": (
                    self._hits / requests
                    if requests
                    else 0.0
                ),
            }