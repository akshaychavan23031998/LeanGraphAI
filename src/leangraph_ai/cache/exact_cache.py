"""SQLite-backed persistent retrieval cache."""

import json
import sqlite3

from contextlib import contextmanager
from dataclasses import asdict
from time import time

import numpy as np

from leangraph_ai.config import CacheConfig

from leangraph_ai.exceptions import (
    CacheError,
    ConfigurationError,
)

from leangraph_ai.vector_store import SearchResult

from .base import BaseCache
from .schemas import CacheEntry


class SQLiteExactCache(BaseCache):
    """Persistent SQLite cache with TTL and write-recency eviction."""

    def __init__(
        self,
        config: CacheConfig | None = None,
    ) -> None:

        self.config = config or CacheConfig()

        if self.config.max_entries < 1:
            raise ConfigurationError(
                "Cache capacity must be positive."
            )

        if self.config.ttl_seconds < 1:
            raise ConfigurationError(
                "Cache TTL must be positive."
            )

        self.config.database_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    @contextmanager
    def _connection(self):
        """Create and safely close a SQLite connection."""

        connection = None

        try:

            connection = sqlite3.connect(
                str(self.config.database_path),
                timeout=5,
            )

            connection.row_factory = sqlite3.Row

            with connection:
                yield connection

        except sqlite3.Error as exc:

            raise CacheError(
                f"SQLite cache operation failed: {exc}"
            ) from exc

        finally:

            if connection is not None:
                connection.close()

    def _initialize(self):
        """Initialize the database, WAL mode and indexes."""

        with self._connection() as connection:

            journal_mode = connection.execute(
                "PRAGMA journal_mode=WAL"
            ).fetchone()[0]

            if journal_mode.lower() != "wal":

                raise CacheError(
                    "Failed to enable SQLite WAL mode."
                )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_cache (
                    cache_key TEXT PRIMARY KEY,
                    scope_key TEXT NOT NULL,
                    context_key TEXT NOT NULL,
                    query TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    query_embedding BLOB,
                    candidate_embeddings BLOB,
                    dimensions INTEGER,
                    candidate_count INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed REAL NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS cache_context_idx
                ON retrieval_cache(context_key, expires_at)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS cache_scope_idx
                ON retrieval_cache(scope_key)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS cache_expiry_idx
                ON retrieval_cache(expires_at)
                """
            )

    @staticmethod
    def _decode(row) -> CacheEntry:
        """Deserialize a persistent cache record."""

        try:

            payload = json.loads(
                row["payload"]
            )

            query_embedding = None

            candidate_embeddings = None

            if row["query_embedding"] is not None:

                query_embedding = np.frombuffer(
                    row["query_embedding"],
                    dtype="<f4",
                ).copy()

                if (
                    query_embedding.ndim != 1
                    or query_embedding.size
                    != row["dimensions"]
                    or not np.isfinite(
                        query_embedding
                    ).all()
                    or not np.any(query_embedding)
                ):

                    raise CacheError(
                        "Invalid stored query embedding."
                    )

            if row["candidate_embeddings"] is not None:

                candidate_embeddings = np.frombuffer(
                    row["candidate_embeddings"],
                    dtype="<f4",
                ).copy()

                candidate_embeddings = (
                    candidate_embeddings.reshape(
                        row["candidate_count"],
                        row["dimensions"],
                    )
                )

                if not np.isfinite(
                    candidate_embeddings
                ).all():

                    raise CacheError(
                        "Invalid stored candidate embeddings."
                    )

            return CacheEntry(
                key=row["cache_key"],

                scope_key=row["scope_key"],

                context_key=row["context_key"],

                query=row["query"],

                results=[
                    SearchResult(**item)
                    for item in payload["results"]
                ],

                candidates=[
                    SearchResult(**item)
                    for item in payload["candidates"]
                ],

                query_embedding=query_embedding,

                candidate_embeddings=(
                    candidate_embeddings
                ),

                created_at=row["created_at"],

                expires_at=row["expires_at"],
            )

        except (
            TypeError,
            ValueError,
            KeyError,
        ) as exc:

            raise CacheError(
                "Cached payload could not be decoded."
            ) from exc

    def get(
        self,
        key: str,
    ) -> CacheEntry | None:
        """Read an unexpired cache entry without logical writes."""

        now = time()

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM retrieval_cache
                WHERE cache_key = ?
                AND expires_at > ?
                """,
                (key, now),
            ).fetchone()

            if row is None:

                return None

            return self._decode(row)

    def put(
        self,
        entry: CacheEntry,
    ) -> None:
        """Persist an entry and enforce cache capacity."""

        try:

            payload = json.dumps(
                {
                    "results": [
                        asdict(result)
                        for result in entry.results
                    ],

                    "candidates": [
                        asdict(result)
                        for result in entry.candidates
                    ],
                },

                ensure_ascii=False,

                allow_nan=False,
            )

        except (TypeError, ValueError) as exc:

            raise CacheError(
                "Cache payload could not be serialized."
            ) from exc

        query_blob = None

        candidate_blob = None

        dimensions = None

        if entry.query_embedding is not None:

            query = np.asarray(
                entry.query_embedding,
                dtype="<f4",
            )

            if (
                query.ndim != 1
                or query.size == 0
                or not np.isfinite(query).all()
                or not np.any(query)
            ):

                raise CacheError(
                    "Invalid cached query embedding."
                )

            dimensions = int(query.size)

            query_blob = query.tobytes()

        if entry.candidate_embeddings is not None:

            if dimensions is None:

                raise CacheError(
                    "Candidate embeddings require "
                    "a query embedding."
                )

            vectors = np.asarray(
                entry.candidate_embeddings,
                dtype="<f4",
            )

            expected_shape = (
                len(entry.candidates),
                dimensions,
            )

            if (
                vectors.shape != expected_shape
                or not np.isfinite(vectors).all()
            ):

                raise CacheError(
                    "Invalid cached candidate embeddings."
                )

            candidate_blob = vectors.tobytes()

        now = time()

        with self._connection() as connection:

            connection.execute(
                """
                INSERT INTO retrieval_cache (
                    cache_key,
                    scope_key,
                    context_key,
                    query,
                    payload,
                    query_embedding,
                    candidate_embeddings,
                    dimensions,
                    candidate_count,
                    created_at,
                    expires_at,
                    last_accessed
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(cache_key) DO UPDATE SET
                    scope_key = excluded.scope_key,
                    context_key = excluded.context_key,
                    query = excluded.query,
                    payload = excluded.payload,
                    query_embedding = excluded.query_embedding,
                    candidate_embeddings =
                        excluded.candidate_embeddings,
                    dimensions = excluded.dimensions,
                    candidate_count = excluded.candidate_count,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at,
                    last_accessed = excluded.last_accessed
                """,
                (
                    entry.key,
                    entry.scope_key,
                    entry.context_key,
                    entry.query,
                    payload,
                    query_blob,
                    candidate_blob,
                    dimensions,
                    len(entry.candidates),
                    entry.created_at,
                    entry.expires_at,
                    now,
                ),
            )

            # Remove expired entries during writes.

            connection.execute(
                """
                DELETE FROM retrieval_cache
                WHERE expires_at <= ?
                """,
                (now,),
            )

            # Enforce the persistent cache capacity.
            # Eviction uses insertion/update recency,
            # not read-access recency.

            connection.execute(
                """
                DELETE FROM retrieval_cache
                WHERE cache_key IN (
                    SELECT cache_key
                    FROM retrieval_cache
                    ORDER BY last_accessed DESC, rowid DESC
                    LIMIT -1 OFFSET ?
                )
                """,
                (self.config.max_entries,),
            )

    def candidates(
        self,
        context_key: str,
        limit: int,
    ) -> list[CacheEntry]:
        """Retrieve eligible semantic cache candidates."""

        if limit < 1:

            return []

        with self._connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM retrieval_cache
                WHERE context_key = ?
                AND expires_at > ?
                AND query_embedding IS NOT NULL
                AND candidate_embeddings IS NOT NULL
                ORDER BY last_accessed DESC, rowid DESC
                LIMIT ?
                """,
                (
                    context_key,
                    time(),
                    limit,
                ),
            ).fetchall()

            return [
                self._decode(row)
                for row in rows
            ]

    def invalidate_scope(
        self,
        scope_key: str,
    ) -> int:
        """Remove all cache entries belonging to a scope."""

        with self._connection() as connection:

            cursor = connection.execute(
                """
                DELETE FROM retrieval_cache
                WHERE scope_key = ?
                """,
                (scope_key,),
            )

            return cursor.rowcount

    def purge_expired(self) -> int:
        """Remove expired entries from persistent storage."""

        with self._connection() as connection:

            cursor = connection.execute(
                """
                DELETE FROM retrieval_cache
                WHERE expires_at <= ?
                """,
                (time(),),
            )

            return cursor.rowcount

    def count(self) -> int:
        """Return the number of active persistent entries."""

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT COUNT(*) AS total
                FROM retrieval_cache
                WHERE expires_at > ?
                """,
                (time(),),
            ).fetchone()

            return int(row["total"])