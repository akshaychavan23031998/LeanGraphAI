"""Persistent manifest of successfully indexed documents."""

import json
import sqlite3

from contextlib import contextmanager
from dataclasses import asdict
from uuid import uuid4

from leangraph_ai.config import IndexConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)

from .schemas import IndexedDocument, IndexSnapshot


class IndexRegistry:
    """Manage published document index generations."""

    def __init__(
        self,
        config: IndexConfig | None = None,
    ) -> None:

        self.config = config or IndexConfig()

        if (
            self.config.max_indexed_documents < 1
            or self.config.max_indexed_chunks < 1
        ):
            raise ConfigurationError(
                "Index capacity must be positive."
            )

        self.path = self.config.registry_path

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        self._initialize()

    @contextmanager
    def _connection(self):

        connection = None

        try:
            connection = sqlite3.connect(
                str(self.path),
                timeout=5,
            )

            connection.row_factory = sqlite3.Row

            with connection:
                yield connection

        except sqlite3.Error as exc:
            raise DocumentProcessingError(
                f"Index registry operation failed: {exc}"
            ) from exc

        finally:
            if connection is not None:
                connection.close()

    def _initialize(self):

        with self._connection() as connection:

            connection.execute(
                "PRAGMA journal_mode=WAL"
            ).fetchone()

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS index_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    registry_id TEXT NOT NULL,
                    corpus_version INTEGER NOT NULL
                )
                """
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO index_state
                VALUES (1, ?, 0)
                """,
                (uuid4().hex,),
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS indexed_documents (
                    document_id TEXT PRIMARY KEY,
                    payload TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_batches (
                    batch_id TEXT PRIMARY KEY,
                    chunk_ids TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS index_binding (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    identity TEXT NOT NULL
                )
                """
            )

    def bind(self, identity: str) -> None:
        """Prevent accidental reuse with another vector store."""

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            connection.execute(
                """
                INSERT OR IGNORE INTO index_binding
                VALUES (1, ?)
                """,
                (identity,),
            )

            stored = connection.execute(
                "SELECT identity FROM index_binding WHERE id = 1"
            ).fetchone()[0]

            if stored != identity:
                raise DocumentProcessingError(
                    "Index registry belongs to another vector store."
                )

    def snapshot(self) -> IndexSnapshot:

        with self._connection() as connection:

            connection.execute("BEGIN")

            state = connection.execute(
                """
                SELECT registry_id, corpus_version
                FROM index_state WHERE id = 1
                """
            ).fetchone()

            rows = connection.execute(
                """
                SELECT payload
                FROM indexed_documents
                ORDER BY document_id
                """
            ).fetchall()

            return IndexSnapshot(
                registry_id=state["registry_id"],
                corpus_version=state["corpus_version"],
                documents=[
                    IndexedDocument(
                        **json.loads(row["payload"])
                    )
                    for row in rows
                ],
            )

    def get(
        self,
        document_id: str,
    ) -> IndexedDocument | None:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT payload FROM indexed_documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()

            if row is None:
                return None

            return IndexedDocument(
                **json.loads(row["payload"])
            )

    def stage(
        self,
        batch_id: str,
        chunk_ids: list[str],
    ) -> None:

        with self._connection() as connection:

            connection.execute(
                """
                INSERT INTO pending_batches
                VALUES (?, ?)
                """,
                (
                    batch_id,
                    json.dumps(chunk_ids),
                ),
            )

    def pending_batches(self) -> dict[str, list[str]]:

        with self._connection() as connection:

            rows = connection.execute(
                "SELECT * FROM pending_batches"
            ).fetchall()

            return {
                row["batch_id"]: json.loads(row["chunk_ids"])
                for row in rows
            }

    def finish_cleanup(self, batch_id: str) -> None:

        with self._connection() as connection:

            connection.execute(
                "DELETE FROM pending_batches WHERE batch_id = ?",
                (batch_id,),
            )

    def publish(
        self,
        record: IndexedDocument,
    ) -> int:
        """Publish a complete staged index atomically in SQLite."""

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            staged = connection.execute(
                """
                SELECT chunk_ids FROM pending_batches
                WHERE batch_id = ?
                """,
                (record.index_batch_id,),
            ).fetchone()

            if (
                staged is None
                or json.loads(staged[0]) != record.chunk_ids
            ):
                raise DocumentProcessingError(
                    "Index batch was not correctly staged."
                )

            previous = connection.execute(
                """
                SELECT payload, chunk_count
                FROM indexed_documents
                WHERE document_id = ?
                """,
                (record.document_id,),
            ).fetchone()

            totals = connection.execute(
                """
                SELECT COUNT(*), COALESCE(SUM(chunk_count), 0)
                FROM indexed_documents
                """
            ).fetchone()

            document_count = totals[0] + int(previous is None)

            chunk_count = (
                totals[1]
                - (previous["chunk_count"] if previous else 0)
                + record.chunk_count
            )

            if (
                document_count > self.config.max_indexed_documents
                or chunk_count > self.config.max_indexed_chunks
            ):
                raise DocumentProcessingError(
                    "Active index capacity exceeded."
                )

            if previous is not None:

                old = IndexedDocument(
                    **json.loads(previous["payload"])
                )

                # Retired vectors become cleanup candidates.

                connection.execute(
                    """
                    INSERT OR REPLACE INTO pending_batches
                    VALUES (?, ?)
                    """,
                    (
                        old.index_batch_id,
                        json.dumps(old.chunk_ids),
                    ),
                )

            connection.execute(
                """
                INSERT INTO indexed_documents
                VALUES (?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                    payload = excluded.payload,
                    chunk_count = excluded.chunk_count
                """,
                (
                    record.document_id,
                    json.dumps(asdict(record)),
                    record.chunk_count,
                ),
            )

            connection.execute(
                "DELETE FROM pending_batches WHERE batch_id = ?",
                (record.index_batch_id,),
            )

            connection.execute(
                """
                UPDATE index_state
                SET corpus_version = corpus_version + 1
                WHERE id = 1
                """
            )

            return int(
                connection.execute(
                    """
                    SELECT corpus_version
                    FROM index_state WHERE id = 1
                    """
                ).fetchone()[0]
            )

    def remove(self, document_id: str) -> bool:

        with self._connection() as connection:

            connection.execute("BEGIN IMMEDIATE")

            row = connection.execute(
                """
                SELECT payload FROM indexed_documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()

            if row is None:
                return False

            record = IndexedDocument(
                **json.loads(row["payload"])
            )

            connection.execute(
                """
                INSERT OR REPLACE INTO pending_batches
                VALUES (?, ?)
                """,
                (
                    record.index_batch_id,
                    json.dumps(record.chunk_ids),
                ),
            )

            connection.execute(
                """
                DELETE FROM indexed_documents
                WHERE document_id = ?
                """,
                (document_id,),
            )

            connection.execute(
                """
                UPDATE index_state
                SET corpus_version = corpus_version + 1
                WHERE id = 1
                """
            )

            return True