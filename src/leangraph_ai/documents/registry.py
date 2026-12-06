"""Persistent document registry and corpus version tracking."""

import sqlite3

from contextlib import contextmanager
from pathlib import Path
from time import time

from leangraph_ai.config import DocumentConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)

from .schemas import DocumentRecord


class DocumentRegistry:
    """Track processed documents and their current versions."""

    def __init__(
        self,
        config: DocumentConfig | None = None,
    ) -> None:

        self.config = config or DocumentConfig()

        if self.config.max_documents < 1:

            raise ConfigurationError(
                "Document capacity must be positive."
            )

        self.path = Path(
            self.config.registry_path
        )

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
                f"Document registry operation failed: {exc}"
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
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    source_path TEXT NOT NULL UNIQUE,
                    filename TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    processing_signature TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    file_size_bytes INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS corpus_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    version INTEGER NOT NULL
                )
                """
            )

            connection.execute(
                """
                INSERT OR IGNORE INTO corpus_state (
                    id, version
                )
                VALUES (1, 0)
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS
                    document_content_hash_idx
                ON documents(content_hash)
                """
            )

    @staticmethod
    def _decode(row):

        if row is None:

            return None

        return DocumentRecord(
            **dict(row)
        )

    def get(
        self,
        document_id: str,
    ) -> DocumentRecord | None:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE document_id = ?
                """,
                (document_id,),
            ).fetchone()

            return self._decode(row)

    def get_by_source(
        self,
        source_path: str,
    ) -> DocumentRecord | None:

        with self._connection() as connection:

            row = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE source_path = ?
                """,
                (source_path,),
            ).fetchone()

            return self._decode(row)

    def find_by_hash(
        self,
        content_hash: str,
    ) -> list[DocumentRecord]:

        with self._connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE content_hash = ?
                ORDER BY created_at
                """,
                (content_hash,),
            ).fetchall()

            return [
                self._decode(row)
                for row in rows
            ]

    def save(
        self,
        record: DocumentRecord,
    ) -> int:
        """Save a record and advance the corpus generation."""

        with self._connection() as connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            previous = connection.execute(
                """
                SELECT *
                FROM documents
                WHERE document_id = ?
                """,
                (record.document_id,),
            ).fetchone()

            if previous is None:

                total = connection.execute(
                    "SELECT COUNT(*) FROM documents"
                ).fetchone()[0]

                if (
                    total
                    >= self.config.max_documents
                ):

                    raise DocumentProcessingError(
                        "Document registry capacity reached."
                    )

                if record.version != 1:

                    raise DocumentProcessingError(
                        "New documents must start at version 1."
                    )

            else:

                if (
                    previous["source_path"]
                    != record.source_path
                ):

                    raise DocumentProcessingError(
                        "Document source identity cannot change."
                    )

                if (
                    record.version
                    != previous["version"] + 1
                ):

                    raise DocumentProcessingError(
                        "Document version conflict. "
                        "Reload the registry and retry."
                    )

            connection.execute(
                """
                INSERT INTO documents (
                    document_id,
                    source_path,
                    filename,
                    content_hash,
                    processing_signature,
                    version,
                    page_count,
                    chunk_count,
                    file_size_bytes,
                    created_at,
                    updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)

                ON CONFLICT(document_id) DO UPDATE SET
                    filename = excluded.filename,
                    content_hash = excluded.content_hash,
                    processing_signature =
                        excluded.processing_signature,
                    version = excluded.version,
                    page_count = excluded.page_count,
                    chunk_count = excluded.chunk_count,
                    file_size_bytes =
                        excluded.file_size_bytes,
                    updated_at = excluded.updated_at
                """,
                (
                    record.document_id,
                    record.source_path,
                    record.filename,
                    record.content_hash,
                    record.processing_signature,
                    record.version,
                    record.page_count,
                    record.chunk_count,
                    record.file_size_bytes,
                    record.created_at,
                    record.updated_at,
                ),
            )

            connection.execute(
                """
                UPDATE corpus_state
                SET version = version + 1
                WHERE id = 1
                """
            )

            return int(
                connection.execute(
                    """
                    SELECT version
                    FROM corpus_state
                    WHERE id = 1
                    """
                ).fetchone()[0]
            )

    def delete(
        self,
        document_id: str,
    ) -> bool:

        with self._connection() as connection:

            connection.execute(
                "BEGIN IMMEDIATE"
            )

            cursor = connection.execute(
                """
                DELETE FROM documents
                WHERE document_id = ?
                """,
                (document_id,),
            )

            if cursor.rowcount == 0:

                return False

            connection.execute(
                """
                UPDATE corpus_state
                SET version = version + 1
                WHERE id = 1
                """
            )

            return True

    def list_documents(
        self,
    ) -> list[DocumentRecord]:

        with self._connection() as connection:

            rows = connection.execute(
                """
                SELECT *
                FROM documents
                ORDER BY filename, document_id
                """
            ).fetchall()

            return [
                self._decode(row)
                for row in rows
            ]

    def count(self) -> int:

        with self._connection() as connection:

            return int(
                connection.execute(
                    "SELECT COUNT(*) FROM documents"
                ).fetchone()[0]
            )

    def corpus_version(self) -> int:

        with self._connection() as connection:

            return int(
                connection.execute(
                    """
                    SELECT version
                    FROM corpus_state
                    WHERE id = 1
                    """
                ).fetchone()[0]
            )