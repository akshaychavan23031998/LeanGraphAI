"""Persistent ChromaDB vector storage provider."""

import math
import os
from typing import Any
from pathlib import Path

import chromadb
import numpy as np

from chromadb.config import Settings
from numpy.typing import NDArray

from leangraph_ai.config import VectorStoreConfig

from leangraph_ai.exceptions import (
    ConfigurationError,
    VectorStoreError,
)

from .base import BaseVectorStore

from .schemas import (
    CollectionInfo,
    SearchResult,
    StoredDocument,
    VectorRecord,
)


class _EmbeddedSettings(Settings):
    """Use only explicit settings and library defaults, never ambient sources."""

    @classmethod
    def settings_customise_sources(
        cls, settings_cls, init_settings, env_settings,
        dotenv_settings, file_secret_settings,
    ):
        return (init_settings,)


def _embedded_settings() -> Settings:
    return _EmbeddedSettings(
        _env_file=None,
        chroma_api_impl="chromadb.api.rust.RustBindingsAPI",
        anonymized_telemetry=False,
        allow_reset=False,
    )


def _validate_persist_directory(path: Path) -> Path:
    """Reject redirected vector storage before Chroma opens persisted state.

    Validation deliberately walks the original absolute path before resolving
    it. This protects the supported trusted-local-workspace boundary from
    ordinary symlink/junction redirection; it does not eliminate filesystem
    races or establish ownership/integrity of an existing database.
    """
    original = Path(path)
    if not original.is_absolute():
        original = Path.cwd() / original
    original = Path(os.path.abspath(original))
    current = original
    while current != current.parent:
        is_junction = getattr(current, "is_junction", lambda: False)()
        if current.is_symlink() or is_junction:
            raise ConfigurationError(
                "Chroma persistence directories may not be symbolic links or junctions."
            )
        current = current.parent
    return original.resolve()


class ChromaVectorStore(BaseVectorStore):
    """Persistent, local ChromaDB implementation."""

    def __init__(
        self,
        embedding_model: str,
        embedding_dimensions: int,
        config: VectorStoreConfig | None = None,
        embedding_revision: str = "unspecified",
    ) -> None:

        self.config = config or VectorStoreConfig()

        self.embedding_model = embedding_model
        self.embedding_dimensions = embedding_dimensions
        self.embedding_revision = embedding_revision

        self._validate_configuration()

        self._initialize_database()

    def _validate_configuration(self) -> None:
        """Validate database configuration."""

        if not self.embedding_model.strip():
            raise ConfigurationError(
                "Embedding model name cannot be empty."
            )

        if self.embedding_dimensions < 1:
            raise ConfigurationError(
                "Embedding dimensions must be positive."
            )

        if self.config.distance_metric != "cosine":
            raise ConfigurationError(
                "Only cosine distance is currently supported."
            )

        if self.config.default_top_k < 1:
            raise ConfigurationError(
                "Default top_k must be positive."
            )

        if self.config.max_batch_size < 1:
            raise ConfigurationError(
                "Maximum batch size must be positive."
            )

        if self.config.hnsw_num_threads < 1:
            raise ConfigurationError(
                "HNSW thread count must be positive."
            )

    def _initialize_database(self) -> None:
        """Initialize persistent database and collection."""

        try:

            original_persist_directory = Path(self.config.persist_directory)
            persist_directory = _validate_persist_directory(
                original_persist_directory
            )
            persist_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            # Recheck after creation: a concurrently replaced path must not be
            # handed to Chroma as a different storage target.
            persist_directory = _validate_persist_directory(
                original_persist_directory
            )

            self._client = chromadb.PersistentClient(
                path=str(
                    persist_directory
                ),
                settings=_embedded_settings(),
            )

            expected_metadata = {
                "embedding_model": self.embedding_model,
                "embedding_dimensions": (
                    self.embedding_dimensions
                ),
                "embedding_revision": (
                    self.embedding_revision
                ),
                "distance_metric": (
                    self.config.distance_metric
                ),
                "schema_version": 1,
            }

            self._collection = (
                self._client.get_or_create_collection(
                    name=self.config.collection_name,

                    embedding_function=None,

                    metadata=expected_metadata,

                    configuration={
                        "hnsw": {
                            "space": (
                                self.config.distance_metric
                            ),
                            "num_threads": (
                                self.config.hnsw_num_threads
                            ),
                        }
                    },
                )
            )

            existing_metadata = (
                self._collection.metadata or {}
            )

            for key, expected in expected_metadata.items():

                actual = existing_metadata.get(key)

                if actual != expected:
                    raise VectorStoreError(
                        f"Incompatible collection metadata: "
                        f"{key}. Expected {expected!r}, "
                        f"found {actual!r}. "
                        "Use a new collection or reindex "
                        "the existing documents."
                    )

        except VectorStoreError:
            raise

        except Exception as exc:

            raise VectorStoreError(
                f"Failed to initialize ChromaDB: {exc}"
            ) from exc

    def _validate_embedding(
        self,
        embedding: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Validate embedding dimensions and values."""

        try:
            vector = np.asarray(
                embedding,
                dtype=np.float32,
            )
        except (TypeError, ValueError) as exc:
            raise VectorStoreError(
                "Embedding must contain numerical values."
            ) from exc

        if vector.ndim != 1:
            raise VectorStoreError(
                "Embedding must be one-dimensional."
            )

        if vector.size != self.embedding_dimensions:
            raise VectorStoreError(
                f"Expected {self.embedding_dimensions} "
                f"dimensions, received {vector.size}."
            )

        if not np.isfinite(vector).all():
            raise VectorStoreError(
                "Embedding contains invalid values."
            )

        if not np.any(vector):
            raise VectorStoreError(
                "Zero vectors cannot be used "
                "with cosine distance."
            )

        return vector

    @staticmethod
    def _validate_ids(
        ids: list[str],
    ) -> None:
        """Validate record identifiers."""

        if not isinstance(ids, list) or not ids:
            raise VectorStoreError(
                "Provide a non-empty list of IDs."
            )

        if any(
            not isinstance(record_id, str)
            or not record_id.strip()
            for record_id in ids
        ):
            raise VectorStoreError(
                "Every record ID must be a non-empty string."
            )

        if len(ids) != len(set(ids)):
            raise VectorStoreError(
                "Duplicate record IDs are not allowed "
                "within a single operation."
            )

    @staticmethod
    def _validate_metadata(
        metadata: dict,
    ) -> None:
        """Validate supported metadata values."""

        if not isinstance(metadata, dict):
            raise VectorStoreError(
                "Metadata must be a dictionary."
            )

        for key, value in metadata.items():

            if not isinstance(key, str) or not key.strip():
                raise VectorStoreError(
                    "Metadata keys must be non-empty strings."
                )

            if not isinstance(
                value,
                (str, int, float, bool),
            ):
                raise VectorStoreError(
                    f"Unsupported metadata value for '{key}'."
                )

            if isinstance(value, float):
                if not math.isfinite(value):
                    raise VectorStoreError(
                        f"Invalid metadata value for '{key}'."
                    )

    def _validate_records(
        self,
        records: list[VectorRecord],
    ) -> None:
        """Validate records before database writes."""

        if not isinstance(records, list) or not records:
            raise VectorStoreError(
                "Provide a non-empty list of vector records."
            )

        for record in records:

            if not isinstance(record, VectorRecord):
                raise VectorStoreError(
                    "Every record must be a VectorRecord."
                )

            if (
                not isinstance(record.text, str)
                or not record.text.strip()
            ):
                raise VectorStoreError(
                    "Document text cannot be empty."
                )

            self._validate_embedding(
                record.embedding
            )

            self._validate_metadata(
                record.metadata
            )

        self._validate_ids(
            [record.id for record in records]
        )

    def _batch_size(self) -> int:
        """Respect both framework and database batch limits."""

        return min(
            self.config.max_batch_size,
            self._client.get_max_batch_size(),
        )

    def _write(
        self,
        records: list[VectorRecord],
        upsert: bool,
    ) -> None:
        """Write records in bounded batches."""

        self._validate_records(records)

        batch_size = self._batch_size()

        try:

            if not upsert:

                existing_ids = []

                for start in range(
                    0,
                    len(records),
                    batch_size,
                ):

                    batch = records[
                        start:start + batch_size
                    ]

                    result = self._collection.get(
                        ids=[
                            record.id
                            for record in batch
                        ],
                        include=[],
                    )

                    existing_ids.extend(
                        result["ids"]
                    )

                if existing_ids:
                    raise VectorStoreError(
                        f"Records already exist: "
                        f"{existing_ids}. "
                        "Use upsert to replace them."
                    )

            operation = (
                self._collection.upsert
                if upsert
                else self._collection.add
            )

            for start in range(
                0,
                len(records),
                batch_size,
            ):

                batch = records[
                    start:start + batch_size
                ]

                operation(
                    ids=[
                        record.id
                        for record in batch
                    ],

                    documents=[
                        record.text
                        for record in batch
                    ],

                    embeddings=[
                        self._validate_embedding(
                            record.embedding
                        ).tolist()
                        for record in batch
                    ],

                    metadatas=[
                        record.metadata or None
                        for record in batch
                    ],
                )

        except VectorStoreError:
            raise

        except Exception as exc:

            raise VectorStoreError(
                f"Database write failed: {exc}"
            ) from exc

    def add(
        self,
        records: list[VectorRecord],
    ) -> None:

        self._write(
            records,
            upsert=False,
        )

    def upsert(
        self,
        records: list[VectorRecord],
    ) -> None:

        self._write(
            records,
            upsert=True,
        )

    def search(
        self,
        query_embedding: NDArray[np.float32],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Perform cosine similarity search."""

        if (
            not isinstance(top_k, int)
            or isinstance(top_k, bool)
            or top_k < 1
        ):
            raise VectorStoreError(
                "top_k must be a positive integer."
            )

        query_vector = self._validate_embedding(
            query_embedding
        )

        try:

            total = self.count()

            if total == 0:
                return []

            query_arguments = {
                "query_embeddings": [
                    query_vector.tolist()
                ],

                "n_results": min(
                    top_k,
                    total,
                ),

                "include": [
                    "documents",
                    "metadatas",
                    "distances",
                ],
            }

            if where is not None:
                query_arguments["where"] = where

            response = self._collection.query(
                **query_arguments
            )

            ids = response["ids"][0]

            documents = (
                response["documents"][0]
            )

            metadatas = (
                response["metadatas"][0]
            )

            distances = (
                response["distances"][0]
            )

            results = []

            for (
                record_id,
                document,
                metadata,
                distance,
            ) in zip(
                ids,
                documents,
                metadatas,
                distances,
                strict=True,
            ):

                similarity = float(
                    np.clip(
                        1.0 - distance,
                        -1.0,
                        1.0,
                    )
                )

                results.append(
                    SearchResult(
                        id=record_id,
                        text=document or "",
                        distance=float(distance),
                        similarity=similarity,
                        metadata=metadata or {},
                    )
                )

            return results

        except VectorStoreError:
            raise

        except Exception as exc:

            raise VectorStoreError(
                f"Vector search failed: {exc}"
            ) from exc

    def get(
        self,
        ids: list[str],
    ) -> list[StoredDocument]:

        self._validate_ids(ids)

        try:

            documents = []

            batch_size = self._batch_size()

            for start in range(
                0,
                len(ids),
                batch_size,
            ):

                response = self._collection.get(
                    ids=ids[
                        start:start + batch_size
                    ],
                    include=[
                        "documents",
                        "metadatas",
                    ],
                )

                for (
                    record_id,
                    text,
                    metadata,
                ) in zip(
                    response["ids"],
                    response["documents"],
                    response["metadatas"],
                    strict=True,
                ):

                    documents.append(
                        StoredDocument(
                            id=record_id,
                            text=text or "",
                            metadata=metadata or {},
                        )
                    )

            return documents

        except Exception as exc:

            raise VectorStoreError(
                f"Document retrieval failed: {exc}"
            ) from exc

    def delete(
        self,
        ids: list[str],
    ) -> None:

        self._validate_ids(ids)

        try:

            batch_size = self._batch_size()

            for start in range(
                0,
                len(ids),
                batch_size,
            ):

                self._collection.delete(
                    ids=ids[
                        start:start + batch_size
                    ]
                )

        except Exception as exc:

            raise VectorStoreError(
                f"Document deletion failed: {exc}"
            ) from exc

    def count(self) -> int:

        try:
            return self._collection.count()

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count records: {exc}"
            ) from exc

    def info(self) -> CollectionInfo:

        return CollectionInfo(
            name=self.config.collection_name,

            document_count=self.count(),

            embedding_model=self.embedding_model,

            embedding_dimensions=(
                self.embedding_dimensions
            ),

            distance_metric=(
                self.config.distance_metric
            ),

            persist_directory=str(
                self.config.persist_directory
            ),
        )
