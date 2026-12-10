"""High-level vector storage and retrieval engine."""

from typing import Any

from leangraph_ai.config import (
    VectorStoreConfig,
)

from leangraph_ai.embeddings import (
    EmbeddingEngine,
)

from leangraph_ai.exceptions import (
    ConfigurationError,
    VectorStoreError,
)

from .base import BaseVectorStore

from .sqlite_store import SQLiteVectorStore

from .schemas import (
    CollectionInfo,
    Document,
    SearchResult,
    StoredDocument,
    VectorRecord,
)


class VectorStoreEngine:
    """Connect embedding generation with vector storage."""

    def __init__(
        self,
        embedding_engine: EmbeddingEngine | None = None,
        store: BaseVectorStore | None = None,
        config: VectorStoreConfig | None = None,
        embedding_revision: str = "unspecified",
    ) -> None:

        self.config = config or VectorStoreConfig()

        self.embedding_engine = (
            embedding_engine
            if embedding_engine is not None
            else EmbeddingEngine()
        )

        if self.config.max_batch_size < 1:
            raise ConfigurationError(
                "Maximum batch size must be positive."
            )

        if self.config.default_top_k < 1:
            raise ConfigurationError(
                "Default top_k must be positive."
            )

        provider = self.embedding_engine.provider

        self._owns_store = store is None
        self.store = (
            store
            if store is not None
            else SQLiteVectorStore(
                embedding_model=provider.model_name,

                embedding_dimensions=provider.dimensions,

                embedding_revision=embedding_revision,

                config=self.config,
            )
        )

        store_info = self.store.info()

        if (
            store_info.embedding_model
            != provider.model_name
        ):
            raise VectorStoreError(
                "Embedding model does not match "
                "the vector collection."
            )

        if (
            store_info.embedding_dimensions
            != provider.dimensions
        ):
            raise VectorStoreError(
                "Embedding dimensions do not match "
                "the vector collection."
            )

    @staticmethod
    def _validate_documents(
        documents: list[Document],
    ) -> None:

        if (
            not isinstance(documents, list)
            or not documents
        ):
            raise VectorStoreError(
                "Provide a non-empty list of documents."
            )

        ids = []

        for document in documents:

            if not isinstance(document, Document):
                raise VectorStoreError(
                    "Every item must be a Document."
                )

            if (
                not isinstance(document.id, str)
                or not document.id.strip()
            ):
                raise VectorStoreError(
                    "Document ID cannot be empty."
                )

            if (
                not isinstance(document.text, str)
                or not document.text.strip()
            ):
                raise VectorStoreError(
                    "Document text cannot be empty."
                )

            ids.append(document.id)

        if len(ids) != len(set(ids)):
            raise VectorStoreError(
                "Duplicate document IDs are not allowed."
            )

    def _write_documents(
        self,
        documents: list[Document],
        upsert: bool,
    ) -> int:
        """Generate embeddings and store document batches."""

        self._validate_documents(documents)

        batch_size = self.config.max_batch_size

        if not upsert:

            existing = self.store.get(
                [
                    document.id
                    for document in documents
                ]
            )

            if existing:
                raise VectorStoreError(
                    "One or more document IDs already exist. "
                    "Use upsert_documents instead."
                )

        total_written = 0

        for start in range(
            0,
            len(documents),
            batch_size,
        ):

            batch = documents[
                start:start + batch_size
            ]

            embedding_result = (
                self.embedding_engine.embed_batch(
                    [
                        document.text
                        for document in batch
                    ]
                )
            )

            records = [

                VectorRecord(
                    id=document.id,

                    text=document.text,

                    embedding=vector,

                    metadata=document.metadata,
                )

                for document, vector in zip(
                    batch,
                    embedding_result.vectors,
                    strict=True,
                )
            ]

            if upsert:
                self.store.upsert(records)
            else:
                self.store.add(records)

            total_written += len(records)

        return total_written

    def add_documents(
        self,
        documents: list[Document],
    ) -> int:
        """Generate and insert document embeddings."""

        return self._write_documents(
            documents,
            upsert=False,
        )

    def upsert_documents(
        self,
        documents: list[Document],
    ) -> int:
        """Insert or update documents and embeddings."""

        return self._write_documents(
            documents,
            upsert=True,
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Convert query text to a vector and search."""

        if (
            not isinstance(query, str)
            or not query.strip()
        ):
            raise VectorStoreError(
                "Search query cannot be empty."
            )

        requested_top_k = (
            self.config.default_top_k
            if top_k is None
            else top_k
        )

        if (
            not isinstance(requested_top_k, int)
            or isinstance(requested_top_k, bool)
            or requested_top_k < 1
        ):
            raise VectorStoreError(
                "top_k must be a positive integer."
            )

        if self.store.count() == 0:
            return []

        result = self.embedding_engine.embed(query)

        return self.store.search(
            query_embedding=result.vector,

            top_k=requested_top_k,

            where=where,
        )

    def get_documents(
        self,
        ids: list[str],
    ) -> list[StoredDocument]:

        return self.store.get(ids)

    def delete_documents(
        self,
        ids: list[str],
    ) -> None:

        self.store.delete(ids)

    def count(self) -> int:

        return self.store.count()

    def info(self) -> CollectionInfo:

        return self.store.info()

    def unload(self) -> None:
        """Release embedding model references."""

        self.embedding_engine.unload()
        if self._owns_store and hasattr(self.store, "close"):
            self.store.close()

    def __enter__(self):

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:

        self.unload()
