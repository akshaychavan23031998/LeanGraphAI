"""Safe sequential document-to-vector indexing."""

import json
import logging

from pathlib import Path
from threading import RLock
from time import perf_counter, time
from uuid import uuid4

from leangraph_ai.config import IndexConfig

from leangraph_ai.documents import DocumentEngine

from leangraph_ai.exceptions import (
    ConfigurationError,
    DocumentProcessingError,
)

from leangraph_ai.vector_store import (
    Document,
    VectorStoreEngine,
)

from .registry import IndexRegistry

from .schemas import (
    IndexedDocument,
    IndexResult,
)


logger = logging.getLogger(__name__)


class IndexEngine:
    """Synchronize document chunks with persistent vectors."""

    def __init__(
        self,
        document_engine: DocumentEngine,
        vector_engine: VectorStoreEngine,
        config: IndexConfig | None = None,
        registry: IndexRegistry | None = None,
    ) -> None:

        self.config = config or IndexConfig()

        self.document_engine = document_engine
        self.vector_engine = vector_engine

        self.registry = (
            registry
            if registry is not None
            else IndexRegistry(self.config)
        )

        self.lock = RLock()

        if self.config.indexing_batch_size < 1:
            raise ConfigurationError(
                "Indexing batch size must be positive."
            )

        if (
            self.config.indexing_batch_size
            > self.vector_engine.config.max_batch_size
        ):
            raise ConfigurationError(
                "Index batch exceeds vector engine batch size."
            )

        info = self.vector_engine.info()

        if info.name != self.config.collection_name:
            raise ConfigurationError(
                "Index and vector collection names do not match."
            )

        provider = self.vector_engine.embedding_engine.provider

        if provider.model_name != (
            self.document_engine.config.tokenizer_model
        ):
            raise ConfigurationError(
                "Document tokenizer and embedding model must match."
            )

        self.identity = json.dumps(
            {
                "collection": info.name,
                "directory": str(
                    Path(info.persist_directory).resolve()
                ),
                "embedding_model": info.embedding_model,
                "dimensions": info.embedding_dimensions,
                "revision": getattr(
                    self.vector_engine.store,
                    "embedding_revision",
                    "unspecified",
                ),
            },
            sort_keys=True,
        )

        self.registry.bind(self.identity)

        self.recover()

    def snapshot(self):
        return self.registry.snapshot()

    def recover(self) -> int:
        """Remove unpublished or retired vector batches."""

        with self.lock:

            active = set(
                self.snapshot().active_batch_ids
            )

            cleaned = 0

            for batch_id, ids in (
                self.registry.pending_batches().items()
            ):

                if batch_id in active:
                    raise DocumentProcessingError(
                        "Active index batch cannot be cleaned."
                    )

                try:
                    self.vector_engine.delete_documents(ids)

                    self.registry.finish_cleanup(batch_id)

                    cleaned += 1

                except Exception:
                    logger.warning(
                        "Index cleanup failed; "
                        "pending batch retained for retry."
                    )

            return cleaned

    def index(
        self,
        path: Path,
        force: bool = False,
    ) -> IndexResult:

        with self.lock:

            start = perf_counter()

            processed = self.document_engine.process(path)

            record = processed.record

            current = self.registry.get(
                record.document_id
            )

            unchanged = (
                current is not None
                and current.content_hash == record.content_hash
                and current.document_version == record.version
                and current.processing_signature
                == record.processing_signature
            )

            if unchanged and not force:

                stored = self.vector_engine.get_documents(
                    current.chunk_ids
                )

                stored_ids = {
                    document.id for document in stored
                }

                if stored_ids == set(current.chunk_ids):

                    return IndexResult(
                        document_id=record.document_id,
                        filename=record.filename,
                        status="unchanged",
                        document_version=record.version,
                        corpus_version=self.snapshot().corpus_version,
                        indexed_chunks=0,
                        embedding_calls=0,
                        execution_time_ms=(
                            perf_counter() - start
                        ) * 1000,
                    )

            # Existing processing records do not persist
            # full chunk bodies. Reconstruct them when needed.

            if not processed.chunks:

                processed = self.document_engine.process(
                    Path(record.source_path),
                    force_reprocess=True,
                )

                record = processed.record

            chunks = processed.chunks

            if not chunks:
                raise DocumentProcessingError(
                    "No chunks available for vector indexing."
                )

            snapshot = self.snapshot()

            projected_count = (
                snapshot.chunk_count
                - (current.chunk_count if current else 0)
                + len(chunks)
            )

            if projected_count > self.config.max_indexed_chunks:
                raise DocumentProcessingError(
                    "Maximum active index size exceeded."
                )

            if (
                current is None
                and len(snapshot.documents)
                >= self.config.max_indexed_documents
            ):
                raise DocumentProcessingError(
                    "Maximum indexed documents exceeded."
                )

            # Every indexing attempt gets a unique batch.
            # Never overwrite currently published vectors.

            batch_id = uuid4().hex

            documents = [
                Document(
                    id=f"{batch_id}:{chunk.id}",
                    text=chunk.text,
                    metadata={
                        **chunk.metadata(),
                        "chunk_id": chunk.id,
                        "index_batch_id": batch_id,
                    },
                )
                for chunk in chunks
            ]

            ids = [
                document.id for document in documents
            ]

            self.registry.stage(batch_id, ids)

            embedding_calls = 0

            try:

                batch_size = self.config.indexing_batch_size

                for start_index in range(
                    0,
                    len(documents),
                    batch_size,
                ):

                    batch = documents[
                        start_index:start_index + batch_size
                    ]

                    written = self.vector_engine.add_documents(
                        batch
                    )

                    if written != len(batch):
                        raise DocumentProcessingError(
                            "Incomplete vector write."
                        )

                    embedding_calls += 1

                persisted = self.vector_engine.get_documents(ids)

                if {
                    document.id for document in persisted
                } != set(ids):

                    raise DocumentProcessingError(
                        "Staged vector verification failed."
                    )

                indexed = IndexedDocument(
                    document_id=record.document_id,
                    filename=record.filename,
                    content_hash=record.content_hash,
                    document_version=record.version,
                    processing_signature=record.processing_signature,
                    index_batch_id=batch_id,
                    chunk_ids=ids,
                    indexed_at=time(),
                )

                corpus_version = self.registry.publish(indexed)

            except Exception:

                # Only unpublished batches are eligible
                # for cleanup. The old published index remains.

                self.recover()
                raise

            # Publication succeeded. Retired vectors
            # are no longer visible to document search.

            self.recover()

            return IndexResult(
                document_id=record.document_id,
                filename=record.filename,
                status="updated" if current else "indexed",
                document_version=record.version,
                corpus_version=corpus_version,
                indexed_chunks=len(chunks),
                embedding_calls=embedding_calls,
                execution_time_ms=(
                    perf_counter() - start
                ) * 1000,
            )

    def delete_document(
        self,
        document_id: str,
    ) -> bool:
        """Remove a document from the searchable index."""

        with self.lock:

            removed = self.registry.remove(
                document_id
            )

            self.recover()

            return removed