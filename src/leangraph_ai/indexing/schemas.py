"""Schemas for document indexing."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class IndexedDocument:
    """Successfully published document index."""

    document_id: str
    filename: str
    content_hash: str
    document_version: int
    processing_signature: str
    index_batch_id: str
    chunk_ids: list[str]
    indexed_at: float

    @property
    def chunk_count(self) -> int:
        return len(self.chunk_ids)


@dataclass(slots=True)
class IndexResult:
    """Result of an indexing operation."""

    document_id: str
    filename: str
    status: str
    document_version: int
    corpus_version: int
    indexed_chunks: int
    embedding_calls: int
    execution_time_ms: float


@dataclass(slots=True)
class IndexSnapshot:
    """Published searchable corpus."""

    registry_id: str
    corpus_version: int

    documents: list[IndexedDocument] = field(
        default_factory=list
    )

    @property
    def chunk_count(self) -> int:
        return sum(
            document.chunk_count
            for document in self.documents
        )

    @property
    def active_batch_ids(self) -> list[str]:
        return [
            document.index_batch_id
            for document in self.documents
        ]