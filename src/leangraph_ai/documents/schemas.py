"""Data schemas for document processing."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class DocumentPage:
    """Extracted text from an individual PDF page."""

    page_number: int

    text: str


@dataclass(slots=True)
class LoadedDocument:
    """A document extracted from a source file."""

    source_path: str

    filename: str

    content_hash: str

    file_size_bytes: int

    page_count: int

    pages: list[DocumentPage]

    empty_pages: list[int] = field(
        default_factory=list
    )


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """A token-aware chunk with source provenance."""

    id: str

    document_id: str

    document_version: int

    content_hash: str

    filename: str

    page_number: int

    chunk_index: int

    start_char: int

    end_char: int

    token_count: int

    text: str

    def metadata(self) -> dict:

        return {
            "document_id": self.document_id,

            "document_version": (
                self.document_version
            ),

            "content_hash": self.content_hash,

            "filename": self.filename,

            "page_number": self.page_number,

            "chunk_index": self.chunk_index,

            "start_char": self.start_char,

            "end_char": self.end_char,

            "token_count": self.token_count,
        }


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """Persistent document registry information."""

    document_id: str

    source_path: str

    filename: str

    content_hash: str

    processing_signature: str

    version: int

    page_count: int

    chunk_count: int

    file_size_bytes: int

    created_at: float

    updated_at: float


@dataclass(slots=True)
class ProcessingResult:
    """Result of a document processing operation."""

    record: DocumentRecord

    chunks: list[DocumentChunk]

    status: str

    corpus_version: int

    execution_time_ms: float

    empty_pages: list[int] = field(
        default_factory=list
    )