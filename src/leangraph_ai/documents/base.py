"""Base interfaces for document processing."""

from abc import ABC, abstractmethod
from pathlib import Path

from .schemas import (
    DocumentChunk,
    LoadedDocument,
)


class BaseDocumentLoader(ABC):
    """Contract for document loader implementations."""

    @abstractmethod
    def load(
        self,
        path: Path,
    ) -> LoadedDocument:
        ...


class BaseChunker(ABC):
    """Contract for document chunking providers."""

    @abstractmethod
    def chunk(
        self,
        document: LoadedDocument,
        document_id: str,
        document_version: int,
    ) -> list[DocumentChunk]:
        ...