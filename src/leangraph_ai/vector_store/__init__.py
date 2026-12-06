"""Persistent vector storage and retrieval."""

from .base import BaseVectorStore

from .chroma_store import ChromaVectorStore

from .engine import VectorStoreEngine

from .schemas import (
    CollectionInfo,
    Document,
    Metadata,
    MetadataValue,
    SearchResult,
    StoredDocument,
    VectorRecord,
)


__all__ = [
    "BaseVectorStore",
    "ChromaVectorStore",
    "VectorStoreEngine",
    "Document",
    "VectorRecord",
    "StoredDocument",
    "SearchResult",
    "CollectionInfo",
    "Metadata",
    "MetadataValue",
]