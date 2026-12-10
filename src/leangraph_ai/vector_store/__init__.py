"""Persistent vector storage and retrieval."""

from .base import BaseVectorStore

from .sqlite_store import SQLiteVectorStore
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
    "SQLiteVectorStore",
    "VectorStoreEngine",
    "Document",
    "VectorRecord",
    "StoredDocument",
    "SearchResult",
    "CollectionInfo",
    "Metadata",
    "MetadataValue",
]
