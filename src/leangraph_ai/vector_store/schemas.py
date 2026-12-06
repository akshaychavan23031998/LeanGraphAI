"""Data schemas for vector storage and retrieval."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


MetadataValue = str | int | float | bool

Metadata = dict[str, MetadataValue]


@dataclass(slots=True)
class Document:
    """Text document before embedding generation."""

    id: str
    text: str

    metadata: Metadata = field(
        default_factory=dict
    )


@dataclass(slots=True)
class VectorRecord:
    """Document with its generated embedding."""

    id: str
    text: str

    embedding: NDArray[np.float32]

    metadata: Metadata = field(
        default_factory=dict
    )


@dataclass(slots=True)
class StoredDocument:
    """Document retrieved directly from storage."""

    id: str
    text: str

    metadata: Metadata = field(
        default_factory=dict
    )


@dataclass(slots=True)
class SearchResult:
    """A document returned by vector similarity search."""

    id: str
    text: str

    distance: float
    similarity: float

    metadata: Metadata = field(
        default_factory=dict
    )


@dataclass(slots=True)
class CollectionInfo:
    """Information about a vector collection."""

    name: str
    document_count: int
    embedding_model: str
    embedding_dimensions: int
    distance_metric: str
    persist_directory: str