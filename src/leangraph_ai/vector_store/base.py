"""Base interface for vector database providers."""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .schemas import (
    CollectionInfo,
    SearchResult,
    StoredDocument,
    VectorRecord,
)


class BaseVectorStore(ABC):
    """Contract for all vector storage providers."""

    @abstractmethod
    def add(
        self,
        records: list[VectorRecord],
    ) -> None:
        """Insert new vector records."""
        ...

    @abstractmethod
    def upsert(
        self,
        records: list[VectorRecord],
    ) -> None:
        """Insert or replace vector records."""
        ...

    @abstractmethod
    def search(
        self,
        query_embedding: NDArray[np.float32],
        top_k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """Search for semantically similar records."""
        ...

    @abstractmethod
    def get(
        self,
        ids: list[str],
    ) -> list[StoredDocument]:
        """Retrieve documents by their IDs."""
        ...

    @abstractmethod
    def delete(
        self,
        ids: list[str],
    ) -> None:
        """Delete documents by their IDs."""
        ...

    @abstractmethod
    def count(self) -> int:
        """Return the number of stored records."""
        ...

    @abstractmethod
    def info(self) -> CollectionInfo:
        """Return vector collection information."""
        ...

    def inspect_vector(self, record_id: str, include_embedding: bool = False) -> dict[str, Any] | None:
        """Return provider-neutral inspection data when supported.

        This additive default preserves compatibility with existing injected
        providers and test doubles that implement only the seven core methods.
        """
        raise NotImplementedError("This vector provider does not support inspection.")
