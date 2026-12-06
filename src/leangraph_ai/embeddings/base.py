"""Base interface for embedding providers."""

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class BaseEmbeddingProvider(ABC):
    """Common contract for all embedding providers."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the model identifier."""
        ...

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Return embedding dimensions."""
        ...

    @abstractmethod
    def load(self) -> None:
        """Load the model into memory."""
        ...

    @abstractmethod
    def embed(
        self,
        text: str,
    ) -> NDArray[np.float32]:
        """Generate an embedding for one text."""
        ...

    @abstractmethod
    def embed_batch(
        self,
        texts: list[str],
    ) -> NDArray[np.float32]:
        """Generate embeddings for multiple texts."""
        ...

    @abstractmethod
    def unload(self) -> None:
        """Release loaded model references."""
        ...