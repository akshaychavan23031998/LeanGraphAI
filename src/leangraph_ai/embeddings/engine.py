"""Public embedding engine for LeanGraphAI."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from leangraph_ai.config import EmbeddingConfig

from .base import BaseEmbeddingProvider
from .sentence_transformer import SentenceTransformerProvider


@dataclass(slots=True)
class EmbeddingResult:

    vector: NDArray[np.float32]
    dimensions: int
    model_name: str
    execution_time_ms: float

    @property
    def size_bytes(self) -> int:
        return int(self.vector.nbytes)


@dataclass(slots=True)
class BatchEmbeddingResult:

    vectors: NDArray[np.float32]
    dimensions: int
    count: int
    model_name: str
    execution_time_ms: float

    @property
    def size_bytes(self) -> int:
        return int(self.vectors.nbytes)


class EmbeddingEngine:
    """Model-agnostic embedding engine."""

    def __init__(
        self,
        config: EmbeddingConfig | None = None,
        provider: BaseEmbeddingProvider | None = None,
    ) -> None:

        self.provider = (
            provider
            if provider is not None
            else SentenceTransformerProvider(config)
        )

    def load(self) -> None:

        self.provider.load()

    def embed(
        self,
        text: str,
    ) -> EmbeddingResult:

        start = perf_counter()

        vector = self.provider.embed(text)

        elapsed = (perf_counter() - start) * 1000

        return EmbeddingResult(
            vector=vector,
            dimensions=self.provider.dimensions,
            model_name=self.provider.model_name,
            execution_time_ms=elapsed,
        )

    def embed_batch(
        self,
        texts: list[str],
    ) -> BatchEmbeddingResult:

        start = perf_counter()

        vectors = self.provider.embed_batch(texts)

        elapsed = (perf_counter() - start) * 1000

        return BatchEmbeddingResult(
            vectors=vectors,
            dimensions=self.provider.dimensions,
            count=len(texts),
            model_name=self.provider.model_name,
            execution_time_ms=elapsed,
        )

    def unload(self) -> None:

        self.provider.unload()

    def __enter__(self):

        self.load()
        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:

        self.unload()