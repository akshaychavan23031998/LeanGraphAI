"""Embedding module public exports."""

from .base import BaseEmbeddingProvider

from .engine import (
    BatchEmbeddingResult,
    EmbeddingEngine,
    EmbeddingResult,
)

from .sentence_transformer import (
    SentenceTransformerProvider,
)

from .similarity import (
    cosine_similarity,
    dot_product,
    euclidean_distance,
)


__all__ = [
    "BaseEmbeddingProvider",
    "EmbeddingEngine",
    "EmbeddingResult",
    "BatchEmbeddingResult",
    "SentenceTransformerProvider",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
]