"""LeanGraphAI: resource-efficient document intelligence."""

from importlib.metadata import PackageNotFoundError, version

from .embeddings import (
    BaseEmbeddingProvider,
    BatchEmbeddingResult,
    EmbeddingEngine,
    EmbeddingResult,
    SentenceTransformerProvider,
    cosine_similarity,
    dot_product,
    euclidean_distance,
)

try:
    __version__ = version("leangraph-ai")
except PackageNotFoundError:
    __version__ = "0.1.0"


def main() -> None:

    print(f"LeanGraphAI v{__version__}")
    print("Less compute. Connected knowledge.")


__all__ = [
    "__version__",
    "main",
    "BaseEmbeddingProvider",
    "EmbeddingEngine",
    "EmbeddingResult",
    "BatchEmbeddingResult",
    "SentenceTransformerProvider",
    "cosine_similarity",
    "dot_product",
    "euclidean_distance",
]