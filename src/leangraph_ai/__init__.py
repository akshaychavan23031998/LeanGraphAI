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
    "LeanGraphAI",
    "SDKConfig",
    "DocumentInput",
    "ModelSpec",
    "SDKError",
]


# Keep the historical import and no-argument CLI lightweight. SDK imports are
# explicit and lazy; there is no runtime/worker initialization on import.
_SDK_EXPORTS = frozenset({"LeanGraphAI", "SDKConfig", "DocumentInput", "ModelSpec", "SDKError"})


def __getattr__(name):
    if name in _SDK_EXPORTS:
        from . import sdk

        value = getattr(sdk, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | _SDK_EXPORTS)
