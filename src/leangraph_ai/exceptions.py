"""Custom exceptions for LeanGraphAI."""


class LeanGraphAIError(Exception):
    """Base exception for all framework errors."""


class ConfigurationError(LeanGraphAIError):
    """Raised when configuration is invalid."""


class EmbeddingError(LeanGraphAIError):
    """Raised when embedding generation fails."""


class ModelNotFoundError(LeanGraphAIError):
    """Raised when a requested model is unavailable."""


class ModelProviderError(LeanGraphAIError):
    """Raised when an inference provider fails."""


class ResourceLimitError(LeanGraphAIError):
    """Raised when resource limits are exceeded."""


class DocumentProcessingError(LeanGraphAIError):
    """Raised when document processing fails."""


class VectorStoreError(LeanGraphAIError):
    """Raised when vector storage operations fail."""


class GraphStoreError(LeanGraphAIError):
    """Raised when graph operations fail."""


class RetrievalError(LeanGraphAIError):
    """Raised when information retrieval fails."""


class CacheError(LeanGraphAIError):
    """Raised when cache operations fail."""


class CacheCompatibilityError(CacheError):
    """Raised when cached data is incompatible."""