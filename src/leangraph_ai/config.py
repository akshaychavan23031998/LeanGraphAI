"""Central configuration for LeanGraphAI."""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class EmbeddingConfig:
    """Configuration for embedding generation."""

    model_name: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    device: str = "cpu"
    batch_size: int = 8
    num_threads: int = 2
    normalize_embeddings: bool = True
    local_files_only: bool = True


@dataclass(frozen=True, slots=True)
class ResourceConfig:
    """Resource limits for controlled execution."""

    max_concurrent_inference: int = 1
    min_available_ram_gb: float = 3.0
    max_ram_usage_percent: float = 80.0


@dataclass(frozen=True, slots=True)
class StorageConfig:
    """Configuration for local persistent storage."""

    data_dir: Path = Path.home() / ".leangraph-ai"

    @property
    def vector_db_dir(self) -> Path:
        return self.data_dir / "vector_db"

    @property
    def graph_db_dir(self) -> Path:
        return self.data_dir / "graph_db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"


@dataclass(frozen=True, slots=True)
class LLMConfig:
    """Default local generative model configuration."""

    provider: str = "ollama"
    base_url: str = "http://127.0.0.1:11434"

    fast_model: str = "qwen2.5-coder:1.5b"
    reasoning_model: str = "qwen2.5-coder:3b"

    context_length: int = 4096
    max_output_tokens: int = 256
    temperature: float = 0.0
    keep_alive: int = 0
    allow_cloud: bool = False

@dataclass(frozen=True, slots=True)
class VectorStoreConfig:
    """Configuration for persistent vector storage."""

    persist_directory: Path = (
        Path.home()
        / ".leangraph-ai"
        / "vector_db"
    )

    collection_name: str = "leangraph_documents"

    distance_metric: str = "cosine"

    default_top_k: int = 5

    max_batch_size: int = 256

    hnsw_num_threads: int = 2


@dataclass(frozen=True, slots=True)
class SearchConfig:
    """Configuration for semantic retrieval."""

    top_k: int = 5

    min_similarity: float = 0.25

    candidate_multiplier: int = 3

    max_candidates: int = 100


@dataclass(frozen=True, slots=True)
class CacheConfig:
    """Configuration for persistent retrieval caching."""

    enabled: bool = True

    exact_cache_enabled: bool = True

    semantic_cache_enabled: bool = False

    semantic_similarity_threshold: float = 0.97

    ttl_seconds: int = 3600

    max_entries: int = 1000

    semantic_scan_limit: int = 256

    database_path: Path = (
        Path.home()
        / ".leangraph-ai"
        / "cache"
        / "retrieval_cache.sqlite3"
    )


@dataclass(frozen=True, slots=True)
class CacheConfig:
    """Configuration for persistent retrieval caching."""

    enabled: bool = True

    exact_cache_enabled: bool = True

    semantic_cache_enabled: bool = False

    semantic_similarity_threshold: float = 0.97

    ttl_seconds: int = 3600

    max_entries: int = 1000

    semantic_scan_limit: int = 256

    database_path: Path = (
        Path.home()
        / ".leangraph-ai"
        / "cache"
        / "retrieval_cache.sqlite3"
    )

    memory_cache_enabled: bool = True

    memory_cache_max_entries: int = 128

    memory_cache_max_bytes: int = 16 * 1024 * 1024            