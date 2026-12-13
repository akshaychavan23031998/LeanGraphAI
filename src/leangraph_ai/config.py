"""Central configuration for LeanGraphAI."""

from dataclasses import dataclass, field
import os
from pathlib import Path


DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"


def _ollama_url() -> str:
    """Return the explicit Ollama endpoint override or the local default."""

    return os.environ.get("LEANGRAPH_OLLAMA_URL", DEFAULT_OLLAMA_URL)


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

    base_url: str = field(default_factory=_ollama_url)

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

    memory_cache_enabled: bool = True

    memory_cache_max_entries: int = 128

    memory_cache_max_bytes: int = 16 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class DocumentConfig:
    """Configuration for local document processing."""

    max_file_size_mb: int = 25

    max_pages: int = 300

    max_extracted_characters: int = 2_000_000

    max_documents: int = 100

    max_chunks_per_document: int = 2000

    chunk_size_tokens: int = 200

    chunk_overlap_tokens: int = 40

    embedding_max_sequence_length: int = 256

    tokenizer_model: str = (
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    tokenizer_revision: str = (
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
    )

    local_files_only: bool = True

    registry_path: Path = (
        Path.home()
        / ".leangraph-ai"
        / "documents"
        / "registry.sqlite3"
    )


@dataclass(frozen=True, slots=True)
class IndexConfig:
    """Configuration for persistent document indexing."""

    registry_path: Path = (
        Path.home()
        / ".leangraph-ai"
        / "indexing"
        / "registry.sqlite3"
    )

    collection_name: str = "leangraph_pdf_documents"

    max_indexed_documents: int = 100

    max_indexed_chunks: int = 10000

    indexing_batch_size: int = 32

    default_top_k: int = 8

    min_similarity: float = 0.25


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Configuration for local language model execution."""

    base_url: str = field(default_factory=_ollama_url)

    default_model: str = "qwen2.5-coder:1.5b"

    context_length: int = 4096

    max_output_tokens: int = 256

    temperature: float = 0.0

    keep_alive: int = 0

    timeout_seconds: int = 180

    num_threads: int = 2

    min_available_ram_gb: float = 3.0

    max_ram_usage_percent: float = 80.0

    allow_cloud: bool = False


@dataclass(frozen=True, slots=True)
class RAGConfig:
    """Configuration for evidence-aware RAG execution."""

    default_mode: str = "auto"

    default_model_role: str = "fast"

    generation_enabled: bool = True

    retrieval_top_k: int = 8

    min_similarity: float = 0.25

    max_context_chunks: int = 5

    max_prompt_bytes: int = 3200

    context_length: int = 4096

    max_output_tokens: int = 256

    prompt_overhead_reserve: int = 256

    min_available_ram_gb: float = 3.0

    max_ram_usage_percent: float = 80.0

    fallback_to_evidence: bool = True


@dataclass(frozen=True, slots=True)
class IntelligentRAGConfig(RAGConfig):
    """Configuration for strict evidence-aware execution."""

    trusted_scope: str | None = None

    deterministic_enabled: bool = True

    hybrid_reranking_enabled: bool = True

    precise_passages_enabled: bool = True

    abstain_on_unresolved_scoped_fact: bool = True

    # Opt-in pilot: independently provable scoped claims only.
    verified_claim_recovery: bool = False

    # Auto-only, active-catalog-checked deterministic publication.
    proof_first_enabled: bool = False

    # Opt-in bounded adjacent-sentence windows for non-proof generation.
    context_windows_enabled: bool = False

    # Add content-free status diagnostics without changing routing decisions.
    detailed_inference_enabled: bool = False

    # Bounded active-catalog proof recovery in explicitly authorized Auto QA.
    generalized_proofs_enabled: bool = False

    # Only normalize complete, independently proven statements with citations.
    generated_equivalence_enabled: bool = False


@dataclass(frozen=True, slots=True)
class GraphConfig:
    """Resource limits for local knowledge graph storage."""

    max_nodes: int = 10_000

    max_edges: int = 30_000

    max_aliases_per_node: int = 32

    max_evidence_per_record: int = 64

    max_total_evidence_bytes: int = 64 * 1024 * 1024

    max_description_characters: int = 4096
