"""Schemas for semantic retrieval."""

from dataclasses import dataclass, field
from typing import Any, Literal

from leangraph_ai.vector_store import SearchResult


SearchSource = Literal[
    "vector_store",
    "exact_cache",
    "semantic_cache",
]


@dataclass(slots=True)
class SearchRequest:
    """Configuration for one search request."""

    query: str

    top_k: int = 5

    min_similarity: float = 0.25

    where: dict[str, Any] | None = None

    allow_semantic_cache: bool = False


@dataclass(slots=True)
class SearchMetrics:
    """Measured execution information."""

    execution_time_ms: float = 0.0

    embedding_calls: int = 0

    vector_store_queries: int = 0

    cache_hit: bool = False

    cache_similarity: float | None = None

    candidates_retrieved: int = 0

    results_returned: int = 0

    generative_llm_calls: int = 0


@dataclass(slots=True)
class SearchResponse:
    """Final semantic retrieval response."""

    query: str

    results: list[SearchResult]

    source: SearchSource = "vector_store"

    metrics: SearchMetrics = field(
        default_factory=SearchMetrics
    )

    approximate: bool = False