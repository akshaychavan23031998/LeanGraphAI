"""Schemas for grounded retrieval-augmented generation."""

from dataclasses import dataclass, field
from typing import Literal

from leangraph_ai.models import (
    ChatMessage,
    GenerationMetrics,
)

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)


RAGMode = Literal[
    "auto",
    "extractive",
    "generate",
]


ExecutionRoute = Literal[
    "metadata",
    "extractive",
    "deterministic",
    "generate",
    "abstain",
]


@dataclass(slots=True)
class RAGRequest:
    query: str

    mode: RAGMode = "auto"

    model_role: str | None = None

    document_ids: list[str] | None = None

    top_k: int | None = None

    min_similarity: float | None = None


@dataclass(frozen=True, slots=True)
class RouteDecision:
    route: ExecutionRoute

    reason: str

    metadata_action: str | None = None


@dataclass(slots=True)
class ContextPackage:
    messages: list[ChatMessage]

    evidence: list[Evidence]

    prompt_bytes: int

    omitted_chunks: int = 0


@dataclass(slots=True)
class RAGMetrics:
    execution_time_ms: float = 0.0

    retrieval_time_ms: float = 0.0

    context_build_time_ms: float = 0.0

    embedding_calls: int = 0

    vector_store_queries: int = 0

    generative_llm_calls: int = 0

    prompt_bytes: int = 0

    evidence_chunks: int = 0

    context_chunks: int = 0

    available_ram_gb: float | None = None

    generation: GenerationMetrics | None = None

    # Intelligent RAG quality metrics

    reranking_time_ms: float = 0.0

    passage_selection_time_ms: float = 0.0

    fact_extraction_time_ms: float = 0.0

    validation_time_ms: float = 0.0

    @property
    def total_tokens(self) -> int:

        if self.generation is None:
            return 0

        return self.generation.total_tokens


@dataclass(slots=True)
class RAGResponse:
    query: str

    answer: str

    route: ExecutionRoute

    reason: str

    corpus_version: int

    citations: list[Citation] = field(
        default_factory=list
    )

    evidence: list[Evidence] = field(
        default_factory=list
    )

    model: str | None = None

    provider: str | None = None

    retrieval_source: str | None = None

    citation_status: str = "not_applicable"

    metrics: RAGMetrics = field(
        default_factory=RAGMetrics
    )

    # Intelligent RAG answer-support validation

    validation_status: str = "not_applicable"