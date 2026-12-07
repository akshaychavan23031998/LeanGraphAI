"""Bounded, append-only graph ingestion contracts."""
from dataclasses import dataclass, field
from .schemas import ExtractionConfig, validate_integer
from leangraph_ai.graph.schemas import GraphStats, validate_text
from leangraph_ai.exceptions import GraphStoreError


@dataclass(frozen=True, slots=True)
class IngestionConfig:
    namespace: str = "default"
    max_chunks: int = 2000
    max_total_characters: int = 2_000_000
    max_mentions: int = 10000
    max_relationships: int = 10000
    extraction: ExtractionConfig = field(default_factory=ExtractionConfig)

    def __post_init__(self):
        if validate_text(self.namespace, "namespace") != self.namespace:
            raise GraphStoreError("Namespace must be trimmed.")
        for name in ("max_chunks", "max_total_characters", "max_mentions", "max_relationships"):
            validate_integer(getattr(self, name), name, minimum=1)
        if not isinstance(self.extraction, ExtractionConfig) or self.extraction.allow_llm:
            raise GraphStoreError("Ingestion requires a non-LLM extraction configuration.")


@dataclass(frozen=True, slots=True)
class IngestionResult:
    document_id: str
    document_version: int
    chunks_processed: int
    entity_mentions: int
    relationship_candidates: int
    distinct_nodes: int
    distinct_edges: int
    before: GraphStats
    after: GraphStats
    execution_time_ms: float
    warnings: tuple[str, ...] = ()
