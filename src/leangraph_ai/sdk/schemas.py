"""Public SDK input and output contracts.

Stable typed top-level fields; additive internal diagnostics are retained as
JSON values. to_dict() serializes only fields actually returned by the engine.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from leangraph_ai.runtime.contracts import ModelInput

Mode = Literal['auto', 'vector', 'graph', 'hybrid']


class SDKConfig(BaseModel):
    """Safe per-client defaults. Generation and history remain per-call opt-ins."""

    model_config = ConfigDict(extra='forbid', frozen=True, strict=True, allow_inf_nan=False)
    default_mode: Mode = 'auto'
    search_top_k: int = Field(default=8, ge=1, le=20)
    search_min_similarity: float = Field(default=0.25, ge=-1, le=1)


@dataclass(frozen=True, slots=True)
class DocumentInput:
    """A local PDF path or immutable PDF bytes (bytes require a filename)."""

    source: str | Path | bytes
    filename: str | None = None


class ModelSpec(ModelInput):
    model_config = ConfigDict(extra='forbid', frozen=True, str_strip_whitespace=True)


class ResultModel(BaseModel):
    model_config = ConfigDict(extra='allow', frozen=True, strict=True, allow_inf_nan=False)
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)

    def to_dict(self) -> dict[str, JsonValue]:
        """JSON-compatible result, retaining returned diagnostics without inventing fields."""
        return self.model_dump(mode='json', exclude_unset=True)


class DocumentInfo(ResultModel):
    id: str
    filename: str
    sha256: str
    size: int
    version: int
    updated_at: float
    pages: int
    chunks: int
    engine_document_id: str


class DocumentResult(ResultModel):
    revision: int
    documents: list[DocumentInfo]


class StatusResult(ResultModel):
    workspace_revision: int
    document_count: int
    model_count: int
    worker_running: bool
    local_only: bool
    generation_default: bool
    history_default: bool


class Citation(ResultModel):
    citation_id: str
    document_id: str
    filename: str
    page_number: int
    document_version: int
    content_hash: str
    chunk_id: str
    start_char: int
    end_char: int


class Evidence(ResultModel):
    text: str
    citation: Citation
    channels: list[str]
    similarity: float | None
    supports_answer: bool


class RetrievedEvidence(ResultModel):
    text: str
    citation: Citation
    similarity: float


class PathNode(ResultModel):
    entity_id: str
    name: str
    entity_type: str


class PathEdge(ResultModel):
    edge_id: str
    source_id: str
    target_id: str
    predicate: str
    direction: str


class GraphPath(ResultModel):
    nodes: list[PathNode]
    edges: list[PathEdge]
    hops: int


class AnswerResult(ResultModel):
    question: str
    mode: Mode
    status: str
    answer: str
    reason: str
    evidence: list[Evidence]
    citations: list[Citation]
    paths: list[GraphPath]
    elapsed_ms: float
    embedding_calls: int
    vector_queries: int
    llm_calls: int
    tokens: int
    graph_searches: int
    literal_scan_chunks: int
    graph_expansions: int = 0
    graph_edges_examined: int = 0
    selected_route: str = ''
    fallback_attempted: bool = False
    fallback_reason: str = ''
    vector_source: str | None = None
    inference_events: list[str] = Field(default_factory=list)
    inference_events_dropped: int = 0
    trace: dict[str, JsonValue] | None = None
    workspace_revision: int | None = None
    history_saved: bool | None = None


class SearchMetrics(ResultModel):
    execution_time_ms: float
    embedding_calls: int
    vector_store_queries: int
    cache_hit: bool
    cache_similarity: float | None
    candidates_retrieved: int
    results_returned: int
    generative_llm_calls: int


class RetrievalResult(ResultModel):
    query: str
    evidence: list[RetrievedEvidence]
    source: str
    corpus_version: int
    metrics: SearchMetrics
    approximate: bool


class SearchResult(ResultModel):
    """Existing Inspector retrieval: deterministic answer plus diagnostic search."""

    workspace_revision: int
    retrieval: RetrievalResult | None
    answer: AnswerResult
    diagnostics: list[dict[str, JsonValue]]
    answer_retrieval: list[RetrievalResult]
    pipeline_events: list[JsonValue]
    diagnostic_pipeline_events: list[JsonValue]
    dropped_events: int


class GraphNode(ResultModel):
    entity_id: str
    name: str
    entity_type: str
    namespace: str
    aliases: list[str]
    description: str
    # Graph projections omit evidence; detail operations return it.
    evidence: list[dict[str, JsonValue]] | None = None


class GraphEdge(ResultModel):
    edge_id: str
    source_id: str
    target_id: str
    predicate: str
    namespace: str
    # Graph projections omit evidence; detail operations return it.
    evidence: list[dict[str, JsonValue]] | None = None
    confidence: float


class GraphResult(ResultModel):
    workspace_revision: int
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    truncated: bool


class GraphStats(ResultModel):
    workspace_revision: int
    node_count: int
    edge_count: int
    evidence_count: int
    chunk_count: int


class TraverseResult(ResultModel):
    workspace_revision: int
    paths: list[GraphPath]
    complete: bool
    stop_reason: str | None
    expansions: int
    edges_examined: int


class InspectorOverview(ResultModel):
    workspace_revision: int
    documents: list[DocumentInfo]
    stats: dict[str, JsonValue]
    collection: dict[str, JsonValue] | None
    warnings: list[JsonValue]
    processing: dict[str, JsonValue] | None


class SourcePage(ResultModel):
    workspace_revision: int
    page_number: int
    characters: int
    offset: int
    text: str
    next_offset: int | None
    empty: bool


class InspectorPage(ResultModel):
    workspace_revision: int
    items: list[dict[str, JsonValue]]
    total: int
    offset: int
    next_offset: int | None


class ChunkResult(ResultModel):
    workspace_revision: int
    id: str
    document_id: str
    text: str
    page_number: int
    start_char: int
    end_char: int


class EmbeddingResult(ResultModel):
    workspace_revision: int
    record_id: str
    chunk_id: str
    metadata: dict[str, JsonValue]
    model: str
    dimensions: int
    collection: str
    distance_metric: str
    embedding: list[float]
    l2_norm: float
    float32_bytes: int


class ModelRegistration(ResultModel):
    name: str
    provider: str
    role: str
    enabled: bool
    priority: int


class ModelInfo(ResultModel):
    name: str
    provider: str
    size_bytes: int
    digest: str
    parameter_size: str
    quantization_level: str
    family: str


class ToolDefinition(ResultModel):
    name: str
    description: str
    parameters: dict[str, JsonValue]


class ToolInfo(ResultModel):
    type: str
    function: ToolDefinition


class ToolResult(ResultModel):
    name: str
    status: str
    output: JsonValue
    elapsed_ms: float
    error: str
    output_json: str | None = None


class AgentObservation(ResultModel):
    step_id: str
    tool: str
    status: str
    output_json: str | None
    elapsed_ms: float
    fallback: bool
    output: JsonValue


class AgentResult(ResultModel):
    status: str
    reason: str
    observations: list[AgentObservation]
    tool_calls: int
    replans: int
    planning_calls: int
    planning_tokens: int
    elapsed_ms: float
    proposal: str | None
    planning_usage_known: bool
    outputs: dict[str, JsonValue]
    document_metrics: dict[str, int]


class EvaluationResult(ResultModel):
    schema_version: int
    run_id: str
    dataset_id: str
    dataset_fingerprint: str
    profile: str
    split: str
    rounds: int
    k: int
    summary: dict[str, JsonValue]
    comparison: dict[str, JsonValue] | None = None
