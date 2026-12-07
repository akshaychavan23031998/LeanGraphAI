"""Read-only, source-validated entity resolution contracts."""
from dataclasses import dataclass, field
from typing import Literal

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction.schemas import (
    EntityMention, ExtractionRequest, ExtractionMetrics,
    validate_integer, validate_confidence,
)
from leangraph_ai.graph.schemas import GraphNode, normalize_name, validate_text

MatchMethod = Literal["exact", "alias", "similarity", "context"]
ResolutionStatus = Literal["matched", "ambiguous", "unresolved"]


@dataclass(frozen=True, slots=True)
class ResolutionConfig:
    max_candidates: int = 64
    allow_aliases: bool = True
    allow_similarity: bool = False
    allow_context: bool = False

    def __post_init__(self):
        validate_integer(self.max_candidates, "max_candidates", 1)
        if self.max_candidates > 512:
            raise GraphStoreError("Candidate limit exceeds 512.")
        for name in ("allow_aliases", "allow_similarity", "allow_context"):
            if type(getattr(self, name)) is not bool:
                raise GraphStoreError(f"{name} must be boolean.")


@dataclass(frozen=True, slots=True)
class ResolutionRequest:
    source: ExtractionRequest
    mention: EntityMention
    candidates: tuple[GraphNode, ...] = ()
    config: ResolutionConfig = field(default_factory=ResolutionConfig)

    def __post_init__(self):
        if not isinstance(self.source, ExtractionRequest):
            raise GraphStoreError("Expected ExtractionRequest.")
        if not isinstance(self.mention, EntityMention):
            raise GraphStoreError("Expected EntityMention.")
        if not isinstance(self.config, ResolutionConfig):
            raise GraphStoreError("Expected ResolutionConfig.")
        expected = EntityMention.create(
            self.source, self.mention.span, self.mention.entity_type,
            self.mention.confidence,
        )
        if expected != self.mention:
            raise GraphStoreError("Mention does not match source.")
        if not isinstance(self.candidates, tuple):
            raise GraphStoreError("Candidates must be a tuple.")
        if len(self.candidates) > self.config.max_candidates:
            raise GraphStoreError("Candidate limit exceeded; do not truncate silently.")
        seen = set()
        candidate_characters = 0
        for node in self.candidates:
            if not isinstance(node, GraphNode):
                raise GraphStoreError("Expected GraphNode candidate.")
            if node.namespace != self.source.namespace:
                raise GraphStoreError("Cross-namespace candidate.")
            if node.entity_type != self.mention.entity_type:
                raise GraphStoreError("Candidate type mismatch.")
            if len(node.aliases) > 64:
                raise GraphStoreError("Resolution candidate alias limit exceeds 64.")
            candidate_characters += len(node.name) + sum(map(len, node.aliases))
            if candidate_characters > 262_144:
                raise GraphStoreError("Resolution candidate name character budget exceeded.")
            if node.entity_id in seen:
                raise GraphStoreError("Duplicate candidate identity.")
            seen.add(node.entity_id)

    @property
    def evidence(self):
        return self.source.build_evidence(self.mention.span)


@dataclass(frozen=True, slots=True)
class ResolutionCandidate:
    entity_id: str
    method: MatchMethod
    score: float

    def __post_init__(self):
        validate_text(self.entity_id, "entity_id")
        if self.method not in ("exact", "alias", "similarity", "context"):
            raise GraphStoreError("Unsupported match method.")
        validate_confidence(self.score)


@dataclass(frozen=True, slots=True)
class ResolutionResult:
    request: ResolutionRequest
    provider: str
    status: ResolutionStatus
    reason: str
    matches: tuple[ResolutionCandidate, ...] = ()
    selected_entity_id: str | None = None
    metrics: ExtractionMetrics = field(default_factory=ExtractionMetrics)

    def __post_init__(self):
        if not isinstance(self.request, ResolutionRequest):
            raise GraphStoreError("Expected ResolutionRequest.")
        validate_text(self.provider, "provider")
        validate_text(self.reason, "reason")
        if self.status not in ("matched", "ambiguous", "unresolved"):
            raise GraphStoreError("Unsupported resolution status.")
        if not isinstance(self.metrics, ExtractionMetrics):
            raise GraphStoreError("Expected ExtractionMetrics.")
        if any((self.metrics.embedding_calls, self.metrics.vector_store_queries,
                self.metrics.generative_llm_calls, self.metrics.total_tokens)):
            raise GraphStoreError("Foundation supports deterministic resolution only.")
        if not isinstance(self.matches, tuple):
            raise GraphStoreError("Matches must be a tuple.")
        req = self.request
        nodes = {n.entity_id: n for n in req.candidates}
        name = normalize_name(req.mention.text)
        # Independently detect all exact/alias collisions, even if a provider
        # omits a competing candidate from its returned ranking.
        eligible = {}
        for node in req.candidates:
            if node.normalized_name == name:
                eligible[node.entity_id] = "exact"
            elif req.config.allow_aliases and any(
                normalize_name(a) == name for a in node.aliases
            ):
                eligible[node.entity_id] = "alias"
        seen = set()
        for match in self.matches:
            if not isinstance(match, ResolutionCandidate):
                raise GraphStoreError("Invalid resolution candidate.")
            if match.entity_id not in nodes or match.entity_id in seen:
                raise GraphStoreError("Unknown or duplicate match.")
            seen.add(match.entity_id)
            if match.method in ("exact", "alias"):
                if eligible.get(match.entity_id) != match.method or match.score != 1.0:
                    raise GraphStoreError("Unsupported exact or alias claim.")
            elif match.method == "similarity" and not req.config.allow_similarity:
                raise GraphStoreError("Similarity disabled.")
            elif match.method == "context" and not req.config.allow_context:
                raise GraphStoreError("Context disabled.")
        if self.status == "matched":
            if len(eligible) != 1 or self.selected_entity_id not in eligible:
                raise GraphStoreError("Selection requires one unambiguous exact/alias match.")
            if not any(m.entity_id == self.selected_entity_id and
                       m.method == eligible[self.selected_entity_id] for m in self.matches):
                raise GraphStoreError("Selected identity missing from matches.")
        else:
            if self.selected_entity_id is not None:
                raise GraphStoreError("Abstention cannot select an identity.")
            if self.status == "ambiguous" and len(self.matches) < 2:
                raise GraphStoreError("Ambiguity requires at least two matches.")

    @property
    def selected_node(self) -> GraphNode | None:
        return next((n for n in self.request.candidates
                     if n.entity_id == self.selected_entity_id), None)
