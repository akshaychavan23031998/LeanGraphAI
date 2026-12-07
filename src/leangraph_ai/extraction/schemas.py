"""Validated schemas for knowledge extraction."""

import math

from dataclasses import dataclass, field

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.schemas import (
    ENTITY_TYPES,
    EntityType,
    GraphEvidence,
    normalize_name,
    stable_id,
    validate_text,
)
from leangraph_ai.retrieval.citations import Citation


def validate_integer(
    value: int,
    name: str,
    minimum: int = 0,
) -> None:

    if type(value) is not int or value < minimum:
        raise GraphStoreError(
            f"{name} must be an integer >= {minimum}."
        )


def validate_confidence(value: float) -> None:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not 0 <= value <= 1
        or not math.isfinite(value)
    ):
        raise GraphStoreError(
            "Confidence must be between 0 and 1."
        )


@dataclass(frozen=True, slots=True)
class ExtractionConfig:
    """Resource limits for individual extraction requests."""

    max_chunk_characters: int = 20_000
    max_entities_per_chunk: int = 64
    max_relationships_per_chunk: int = 64
    max_mention_characters: int = 256
    max_evidence_characters: int = 2000
    allow_llm: bool = False

    def __post_init__(self):

        for name in (
            "max_chunk_characters",
            "max_entities_per_chunk",
            "max_relationships_per_chunk",
            "max_mention_characters",
            "max_evidence_characters",
        ):
            validate_integer(
                getattr(self, name),
                name,
                minimum=1,
            )

        if type(self.allow_llm) is not bool:
            raise GraphStoreError(
                "allow_llm must be a boolean."
            )


@dataclass(frozen=True, slots=True)
class SourceSpan:
    """Exact character span relative to one document chunk."""

    start: int
    end: int

    def __post_init__(self):

        validate_integer(self.start, "start")
        validate_integer(self.end, "end", minimum=1)

        if self.end <= self.start:
            raise GraphStoreError(
                "Span end must be greater than start."
            )

    @property
    def length(self) -> int:
        return self.end - self.start

    def extract(self, text: str) -> str:

        if not isinstance(text, str):
            raise GraphStoreError(
                "Source text must be a string."
            )

        if self.end > len(text):
            raise GraphStoreError(
                "Span exceeds source text boundaries."
            )

        return text[self.start:self.end]

    def contains(self, other: "SourceSpan") -> bool:

        return (
            self.start <= other.start
            and self.end >= other.end
        )


@dataclass(frozen=True, slots=True)
class ExtractionRequest:
    """A bounded extraction request for one document chunk."""

    chunk: DocumentChunk

    namespace: str = "default"

    config: ExtractionConfig = field(
        default_factory=ExtractionConfig
    )

    def __post_init__(self):

        if not isinstance(self.chunk, DocumentChunk):
            raise GraphStoreError(
                "Expected a DocumentChunk."
            )

        if not isinstance(
            self.config,
            ExtractionConfig,
        ):
            raise GraphStoreError(
                "Expected an ExtractionConfig."
            )

        namespace = validate_text(
            self.namespace,
            "namespace",
        )

        if namespace != self.namespace:
            raise GraphStoreError(
                "Namespace must not contain surrounding whitespace."
            )

        chunk = self.chunk

        for name in (
            "id",
            "document_id",
            "content_hash",
            "filename",
        ):
            validate_text(
                getattr(chunk, name),
                name,
            )

        validate_integer(
            chunk.document_version,
            "document_version",
            minimum=1,
        )

        validate_integer(
            chunk.page_number,
            "page_number",
            minimum=1,
        )

        validate_integer(
            chunk.chunk_index,
            "chunk_index",
        )

        validate_integer(
            chunk.token_count,
            "token_count",
        )

        validate_integer(
            chunk.start_char,
            "start_char",
        )

        validate_integer(
            chunk.end_char,
            "end_char",
            minimum=1,
        )

        if not isinstance(chunk.text, str):
            raise GraphStoreError(
                "Chunk text must be a string."
            )

        if not chunk.text.strip():
            raise GraphStoreError(
                "Chunk text cannot be empty."
            )

        if len(chunk.text) > self.config.max_chunk_characters:
            raise GraphStoreError(
                "Chunk character limit exceeded."
            )

        if (
            chunk.end_char - chunk.start_char
            != len(chunk.text)
        ):
            raise GraphStoreError(
                "Chunk text length does not match source offsets."
            )

    def build_evidence(
        self,
        span: SourceSpan,
        citation_id: str = "E1",
    ) -> GraphEvidence:

        if not isinstance(span, SourceSpan):
            raise GraphStoreError(
                "Expected a SourceSpan."
            )

        validate_text(citation_id, "citation_id")

        if (
            span.length
            > self.config.max_evidence_characters
        ):
            raise GraphStoreError(
                "Evidence character limit exceeded."
            )

        text = span.extract(self.chunk.text)

        citation = Citation(
            citation_id=citation_id,
            document_id=self.chunk.document_id,
            filename=self.chunk.filename,
            page_number=self.chunk.page_number,
            document_version=self.chunk.document_version,
            content_hash=self.chunk.content_hash,
            chunk_id=self.chunk.id,
            start_char=self.chunk.start_char + span.start,
            end_char=self.chunk.start_char + span.end,
        )

        return GraphEvidence(
            citation=citation,
            text=text,
        )


@dataclass(frozen=True, slots=True)
class EntityMention:
    """An entity occurrence, not a resolved graph entity."""

    mention_id: str
    text: str
    entity_type: EntityType
    span: SourceSpan
    confidence: float = 1.0

    def __post_init__(self):

        validate_text(
            self.mention_id,
            "mention_id",
        )

        validate_text(
            self.text,
            "mention text",
        )

        if (
            not isinstance(self.entity_type, str)
            or self.entity_type not in ENTITY_TYPES
        ):
            raise GraphStoreError(
                "Unsupported entity type."
            )

        if not isinstance(self.span, SourceSpan):
            raise GraphStoreError(
                "Expected a SourceSpan."
            )

        if len(self.text) != self.span.length:
            raise GraphStoreError(
                "Mention length does not match its span."
            )

        validate_confidence(self.confidence)

    @classmethod
    def create(
        cls,
        request: ExtractionRequest,
        span: SourceSpan,
        entity_type: EntityType,
        confidence: float = 1.0,
    ) -> "EntityMention":

        if (
            span.length
            > request.config.max_mention_characters
        ):
            raise GraphStoreError(
                "Entity mention character limit exceeded."
            )

        text = span.extract(request.chunk.text)

        evidence = request.build_evidence(span)

        mention_id = stable_id(
            "mention",
            request.namespace,
            evidence.evidence_id,
            entity_type,
        )

        return cls(
            mention_id=mention_id,
            text=text,
            entity_type=entity_type,
            span=span,
            confidence=confidence,
        )


@dataclass(frozen=True, slots=True)
class RelationshipCandidate:
    """A proposed relationship supported by a source span."""

    relationship_id: str
    subject_mention_id: str
    predicate: str
    object_mention_id: str
    evidence_span: SourceSpan
    evidence: GraphEvidence
    confidence: float = 1.0

    def __post_init__(self):

        for name in (
            "relationship_id",
            "subject_mention_id",
            "object_mention_id",
            "predicate",
        ):
            validate_text(
                getattr(self, name),
                name,
            )

        expected = "_".join(
            normalize_name(self.predicate).split()
        )

        if expected != self.predicate:
            raise GraphStoreError(
                "Relationship predicate must be canonical."
            )

        if not isinstance(
            self.evidence_span,
            SourceSpan,
        ):
            raise GraphStoreError(
                "Expected an evidence SourceSpan."
            )

        if not isinstance(
            self.evidence,
            GraphEvidence,
        ):
            raise GraphStoreError(
                "Relationship requires GraphEvidence."
            )

        if (
            len(self.evidence.text)
            != self.evidence_span.length
        ):
            raise GraphStoreError(
                "Relationship evidence length mismatch."
            )

        validate_confidence(self.confidence)

    @classmethod
    def create(
        cls,
        request: ExtractionRequest,
        subject: EntityMention,
        predicate: str,
        object: EntityMention,
        evidence_span: SourceSpan,
        confidence: float = 1.0,
        citation_id: str = "E1",
    ) -> "RelationshipCandidate":

        predicate = "_".join(
            normalize_name(predicate).split()
        )

        if not (
            evidence_span.contains(subject.span)
            and evidence_span.contains(object.span)
        ):
            raise GraphStoreError(
                "Relationship evidence must contain both mentions."
            )

        evidence = request.build_evidence(
            evidence_span,
            citation_id,
        )

        relationship_id = stable_id(
            "candidate",
            request.namespace,
            subject.mention_id,
            predicate,
            object.mention_id,
            evidence.evidence_id,
        )

        return cls(
            relationship_id=relationship_id,
            subject_mention_id=subject.mention_id,
            predicate=predicate,
            object_mention_id=object.mention_id,
            evidence_span=evidence_span,
            evidence=evidence,
            confidence=confidence,
        )


@dataclass(frozen=True, slots=True)
class ExtractionMetrics:
    """Measured extraction resource consumption."""

    execution_time_ms: float = 0.0
    embedding_calls: int = 0
    vector_store_queries: int = 0
    generative_llm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self):

        value = self.execution_time_ms

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or value < 0
            or not math.isfinite(value)
        ):
            raise GraphStoreError(
                "Invalid extraction execution time."
            )

        for name in (
            "embedding_calls",
            "vector_store_queries",
            "generative_llm_calls",
            "input_tokens",
            "output_tokens",
        ):
            validate_integer(
                getattr(self, name),
                name,
            )

        if (
            self.generative_llm_calls == 0
            and self.total_tokens != 0
        ):
            raise GraphStoreError(
                "Generation tokens require an LLM call."
            )

    @property
    def total_tokens(self) -> int:

        return self.input_tokens + self.output_tokens


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Validated extraction output for one source chunk."""

    request: ExtractionRequest
    provider: str

    entities: tuple[EntityMention, ...] = ()

    relationships: tuple[
        RelationshipCandidate, ...
    ] = ()

    metrics: ExtractionMetrics = field(
        default_factory=ExtractionMetrics
    )

    warnings: tuple[str, ...] = ()

    def __post_init__(self):

        if not isinstance(
            self.request,
            ExtractionRequest,
        ):
            raise GraphStoreError(
                "Expected an ExtractionRequest."
            )

        validate_text(self.provider, "provider")

        if (
            not isinstance(self.entities, tuple)
            or not isinstance(self.relationships, tuple)
        ):
            raise GraphStoreError(
                "Extraction records must be tuples."
            )

        if not isinstance(
            self.metrics,
            ExtractionMetrics,
        ):
            raise GraphStoreError(
                "Expected ExtractionMetrics."
            )

        if not isinstance(self.warnings, tuple):
            raise GraphStoreError(
                "Warnings must be a tuple."
            )

        for warning in self.warnings:
            validate_text(warning, "warning")

        request = self.request

        if (
            len(self.entities)
            > request.config.max_entities_per_chunk
        ):
            raise GraphStoreError(
                "Entity extraction limit exceeded."
            )

        if (
            len(self.relationships)
            > request.config.max_relationships_per_chunk
        ):
            raise GraphStoreError(
                "Relationship extraction limit exceeded."
            )

        if (
            not request.config.allow_llm
            and self.metrics.generative_llm_calls > 0
        ):
            raise GraphStoreError(
                "LLM extraction is disabled."
            )

        entity_map = {}

        for entity in self.entities:

            if not isinstance(entity, EntityMention):
                raise GraphStoreError(
                    "Invalid entity mention."
                )

            expected = EntityMention.create(
                request,
                entity.span,
                entity.entity_type,
                entity.confidence,
            )

            if entity != expected:
                raise GraphStoreError(
                    "Entity mention does not match source."
                )

            if entity.mention_id in entity_map:
                raise GraphStoreError(
                    "Duplicate entity mention."
                )

            entity_map[entity.mention_id] = entity

        relationship_ids = set()

        for relationship in self.relationships:

            if not isinstance(
                relationship,
                RelationshipCandidate,
            ):
                raise GraphStoreError(
                    "Invalid relationship candidate."
                )

            subject = entity_map.get(
                relationship.subject_mention_id
            )

            object = entity_map.get(
                relationship.object_mention_id
            )

            if subject is None or object is None:
                raise GraphStoreError(
                    "Relationship references an unknown mention."
                )

            expected = RelationshipCandidate.create(
                request=request,
                subject=subject,
                predicate=relationship.predicate,
                object=object,
                evidence_span=relationship.evidence_span,
                confidence=relationship.confidence,
                citation_id=(
                    relationship.evidence.citation.citation_id
                ),
            )

            if relationship != expected:
                raise GraphStoreError(
                    "Relationship evidence does not match source."
                )

            if (
                relationship.relationship_id
                in relationship_ids
            ):
                raise GraphStoreError(
                    "Duplicate relationship candidate."
                )

            relationship_ids.add(
                relationship.relationship_id
            )

    @property
    def entity_count(self) -> int:

        return len(self.entities)

    @property
    def relationship_count(self) -> int:

        return len(self.relationships)