"""Tests for extraction schemas and provider contracts."""

from dataclasses import replace

import pytest

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import GraphStoreError

from leangraph_ai.extraction import (
    BaseExtractionProvider,
    EntityMention,
    ExtractionConfig,
    ExtractionMetrics,
    ExtractionRequest,
    ExtractionResult,
    RelationshipCandidate,
    SourceSpan,
)


TEXT = "The RAG Pipeline uses the Vector Database."


def make_chunk():

    return DocumentChunk(
        id="chunk-1",
        document_id="doc-1",
        document_version=1,
        content_hash="synthetic-hash",
        filename="architecture.pdf",
        page_number=2,
        chunk_index=0,
        start_char=100,
        end_char=100 + len(TEXT),
        token_count=12,
        text=TEXT,
    )


@pytest.fixture
def request_data():

    return ExtractionRequest(
        chunk=make_chunk(),
        namespace="test-project",
    )


@pytest.fixture
def entities(request_data):

    subject = EntityMention.create(
        request_data,
        SourceSpan(4, 16),
        "component",
    )

    object = EntityMention.create(
        request_data,
        SourceSpan(26, 41),
        "database",
    )

    return subject, object


@pytest.fixture
def relationship(request_data, entities):

    return RelationshipCandidate.create(
        request=request_data,
        subject=entities[0],
        predicate="uses",
        object=entities[1],
        evidence_span=SourceSpan(0, len(TEXT)),
    )


def test_default_configuration():

    config = ExtractionConfig()

    assert config.allow_llm is False
    assert config.max_entities_per_chunk == 64
    assert config.max_relationships_per_chunk == 64


@pytest.mark.parametrize(
    "settings",
    [
        {"max_chunk_characters": 0},
        {"max_entities_per_chunk": -1},
        {"max_relationships_per_chunk": True},
        {"max_mention_characters": 0},
        {"max_evidence_characters": 0},
        {"allow_llm": "yes"},
    ],
)
def test_invalid_configuration(settings):

    with pytest.raises(GraphStoreError):
        ExtractionConfig(**settings)


def test_source_span():

    span = SourceSpan(4, 16)

    assert span.length == 12
    assert span.extract(TEXT) == "RAG Pipeline"


@pytest.mark.parametrize(
    "start,end",
    [
        (-1, 5),
        (5, 5),
        (10, 5),
        (0, 0),
        (True, 5),
        (1.5, 5),
    ],
)
def test_invalid_span(start, end):

    with pytest.raises(GraphStoreError):
        SourceSpan(start, end)


def test_span_outside_source():

    with pytest.raises(GraphStoreError):
        SourceSpan(0, 100).extract(TEXT)


def test_span_contains():

    outer = SourceSpan(0, 20)

    assert outer.contains(SourceSpan(4, 16))

    assert not outer.contains(SourceSpan(4, 25))


def test_valid_request(request_data):

    assert request_data.chunk.text == TEXT

    assert request_data.namespace == "test-project"


@pytest.mark.parametrize(
    "changes",
    [
        {"document_version": 0},
        {"page_number": 0},
        {"chunk_index": -1},
        {"start_char": -1},
        {"end_char": 999},
        {"token_count": -1},
        {"filename": ""},
        {"id": ""},
        {"text": ""},
    ],
)
def test_invalid_chunk_metadata(changes):

    with pytest.raises(GraphStoreError):

        ExtractionRequest(
            chunk=replace(
                make_chunk(),
                **changes,
            )
        )


def test_chunk_capacity():

    with pytest.raises(GraphStoreError):

        ExtractionRequest(
            chunk=make_chunk(),
            config=ExtractionConfig(
                max_chunk_characters=10
            ),
        )


def test_evidence_absolute_offsets(request_data):

    evidence = request_data.build_evidence(
        SourceSpan(4, 16)
    )

    assert evidence.text == "RAG Pipeline"

    assert evidence.citation.start_char == 104
    assert evidence.citation.end_char == 116

    assert evidence.citation.page_number == 2


def test_evidence_metadata(request_data):

    evidence = request_data.build_evidence(
        SourceSpan(0, len(TEXT))
    )

    citation = evidence.citation

    assert citation.document_id == "doc-1"
    assert citation.filename == "architecture.pdf"
    assert citation.chunk_id == "chunk-1"
    assert citation.document_version == 1
    assert citation.content_hash == "synthetic-hash"


def test_evidence_limit():

    request_data = ExtractionRequest(
        chunk=make_chunk(),
        config=ExtractionConfig(
            max_evidence_characters=5
        ),
    )

    with pytest.raises(GraphStoreError):

        request_data.build_evidence(
            SourceSpan(0, len(TEXT))
        )


def test_entity_creation(entities):

    subject, object = entities

    assert subject.text == "RAG Pipeline"

    assert subject.entity_type == "component"

    assert object.text == "Vector Database"

    assert object.entity_type == "database"


def test_entity_identity_deterministic(
    request_data,
    entities,
):

    recreated = EntityMention.create(
        request_data,
        SourceSpan(4, 16),
        "component",
    )

    assert recreated == entities[0]


def test_entity_identity_namespace(
    request_data,
    entities,
):

    other_request = replace(
        request_data,
        namespace="other-project",
    )

    recreated = EntityMention.create(
        other_request,
        SourceSpan(4, 16),
        "component",
    )

    assert (
        recreated.mention_id
        != entities[0].mention_id
    )


def test_entity_identity_source_chunk(
    request_data,
    entities,
):

    other_request = replace(
        request_data,
        chunk=replace(
            request_data.chunk,
            id="different-chunk",
        ),
    )

    recreated = EntityMention.create(
        other_request,
        SourceSpan(4, 16),
        "component",
    )

    assert (
        recreated.mention_id
        != entities[0].mention_id
    )


def test_entity_type_validation(request_data):

    with pytest.raises(GraphStoreError):

        EntityMention.create(
            request_data,
            SourceSpan(4, 16),
            "invalid-type",
        )


@pytest.mark.parametrize(
    "confidence",
    [-0.1, 1.1, float("nan"), True],
)
def test_invalid_confidence(
    request_data,
    confidence,
):

    with pytest.raises(GraphStoreError):

        EntityMention.create(
            request_data,
            SourceSpan(4, 16),
            "component",
            confidence=confidence,
        )


def test_mention_capacity():

    request_data = ExtractionRequest(
        chunk=make_chunk(),
        config=ExtractionConfig(
            max_mention_characters=5
        ),
    )

    with pytest.raises(GraphStoreError):

        EntityMention.create(
            request_data,
            SourceSpan(4, 16),
            "component",
        )


def test_relationship_creation(
    relationship,
    entities,
):

    assert relationship.predicate == "uses"

    assert relationship.evidence.text == TEXT

    assert (
        relationship.subject_mention_id
        == entities[0].mention_id
    )

    assert (
        relationship.object_mention_id
        == entities[1].mention_id
    )


def test_relationship_predicate_normalization(
    request_data,
    entities,
):

    relationship = RelationshipCandidate.create(
        request_data,
        entities[0],
        "Depends On",
        entities[1],
        SourceSpan(0, len(TEXT)),
    )

    assert relationship.predicate == "depends_on"


def test_relationship_direction(
    request_data,
    entities,
    relationship,
):

    reverse = RelationshipCandidate.create(
        request_data,
        entities[1],
        "uses",
        entities[0],
        SourceSpan(0, len(TEXT)),
    )

    assert (
        reverse.relationship_id
        != relationship.relationship_id
    )


def test_relationship_evidence_contains_mentions(
    request_data,
    entities,
):

    with pytest.raises(GraphStoreError):

        RelationshipCandidate.create(
            request_data,
            entities[0],
            "uses",
            entities[1],
            SourceSpan(0, 16),
        )


def test_empty_extraction_result(request_data):

    result = ExtractionResult(
        request=request_data,
        provider="test",
    )

    assert result.entity_count == 0

    assert result.relationship_count == 0

    assert result.metrics.total_tokens == 0


def test_valid_extraction_result(
    request_data,
    entities,
    relationship,
):

    result = ExtractionResult(
        request=request_data,
        provider="test",
        entities=entities,
        relationships=(relationship,),
    )

    assert result.entity_count == 2

    assert result.relationship_count == 1


def test_fabricated_entity(
    request_data,
    entities,
):

    fabricated = replace(
        entities[0],
        text="Fake Content",
    )

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            entities=(fabricated,),
        )


def test_fabricated_citation(
    request_data,
    entities,
    relationship,
):

    evidence = replace(
        relationship.evidence,
        citation=replace(
            relationship.evidence.citation,
            filename="wrong.pdf",
        ),
    )

    altered = replace(
        relationship,
        evidence=evidence,
    )

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            entities=entities,
            relationships=(altered,),
        )


def test_unknown_relationship_endpoint(
    request_data,
    entities,
    relationship,
):

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            entities=(entities[0],),
            relationships=(relationship,),
        )


def test_duplicate_entity(
    request_data,
    entities,
):

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            entities=(entities[0], entities[0]),
        )


def test_duplicate_relationship(
    request_data,
    entities,
    relationship,
):

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            entities=entities,
            relationships=(
                relationship,
                relationship,
            ),
        )


def test_result_entity_limit(
    request_data,
    entities,
):

    bounded_request = replace(
        request_data,
        config=ExtractionConfig(
            max_entities_per_chunk=1
        ),
    )

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=bounded_request,
            provider="test",
            entities=entities,
        )


def test_zero_resource_metrics():

    metrics = ExtractionMetrics()

    assert metrics.embedding_calls == 0
    assert metrics.vector_store_queries == 0
    assert metrics.generative_llm_calls == 0
    assert metrics.total_tokens == 0


def test_llm_metrics():

    metrics = ExtractionMetrics(
        generative_llm_calls=1,
        input_tokens=100,
        output_tokens=30,
    )

    assert metrics.total_tokens == 130


@pytest.mark.parametrize(
    "settings",
    [
        {"execution_time_ms": -1},
        {"execution_time_ms": float("nan")},
        {"embedding_calls": -1},
        {"vector_store_queries": -1},
        {"generative_llm_calls": -1},
        {"input_tokens": -1},
        {"output_tokens": 5},
    ],
)
def test_invalid_metrics(settings):

    with pytest.raises(GraphStoreError):

        ExtractionMetrics(**settings)


def test_llm_disabled_result(request_data):

    with pytest.raises(GraphStoreError):

        ExtractionResult(
            request=request_data,
            provider="test",
            metrics=ExtractionMetrics(
                generative_llm_calls=1
            ),
        )


class DummyProvider(BaseExtractionProvider):

    def __init__(
        self,
        requires_llm=False,
        result=None,
    ):

        self._requires_llm = requires_llm

        self.result = result

        self.calls = 0

        self.closed = False

    @property
    def name(self):

        return "dummy"

    @property
    def requires_llm(self):

        return self._requires_llm

    def _extract(self, request):

        self.calls += 1

        if self.result is not None:
            return self.result

        return ExtractionResult(
            request=request,
            provider=self.name,
        )

    def close(self):

        self.closed = True


def test_abstract_provider():

    with pytest.raises(TypeError):

        BaseExtractionProvider()


def test_provider_execution(request_data):

    provider = DummyProvider()

    result = provider.extract(request_data)

    assert result.provider == "dummy"

    assert provider.calls == 1


def test_provider_blocks_llm_before_execution(
    request_data,
):

    provider = DummyProvider(
        requires_llm=True
    )

    with pytest.raises(GraphStoreError):

        provider.extract(request_data)

    assert provider.calls == 0


def test_provider_allows_explicit_llm(
    request_data,
):

    request_data = replace(
        request_data,
        config=ExtractionConfig(
            allow_llm=True
        ),
    )

    provider = DummyProvider(
        requires_llm=True
    )

    provider.extract(request_data)

    assert provider.calls == 1


def test_provider_invalid_output(request_data):

    provider = DummyProvider(
        result="invalid"
    )

    with pytest.raises(GraphStoreError):

        provider.extract(request_data)


def test_provider_wrong_identity(request_data):

    provider = DummyProvider(
        result=ExtractionResult(
            request=request_data,
            provider="another-provider",
        )
    )

    with pytest.raises(GraphStoreError):

        provider.extract(request_data)


def test_provider_wrong_request(request_data):

    provider = DummyProvider(
        result=ExtractionResult(
            request=replace(
                request_data,
                namespace="other",
            ),
            provider="dummy",
        )
    )

    with pytest.raises(GraphStoreError):

        provider.extract(request_data)


def test_provider_cleanup(request_data):

    with DummyProvider() as provider:

        provider.extract(request_data)

    assert provider.closed


def test_provider_invalid_request():

    provider = DummyProvider()

    with pytest.raises(GraphStoreError):

        provider.extract("invalid")

    assert provider.calls == 0