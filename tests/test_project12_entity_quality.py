
"""Regression tests for general-purpose entity recognition quality."""

import pytest

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import (
    DeterministicEntityExtractor,
    ExtractionConfig,
    ExtractionRequest,
    VocabularyEntry,
)


def make_request(text: str, **settings):

    chunk = DocumentChunk(
        id="quality-chunk",
        document_id="quality-document",
        document_version=1,
        content_hash="quality-fixture",
        filename="quality_fixture.pdf",
        page_number=1,
        chunk_index=0,
        start_char=100,
        end_char=100 + len(text),
        token_count=0,
        text=text,
    )

    return ExtractionRequest(
        chunk,
        config=ExtractionConfig(**settings),
    )


def extract(text, vocabulary=(), **settings):

    extractor = DeterministicEntityExtractor(
        vocabulary
    )

    return extractor.extract(
        make_request(text, **settings)
    )


def entity_pairs(result):

    return {
        (entity.text, entity.entity_type)
        for entity in result.entities
    }


@pytest.mark.parametrize(
    "text",
    [
        "The changing model uses a local service.",
        "The fictional project is under review.",
        "The existing model is available.",
        "The current project is active.",
        "An unknown model was considered.",
        "The default model is available.",
    ],
)
def test_generic_fragments_are_rejected(text):

    result = extract(text)

    assert not result.entities


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Project Aurora Lake is active.",
            ("Aurora Lake", "project"),
        ),
        (
            "The embedding model is Nova-7.",
            ("Nova-7", "model"),
        ),
        (
            "The system uses Orion-Mini embeddings.",
            ("Orion-Mini", "model"),
        ),
        (
            "The assistant called Atlas Search is active.",
            ("Atlas Search", "component"),
        ),
        (
            "The collection named lunar_records exists.",
            ("lunar_records", "collection"),
        ),
        (
            "The RAG pipeline is available.",
            ("RAG pipeline", "component"),
        ),
        (
            "The Vector database is available.",
            ("Vector database", "database"),
        ),
        (
            "The project owner is Elena Stone.",
            ("Elena Stone", "person"),
        ),
        (
            "The maintainer is Marcus Lee.",
            ("Marcus Lee", "person"),
        ),
    ],
)
def test_contextual_entity_recognition(text, expected):

    result = extract(text)

    assert expected in entity_pairs(result)


def test_multiple_independent_entity_types():

    result = extract(
        "The Orion pipeline uses Nova-7 embeddings. "
        "The lunar_records collection is owned by Elena Stone."
    )

    pairs = entity_pairs(result)

    assert ("Orion pipeline", "component") in pairs
    assert ("Nova-7", "model") in pairs
    assert ("lunar_records", "collection") in pairs
    assert ("Elena Stone", "person") in pairs


def test_multiline_entity_name():

    result = extract(
        "Project Aurora\nLake is active."
    )

    assert (
        "Aurora\nLake",
        "project",
    ) in entity_pairs(result)


def test_exact_source_spans_are_preserved():

    text = (
        "The Orion pipeline uses Nova-7 embeddings. "
        "The project owner is Elena Stone."
    )

    result = extract(text)

    assert result.entities

    for entity in result.entities:

        assert (
            text[entity.span.start:entity.span.end]
            == entity.text
        )

        evidence = result.request.build_evidence(
            entity.span
        )

        assert evidence.text == entity.text

        assert (
            evidence.citation.start_char
            == 100 + entity.span.start
        )

        assert (
            evidence.citation.end_char
            == 100 + entity.span.end
        )


def test_explicit_vocabulary_remains_supported():

    result = extract(
        "The component is active.",
        (
            VocabularyEntry(
                "component",
                "component",
            ),
        ),
    )

    assert (
        "component",
        "component",
    ) in entity_pairs(result)


def test_distinct_project_names_remain_distinct():

    result = extract(
        "Project Orion North is active. "
        "Project Orion South is active."
    )

    pairs = entity_pairs(result)

    assert ("Orion North", "project") in pairs
    assert ("Orion South", "project") in pairs


def test_entity_limit_remains_enforced():

    result = extract(
        "Project Orion North is active. "
        "Project Orion South is active.",
        max_entities_per_chunk=1,
    )

    assert len(result.entities) == 1

    assert result.warnings


def test_no_model_inference():

    result = extract(
        "The Orion pipeline uses Nova-7 embeddings."
    )

    assert result.metrics.generative_llm_calls == 0
    assert result.metrics.embedding_calls == 0
    assert result.metrics.vector_store_queries == 0
    assert result.metrics.total_tokens == 0


def test_deterministic_output():

    text = (
        "Project Aurora Lake is active. "
        "The project owner is Elena Stone."
    )

    first = extract(text)
    second = extract(text)

    assert first.entities == second.entities
