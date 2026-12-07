"""Tests for deterministic relationship extraction."""

import pytest

from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor,
    ExtractionConfig,
    ExtractionRequest,
    VocabularyEntry,
)


VOCABULARY = (
    VocabularyEntry("Mira Rao", "person"),
    VocabularyEntry("Dev Sen", "person"),
    VocabularyEntry("Cedar Search", "project"),
    VocabularyEntry("RAG Pipeline", "component"),
    VocabularyEntry("cedar_manuals", "collection"),
    VocabularyEntry("Cedar-Mini", "model"),
    VocabularyEntry("Vector Database", "database"),
)


def extract(text, **settings):
    chunk = DocumentChunk(
        id="relationship-test-chunk",
        document_id="relationship-test-document",
        document_version=1,
        content_hash="synthetic-test",
        filename="sample.pdf",
        page_number=2,
        chunk_index=0,
        start_char=100,
        end_char=100 + len(text),
        token_count=0,
        text=text,
    )

    request = ExtractionRequest(
        chunk=chunk,
        config=ExtractionConfig(**settings),
    )

    return DeterministicRelationshipExtractor(
        VOCABULARY
    ).extract(request)


def triples(result):
    entities = {
        entity.mention_id: entity.text
        for entity in result.entities
    }

    return [
        (
            entities[item.subject_mention_id],
            item.predicate,
            entities[item.object_mention_id],
        )
        for item in result.relationships
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Mira Rao owns Cedar Search.",
            ("Cedar Search", "owned_by", "Mira Rao"),
        ),
        (
            "Cedar Search is owned by Mira Rao.",
            ("Cedar Search", "owned_by", "Mira Rao"),
        ),
        (
            "The RAG Pipeline uses the cedar_manuals collection.",
            ("RAG Pipeline", "uses", "cedar_manuals"),
        ),
        (
            "The RAG Pipeline depends on the Vector Database.",
            ("RAG Pipeline", "depends_on", "Vector Database"),
        ),
        (
            "Cedar Search contains the RAG Pipeline.",
            ("Cedar Search", "contains", "RAG Pipeline"),
        ),
        (
            "Dev Sen maintains Cedar-Mini.",
            ("Cedar-Mini", "maintained_by", "Dev Sen"),
        ),
        (
            "Cedar-Mini is maintained by Dev Sen.",
            ("Cedar-Mini", "maintained_by", "Dev Sen"),
        ),
        (
            "Cedar Search supports the RAG Pipeline.",
            ("Cedar Search", "supports", "RAG Pipeline"),
        ),
        (
            "The RAG Pipeline requires Cedar-Mini.",
            ("RAG Pipeline", "requires", "Cedar-Mini"),
        ),
    ],
)
def test_supported_relationships(text, expected):
    assert triples(extract(text)) == [expected]


@pytest.mark.parametrize(
    "text",
    [
        "Mira Rao does not own Cedar Search.",
        "Mira Rao never owns Cedar Search.",
        "Mira Rao may own Cedar Search.",
        "Mira Rao might own Cedar Search.",
        "Mira Rao would own Cedar Search.",
        "Mira Rao owns Cedar Search?",
        "If Mira Rao owns Cedar Search.",
        "Mira Rao previously owns Cedar Search.",
        "Mira Rao and Cedar Search are mentioned.",
        "Mira Rao. Cedar Search.",
        "Mira Rao owns Cedar Search",
        "Cedar Search owns the RAG Pipeline.",
        "Mira Rao owns Cedar Search and Cedar-Mini.",
        "Mira Rao owns Cedar Search in a fictional example.",
        "Mira Rao reportedly owns Cedar Search.",
    ],
)
def test_unsupported_statements(text):
    assert not extract(text).relationships


def test_multiple_sentences():
    result = extract(
        "Mira Rao owns Cedar Search. "
        "Cedar Search contains the RAG Pipeline."
    )

    assert len(result.relationships) == 2


def test_evidence_provenance():
    text = "Mira Rao owns Cedar Search."

    result = extract(text)
    evidence = result.relationships[0].evidence

    assert evidence.text == text
    assert evidence.citation.filename == "sample.pdf"
    assert evidence.citation.page_number == 2
    assert evidence.citation.start_char == 100
    assert evidence.citation.end_char == 100 + len(text)


def test_relationship_limit():
    result = extract(
        "Mira Rao owns Cedar Search. "
        "Dev Sen maintains Cedar-Mini.",
        max_relationships_per_chunk=1,
    )

    assert len(result.relationships) == 1
    assert result.warnings


def test_evidence_limit():
    result = extract(
        "Mira Rao owns Cedar Search.",
        max_evidence_characters=15,
    )

    assert not result.relationships


def test_zero_model_usage():
    result = extract("Mira Rao owns Cedar Search.")

    assert result.metrics.embedding_calls == 0
    assert result.metrics.vector_store_queries == 0
    assert result.metrics.generative_llm_calls == 0
    assert result.metrics.total_tokens == 0


def test_deterministic_identity():
    text = "Mira Rao owns Cedar Search."

    first = extract(text)
    second = extract(text)

    assert first.entities == second.entities
    assert first.relationships == second.relationships


def test_entities_preserved_without_relationships():
    result = extract(
        "Mira Rao and Cedar Search are mentioned."
    )

    assert len(result.entities) == 2
    assert not result.relationships