
"""Project 12 relationship quality regression tests."""

import pytest

from leangraph_ai.documents.schemas import DocumentChunk

from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor,
    ExtractionConfig,
    ExtractionRequest,
    VocabularyEntry,
)


# Explicit vocabulary isolates relationship grammar tests
# from entity recognition tests. Production does not use
# this fixture vocabulary.

VOCABULARY = (
    VocabularyEntry("Aurora Lake", "project"),
    VocabularyEntry("Orion pipeline", "component"),
    VocabularyEntry("Nova-7", "model"),
    VocabularyEntry("Elena Stone", "person"),
    VocabularyEntry("Marcus Lee", "person"),
    VocabularyEntry("lunar_records", "collection"),
    VocabularyEntry("Atlas Database", "database"),
    VocabularyEntry("Northwind Labs", "organization"),
)


def make_request(text, **settings):

    chunk = DocumentChunk(
        id="relationship-quality-chunk",
        document_id="relationship-quality-document",
        document_version=1,
        content_hash="relationship-quality-fixture",
        filename="relationship_quality.pdf",
        page_number=3,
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


def extract(
    text,
    *,
    default_only=False,
    **settings,
):

    extractor = DeterministicRelationshipExtractor(
        vocabulary=(
            ()
            if default_only
            else VOCABULARY
        ),
        use_default_rules=default_only,
    )

    return extractor.extract(
        make_request(text, **settings)
    )


def triples(result):

    entities = {
        entity.mention_id: " ".join(
            entity.text.casefold().split()
        )
        for entity in result.entities
    }

    return {
        (
            entities[relationship.subject_mention_id],
            relationship.predicate,
            entities[relationship.object_mention_id],
        )
        for relationship in result.relationships
    }


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "Elena Stone owns Orion pipeline.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "Orion pipeline is owned by Elena Stone.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "Elena Stone is the owner of Orion pipeline.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "The owner of Orion pipeline is Elena Stone.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "Orion pipeline's owner is Elena Stone.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "Orion pipeline’s owner is Elena Stone.",
            ("orion pipeline", "owned_by", "elena stone"),
        ),
        (
            "Marcus Lee maintains Nova-7.",
            ("nova-7", "maintained_by", "marcus lee"),
        ),
        (
            "Nova-7 is maintained by Marcus Lee.",
            ("nova-7", "maintained_by", "marcus lee"),
        ),
        (
            "Marcus Lee is the maintainer of Nova-7.",
            ("nova-7", "maintained_by", "marcus lee"),
        ),
        (
            "The maintainer of Nova-7 is Marcus Lee.",
            ("nova-7", "maintained_by", "marcus lee"),
        ),
        (
            "Nova-7's maintainer is Marcus Lee.",
            ("nova-7", "maintained_by", "marcus lee"),
        ),
        (
            "Orion pipeline uses Nova-7.",
            ("orion pipeline", "uses", "nova-7"),
        ),
        (
            "Nova-7 is used by Orion pipeline.",
            ("orion pipeline", "uses", "nova-7"),
        ),
        (
            "Orion pipeline depends on Atlas Database.",
            ("orion pipeline", "depends_on", "atlas database"),
        ),
        (
            "Orion pipeline relies on Atlas Database.",
            ("orion pipeline", "depends_on", "atlas database"),
        ),
        (
            "Aurora Lake contains Orion pipeline.",
            ("aurora lake", "contains", "orion pipeline"),
        ),
        (
            "Orion pipeline is contained in Aurora Lake.",
            ("aurora lake", "contains", "orion pipeline"),
        ),
        (
            "Aurora Lake supports Orion pipeline.",
            ("aurora lake", "supports", "orion pipeline"),
        ),
        (
            "Orion pipeline is supported by Aurora Lake.",
            ("aurora lake", "supports", "orion pipeline"),
        ),
        (
            "Orion pipeline requires Nova-7.",
            ("orion pipeline", "requires", "nova-7"),
        ),
        (
            "Nova-7 is required by Orion pipeline.",
            ("orion pipeline", "requires", "nova-7"),
        ),
        (
            "Northwind Labs owns Orion pipeline.",
            ("orion pipeline", "owned_by", "northwind labs"),
        ),
    ],
)
def test_explicit_relationship_patterns(
    text,
    expected,
):

    result = extract(text)

    assert triples(result) == {expected}


@pytest.mark.parametrize(
    "text",
    [
        "Elena Stone does not own Orion pipeline.",
        "Elena Stone doesn't own Orion pipeline.",
        "Elena Stone does not maintain Nova-7.",
        "Nova-7 isn't maintained by Marcus Lee.",
        "Elena Stone may own Orion pipeline.",
        "Marcus Lee might maintain Nova-7.",
        "Elena Stone reportedly owns Orion pipeline.",
        "Elena Stone allegedly owns Orion pipeline.",
        "Elena Stone previously owns Orion pipeline.",
        "Elena Stone possibly owns Orion pipeline.",
        "If Elena Stone owns Orion pipeline.",
        "Elena Stone owns Orion pipeline?",
        "Elena Stone owns Orion pipeline",
        "Elena Stone claims Orion pipeline.",
        "Orion pipeline owns Aurora Lake.",
        "Orion pipeline uses Orion pipeline.",
        "Orion pipeline depends on Orion pipeline.",
        "Elena Stone owns Orion pipeline and Nova-7.",
        "The project owner is Elena Stone.",
    ],
)
def test_unsupported_relationships_are_rejected(text):

    result = extract(text)

    assert not result.relationships


def test_nested_collection_ownership():

    result = extract(
        "Aurora Lake uses the lunar_records "
        "collection owned by Elena Stone."
    )

    assert triples(result) == {
        ("aurora lake", "uses", "lunar_records"),
        ("lunar_records", "owned_by", "elena stone"),
    }


def test_nested_model_maintenance():

    result = extract(
        "Aurora Lake uses the Nova-7 model "
        "maintained by Marcus Lee."
    )

    assert triples(result) == {
        ("aurora lake", "uses", "nova-7"),
        ("nova-7", "maintained_by", "marcus lee"),
    }


def test_nested_database_ownership():

    result = extract(
        "Aurora Lake uses the Atlas Database "
        "database owned by Northwind Labs."
    )

    assert triples(result) == {
        ("aurora lake", "uses", "atlas database"),
        ("atlas database", "owned_by", "northwind labs"),
    }


def test_nested_uncertainty_is_rejected():

    result = extract(
        "Aurora Lake may use the Nova-7 model "
        "maintained by Marcus Lee."
    )

    assert not result.relationships


def test_multiple_independent_clauses():

    result = extract(
        "Elena Stone owns Orion pipeline; "
        "Marcus Lee maintains Nova-7."
    )

    assert triples(result) == {
        ("orion pipeline", "owned_by", "elena stone"),
        ("nova-7", "maintained_by", "marcus lee"),
    }


def test_exact_source_evidence():

    text = (
        "Aurora Lake uses the Nova-7 model "
        "maintained by Marcus Lee."
    )

    result = extract(text)

    assert len(result.relationships) == 2

    for relationship in result.relationships:

        evidence = relationship.evidence

        citation = evidence.citation

        assert citation.page_number == 3

        assert (
            citation.filename
            == "relationship_quality.pdf"
        )

        assert (
            citation.chunk_id
            == "relationship-quality-chunk"
        )

        assert evidence.text == text[
            citation.start_char - 100:
            citation.end_char - 100
        ]

        assert evidence.text == text


def test_default_pipeline_ownership():

    result = extract(
        "Elena Stone owns the Orion pipeline.",
        default_only=True,
    )

    assert (
        "orion pipeline",
        "owned_by",
        "elena stone",
    ) in triples(result)


def test_default_pipeline_model_usage():

    result = extract(
        "The Orion pipeline uses Nova-7 embeddings.",
        default_only=True,
    )

    assert (
        "orion pipeline",
        "uses",
        "nova-7",
    ) in triples(result)


def test_default_collection_ownership():

    result = extract(
        "The lunar_records collection "
        "is owned by Elena Stone.",
        default_only=True,
    )

    assert (
        "lunar_records",
        "owned_by",
        "elena stone",
    ) in triples(result)


def test_relationship_limit_is_preserved():

    result = extract(
        "Elena Stone owns Orion pipeline. "
        "Marcus Lee maintains Nova-7.",
        max_relationships_per_chunk=1,
    )

    assert len(result.relationships) == 1

    assert result.warnings


def test_evidence_limit_is_preserved():

    result = extract(
        "Elena Stone owns Orion pipeline.",
        max_evidence_characters=15,
    )

    assert not result.relationships


def test_no_inference_required():

    result = extract(
        "Elena Stone owns Orion pipeline."
    )

    assert result.metrics.embedding_calls == 0

    assert result.metrics.vector_store_queries == 0

    assert result.metrics.generative_llm_calls == 0

    assert result.metrics.total_tokens == 0


def test_relationship_identity_is_deterministic():

    text = "Elena Stone owns Orion pipeline."

    first = extract(text)

    second = extract(text)

    assert first.entities == second.entities

    assert first.relationships == second.relationships


def test_conflicting_source_claims_are_not_silently_merged():

    result = extract(
        "Elena Stone owns Orion pipeline. "
        "Marcus Lee owns Orion pipeline."
    )

    assert triples(result) == {
        ("orion pipeline", "owned_by", "elena stone"),
        ("orion pipeline", "owned_by", "marcus lee"),
    }

    # Extraction records both explicit source claims.
    # The answering engine must resolve or abstain
    # when ownership claims conflict.
