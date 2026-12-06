"""Tests for deterministic fact extraction."""

import pytest

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)

from leangraph_ai.retrieval.facts import (
    DeterministicFactExtractor,
)


def make_evidence(
    text,
    citation_id="S1",
    document_id="doc-1",
    start_char=100,
    similarity=0.8,
):

    return Evidence(
        text=text,
        similarity=similarity,
        citation=Citation(
            citation_id=citation_id,
            document_id=document_id,
            filename=f"{document_id}.pdf",
            page_number=1,
            document_version=1,
            content_hash="test-hash",
            chunk_id=f"{document_id}-chunk",
            start_char=start_char,
            end_char=start_char + len(text),
        ),
    )


@pytest.fixture
def extractor():

    return DeterministicFactExtractor()


def test_parse_attribute(extractor):

    query = extractor.parse(
        "Who is the project owner?"
    )

    assert query.attribute == "project owner"
    assert query.subject is None


def test_parse_subject(extractor):

    query = extractor.parse(
        "Who is the project owner of Project Atlas?"
    )

    assert query.attribute == "project owner"
    assert query.subject == "Project Atlas"


def test_parse_what_question(extractor):

    query = extractor.parse(
        "What is the cache capacity?"
    )

    assert query.question_type == "what"


def test_unsupported_question(extractor):

    result = extractor.extract(
        "Explain how this system works.",
        [],
    )

    assert result.status == "unsupported"


def test_simple_ownership(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            )
        ],
    )

    assert result.status == "supported"
    assert result.value == "Alice Smith"


def test_explicit_subject(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "The project owner of Project Atlas "
                "is Alice Smith."
            )
        ],
    )

    assert result.status == "supported"
    assert result.value == "Alice Smith"


def test_possessive_subject(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "Project Atlas's project owner "
                "is Alice Smith."
            )
        ],
    )

    assert result.status == "supported"


def test_implicit_subject_rejected(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            )
        ],
    )

    assert result.status == "insufficient"


def test_trusted_scope(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            )
        ],
        trusted_scope="Project Atlas",
    )

    assert result.status == "supported"


def test_incorrect_scope(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            )
        ],
        trusted_scope="Project Orion",
    )

    assert result.status == "insufficient"


def test_wrong_subject(extractor):

    result = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [
            make_evidence(
                "The project owner of Project Orion "
                "is Bob Jones."
            )
        ],
    )

    assert result.status == "insufficient"


def test_relationship_distinction(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The model runtime owner is Bob Jones."
            ),
            make_evidence(
                "The project owner is Alice Smith.",
                document_id="doc-2",
            ),
        ],
    )

    assert result.value == "Alice Smith"


def test_conflicting_values(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            ),
            make_evidence(
                "The project owner is Bob Jones.",
                document_id="doc-2",
            ),
        ],
    )

    assert result.status == "conflicting"
    assert result.value is None


def test_consistent_multiple_sources(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            ),
            make_evidence(
                "The project owner is Alice Smith.",
                document_id="doc-2",
            ),
        ],
    )

    assert result.status == "supported"
    assert len(result.facts) == 2


def test_duplicate_fact_removed(extractor):

    evidence = make_evidence(
        "The project owner is Alice Smith."
    )

    result = extractor.extract(
        "Who is the project owner?",
        [evidence, evidence],
    )

    assert len(result.facts) == 1


def test_negated_fact(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The project owner is not Alice Smith."
            )
        ],
    )

    assert result.status == "insufficient"


def test_uncertain_fact(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [
            make_evidence(
                "The project owner is possibly "
                "Alice Smith."
            )
        ],
    )

    assert result.status == "insufficient"


def test_numerical_fact(extractor):

    result = extractor.extract(
        "What is the cache capacity?",
        [
            make_evidence(
                "The cache capacity is 128 entries."
            )
        ],
    )

    assert result.status == "supported"
    assert result.value == "128 entries"


def test_definition(extractor):

    result = extractor.extract(
        "What is a vector?",
        [
            make_evidence(
                "A vector is an ordered list of numbers."
            )
        ],
    )

    assert result.status == "supported"
    assert result.value == (
        "an ordered list of numbers"
    )


def test_original_offsets(extractor):

    original = make_evidence(
        "Some context. "
        "The project owner is Alice Smith. "
        "Other information."
    )

    result = extractor.extract(
        "Who is the project owner?",
        [original],
    )

    fact = result.facts[0]

    start = (
        fact.evidence.citation.start_char
        - original.citation.start_char
    )

    end = (
        fact.evidence.citation.end_char
        - original.citation.start_char
    )

    assert original.text[start:end] == (
        fact.evidence.text
    )


def test_missing_information(extractor):

    result = extractor.extract(
        "What is the annual revenue?",
        [
            make_evidence(
                "The project owner is Alice Smith."
            )
        ],
    )

    assert result.status == "insufficient"


def test_empty_evidence(extractor):

    result = extractor.extract(
        "Who is the project owner?",
        [],
    )

    assert result.status == "insufficient"


def test_multiline_relationship(extractor):

    result = extractor.extract(
        "Who is the storage owner?",
        [
            make_evidence(
                "The\nstorage owner is Lina Bose."
            )
        ],
    )

    assert result.status == "supported"
    assert result.value == "Lina Bose"


def test_leading_whitespace_fact(extractor):

    evidence = make_evidence(
        " The project owner is Alice Smith."
    )

    result = extractor.extract(
        "Who is the project owner?",
        [evidence],
    )

    assert result.status == "supported"
    assert result.value == "Alice Smith"

    fact = result.facts[0]

    assert fact.evidence.text == (
        "The project owner is Alice Smith."
    )

    assert fact.evidence.citation.start_char == (
        evidence.citation.start_char + 1
    )


def test_extracted_fact_can_be_reextracted(extractor):

    original = make_evidence(
        "Some background information. "
        "The project owner is Alice Smith. "
        "Other information."
    )

    first = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [original],
        trusted_scope="Project Atlas",
    )

    assert first.status == "supported"

    extracted_evidence = first.facts[0].evidence

    second = extractor.extract(
        "Who is the project owner of Project Atlas?",
        [extracted_evidence],
        trusted_scope="Project Atlas",
    )

    assert second.status == "supported"
    assert second.value == "Alice Smith"


def test_extraction_trims_whitespace_with_offsets(extractor):

    original = make_evidence(
        "Background information.\n\n"
        "The storage owner is Alice Smith."
    )

    result = extractor.extract(
        "Who is the storage owner?",
        [original],
    )

    assert result.status == "supported"

    fact = result.facts[0].evidence

    start = (
        fact.citation.start_char
        - original.citation.start_char
    )

    end = (
        fact.citation.end_char
        - original.citation.start_char
    )

    assert fact.text == (
        "The storage owner is Alice Smith."
    )

    assert original.text[start:end] == fact.text