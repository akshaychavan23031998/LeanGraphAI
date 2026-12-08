
"""Regression tests for contextual and numeric fact quality."""

from dataclasses import replace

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
    *,
    start=100,
    similarity=0.90,
    chunk_id="quality-chunk",
):

    citation = Citation(
        citation_id="S1",
        document_id="quality-document",
        filename="quality.pdf",
        page_number=2,
        document_version=1,
        content_hash="quality-fixture",
        chunk_id=chunk_id,
        start_char=start,
        end_char=start + len(text),
    )

    return Evidence(
        text=text,
        similarity=similarity,
        citation=citation,
    )


def extract(
    question,
    *texts,
    trusted_scope=None,
):

    extractor = DeterministicFactExtractor()

    evidence = [
        make_evidence(
            text,
            start=100 + index * 1000,
            chunk_id=f"chunk-{index}",
        )
        for index, text in enumerate(texts)
    ]

    return extractor.extract(
        question,
        evidence,
        trusted_scope=trusted_scope,
    )


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("similarity threshold", "0.25"),
        ("cache TTL", "3600 seconds"),
        ("embedding dimension", "384"),
        ("storage size", "14.65 MiB"),
        ("minimum RAM", "3.5 GB"),
        ("maximum RAM usage", "80%"),
        ("success rate", "99.95%"),
        ("latency", "7.4425 ms"),
        ("chunk size", "200 tokens"),
        ("chunk overlap", "40 tokens"),
        ("context length", "4096 tokens"),
        ("temperature", "0.0"),
        ("offset", "-2.75"),
        ("maximum output", "256 tokens"),
    ],
)
def test_numeric_values_are_preserved(
    attribute,
    value,
):

    result = extract(
        f"What is the {attribute}?",
        f"The {attribute} is {value}.",
    )

    assert result.status == "supported"

    assert result.value == value


def test_decimal_does_not_end_sentence():

    result = extract(
        "What is the threshold?",
        (
            "The threshold is 0.25. "
            "The cache TTL is 3600 seconds."
        ),
    )

    assert result.status == "supported"

    assert result.value == "0.25"

    assert result.facts[0].evidence.text == (
        "The threshold is 0.25."
    )


def test_unrelated_number_is_not_selected():

    result = extract(
        "What is the embedding dimension?",
        (
            "The threshold is 0.25. "
            "The embedding dimension is 384. "
            "The cache TTL is 3600 seconds."
        ),
    )

    assert result.status == "supported"

    assert result.value == "384"


def test_explicit_numeric_subject():

    result = extract(
        "What is the threshold of Project Aurora?",
        (
            "The threshold of Project Aurora "
            "is 0.35."
        ),
    )

    assert result.status == "supported"

    assert result.value == "0.35"


def test_possessive_numeric_subject():

    result = extract(
        "What is the threshold of Project Aurora?",
        "Project Aurora's threshold is 0.45.",
    )

    assert result.status == "supported"

    assert result.value == "0.45"


def test_wrong_numeric_subject():

    result = extract(
        "What is the threshold of Project Aurora?",
        "The threshold of Project Orion is 0.75.",
    )

    assert result.status == "insufficient"


def test_implicit_numeric_scope_not_guessed():

    result = extract(
        "What is the threshold of Project Aurora?",
        "The threshold is 0.25.",
    )

    assert result.status == "insufficient"


def test_explicit_trusted_scope_still_works():

    result = extract(
        "What is the threshold of Project Aurora?",
        "The threshold is 0.25.",
        trusted_scope="Project Aurora",
    )

    assert result.status == "supported"

    assert result.value == "0.25"


def test_numeric_conflict():

    result = extract(
        "What is the threshold?",
        "The threshold is 0.25.",
        "The threshold is 0.35.",
    )

    assert result.status == "conflicting"

    assert result.value is None


def test_identical_numeric_values_are_consistent():

    result = extract(
        "What is the threshold?",
        "The threshold is 0.25.",
        "The threshold is 0.25.",
    )

    assert result.status == "supported"

    assert result.value == "0.25"


def test_different_units_not_silently_merged():

    result = extract(
        "What is the timeout?",
        "The timeout is 10 seconds.",
        "The timeout is 10 minutes.",
    )

    assert result.status == "conflicting"


@pytest.mark.parametrize(
    "statement",
    [
        "The threshold is unknown.",
        "The threshold is possibly 0.25.",
        "The threshold is probably 0.25.",
        "The threshold is not 0.25.",
        "The threshold is reportedly 0.25.",
    ],
)
def test_uncertain_numeric_values(statement):

    result = extract(
        "What is the threshold?",
        statement,
    )

    assert result.status == "insufficient"


def test_numeric_source_offsets():

    text = (
        "Document overview. "
        "The threshold is 0.25. "
        "Additional details."
    )

    item = make_evidence(
        text,
        start=100,
    )

    result = (
        DeterministicFactExtractor().extract(
            "What is the threshold?",
            [item],
        )
    )

    assert result.status == "supported"

    fact = result.facts[0]

    citation = fact.evidence.citation

    left = citation.start_char - 100
    right = citation.end_char - 100

    assert text[left:right] == (
        fact.evidence.text
    )

    assert fact.evidence.text == (
        "The threshold is 0.25."
    )

    assert citation.filename == "quality.pdf"

    assert citation.page_number == 2

    assert citation.document_version == 1


def test_invalid_evidence_span_is_rejected():

    item = make_evidence(
        "The threshold is 0.25."
    )

    invalid_citation = replace(
        item.citation,
        end_char=item.citation.end_char + 5,
    )

    invalid = replace(
        item,
        citation=invalid_citation,
    )

    result = (
        DeterministicFactExtractor().extract(
            "What is the threshold?",
            [invalid],
        )
    )

    assert result.status == "insufficient"


def test_contextual_role_in_core_fact_extractor():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone."
        ),
    )

    assert result.status == "supported"

    assert result.value == "Elena Stone"

    assert "Project Aurora" in (
        result.facts[0].evidence.text
    )


def test_contextual_role_wrong_subject():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Orion, the team works. "
            "The project owner is Elena Stone."
        ),
    )

    assert result.status == "insufficient"


def test_contextual_role_conflict():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone. "
            "The project owner is Marcus Lee."
        ),
    )

    assert result.status == "conflicting"

    assert result.value is None


def test_contextual_role_uncertainty():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Aurora, the team works. "
            "The project owner is possibly "
            "Elena Stone."
        ),
    )

    assert result.status == "insufficient"


def test_contextual_and_explicit_roles_agree():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone."
        ),
        (
            "The project owner of Project Aurora "
            "is Elena Stone."
        ),
    )

    assert result.status == "supported"

    assert result.value == "Elena Stone"


def test_contextual_and_explicit_roles_conflict():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone."
        ),
        (
            "The project owner of Project Aurora "
            "is Marcus Lee."
        ),
    )

    assert result.status == "conflicting"

    assert result.value is None


def test_contextual_uncertainty_blocks_known_value():

    result = extract(
        "Who is the project owner of Project Aurora?",
        (
            "The project owner of Project Aurora "
            "is Elena Stone."
        ),
        (
            "In Project Aurora, the team works. "
            "The project owner is unknown."
        ),
    )

    assert result.status == "conflicting"

    assert result.value is None
