"""Tests for conservative factual answer validation."""

from dataclasses import replace

import pytest

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)

from leangraph_ai.retrieval.validation import (
    AnswerSupportValidator,
)


QUESTION = "Who is the project owner?"


def make_evidence(
    text="The project owner is Alice Smith.",
    citation_id="S1",
    document_id="doc-1",
    start_char=100,
):

    return Evidence(
        text=text,

        similarity=0.8,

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
def validator():

    return AnswerSupportValidator()


def test_correct_short_answer(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [make_evidence()],
    )

    assert result.accepted

    assert result.status == "supported"


def test_correct_full_sentence(validator):

    result = validator.validate(
        QUESTION,

        "The project owner is Alice Smith. [S1]",

        [make_evidence()],
    )

    assert result.accepted


def test_wrong_person(validator):

    result = validator.validate(
        QUESTION,

        "Bob Jones [S1]",

        [make_evidence()],
    )

    assert result.status == "contradicted"

    assert not result.accepted


def test_wrong_relationship(validator):

    result = validator.validate(
        QUESTION,

        "Bob Jones [S1]",

        [
            make_evidence(
                "The runtime owner is Bob Jones."
            )
        ],
    )

    assert result.status == "insufficient"


def test_unknown_citation(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith [S99]",

        [make_evidence()],
    )

    assert result.status == "invalid_citations"


def test_missing_citation(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith",

        [make_evidence()],
    )

    assert result.status == "invalid_citations"


def test_malformed_citation(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1] [S0]",

        [make_evidence()],
    )

    assert result.status == "invalid_citations"


def test_correct_answer_wrong_source(validator):

    evidence = [
        make_evidence(),

        make_evidence(
            "The runtime owner is Bob Jones.",

            citation_id="S2",

            document_id="doc-2",
        ),
    ]

    result = validator.validate(
        QUESTION,

        "Alice Smith [S2]",

        evidence,
    )

    assert not result.accepted

    assert result.status == "insufficient"


def test_multiple_consistent_sources(validator):

    evidence = [
        make_evidence(),

        make_evidence(
            citation_id="S2",

            document_id="doc-2",
        ),
    ]

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1] [S2]",

        evidence,
    )

    assert result.accepted

    assert len(result.citations) == 2


def test_unrelated_extra_citation(validator):

    evidence = [
        make_evidence(),

        make_evidence(
            "The storage owner is Carol White.",

            citation_id="S2",

            document_id="doc-2",
        ),
    ]

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1] [S2]",

        evidence,
    )

    assert not result.accepted


def test_conflicting_sources(validator):

    evidence = [
        make_evidence(),

        make_evidence(
            "The project owner is Bob Jones.",

            citation_id="S2",

            document_id="doc-2",
        ),
    ]

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        evidence,
    )

    assert result.status == "conflicting"


def test_conflict_outside_selected_context(validator):

    first = make_evidence()

    second = make_evidence(
        "The project owner is Bob Jones.",

        citation_id="S2",

        document_id="doc-2",
    )

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [first],

        retrieved_evidence=[first, second],
    )

    assert result.status == "conflicting"


def test_extra_unsupported_claim(validator):

    result = validator.validate(
        QUESTION,

        (
            "Alice Smith owns the project "
            "and earns $10 million annually. [S1]"
        ),

        [make_evidence()],
    )

    assert result.status == "unverified"


def test_missing_numerical_fact(validator):

    result = validator.validate(
        "What is the annual revenue?",

        "$10 million [S1]",

        [make_evidence()],
    )

    assert result.status == "insufficient"


def test_correct_numerical_fact(validator):

    result = validator.validate(
        "What is the cache capacity?",

        "128 entries [S1]",

        [
            make_evidence(
                "The cache capacity is 128 entries."
            )
        ],
    )

    assert result.accepted


def test_unsupported_question_type(validator):

    result = validator.validate(
        "Explain how distributed systems work.",

        "They use multiple machines. [S1]",

        [make_evidence()],
    )

    assert result.status == "unverified"


def test_explicit_subject(validator):

    result = validator.validate(
        "Who is the project owner of Project Atlas?",

        (
            "The project owner of Project Atlas "
            "is Alice Smith. [S1]"
        ),

        [
            make_evidence(
                "The project owner of Project Atlas "
                "is Alice Smith."
            )
        ],
    )

    assert result.accepted


def test_implicit_subject_without_scope(validator):

    result = validator.validate(
        "Who is the project owner of Project Atlas?",

        "Alice Smith [S1]",

        [make_evidence()],
    )

    assert result.status == "insufficient"


def test_implicit_subject_with_scope(validator):

    result = validator.validate(
        "Who is the project owner of Project Atlas?",

        "Alice Smith [S1]",

        [make_evidence()],

        trusted_scope="Project Atlas",
    )

    assert result.accepted


def test_duplicate_identifiers_rejected(validator):

    first = make_evidence()

    second = make_evidence(
        document_id="doc-2"
    )

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [first, second],
    )

    assert result.status == "invalid_citations"


def test_valid_precise_passage(validator):

    original = make_evidence(
        "Some context. "
        "The project owner is Alice Smith."
    )

    passage_text = (
        "The project owner is Alice Smith."
    )

    relative_start = original.text.index(
        passage_text
    )

    absolute_start = (
        original.citation.start_char
        + relative_start
    )

    passage = Evidence(
        text=passage_text,

        similarity=original.similarity,

        citation=replace(
            original.citation,

            citation_id="P1",

            start_char=absolute_start,

            end_char=(
                absolute_start + len(passage_text)
            ),
        ),
    )

    result = validator.validate(
        QUESTION,

        "Alice Smith [P1]",

        [passage],

        retrieved_evidence=[original],
    )

    assert result.accepted


def test_modified_passage_rejected(validator):

    original = make_evidence()

    modified_text = (
        "The project owner is David Smith."
    )

    modified = Evidence(
        text=modified_text,

        similarity=original.similarity,

        citation=replace(
            original.citation,

            end_char=(
                original.citation.start_char
                + len(modified_text)
            ),
        ),
    )

    result = validator.validate(
        QUESTION,

        "David Smith [S1]",

        [modified],

        retrieved_evidence=[original],
    )

    assert result.status == "invalid_citations"


def test_wrong_document_version(validator):

    original = make_evidence()

    modified = Evidence(
        text=original.text,

        similarity=original.similarity,

        citation=replace(
            original.citation,

            document_version=2,
        ),
    )

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [modified],

        retrieved_evidence=[original],
    )

    assert result.status == "invalid_citations"


def test_invalid_offsets(validator):

    original = make_evidence()

    modified = Evidence(
        text=original.text,

        similarity=original.similarity,

        citation=replace(
            original.citation,

            end_char=999,
        ),
    )

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [modified],
    )

    assert result.status == "invalid_citations"


def test_empty_answer(validator):

    result = validator.validate(
        QUESTION,

        "",

        [make_evidence()],
    )

    assert not result.accepted


def test_empty_evidence(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [],
    )

    assert result.status == "invalid_citations"


def test_case_and_whitespace_normalization(validator):

    result = validator.validate(
        QUESTION,

        "ALICE   SMITH [S1]",

        [make_evidence()],
    )

    assert result.accepted


def test_negated_answer_not_accepted(validator):

    result = validator.validate(
        QUESTION,

        "The project owner is not Alice Smith. [S1]",

        [make_evidence()],
    )

    assert not result.accepted


def test_wrong_subject_in_answer(validator):

    result = validator.validate(
        "Who is the project owner of Project Atlas?",

        (
            "The project owner of Project Orion "
            "is Alice Smith. [S1]"
        ),

        [
            make_evidence(
                "The project owner of Project Atlas "
                "is Alice Smith."
            )
        ],
    )

    assert not result.accepted


def test_validation_metrics(validator):

    result = validator.validate(
        QUESTION,

        "Alice Smith [S1]",

        [make_evidence()],
    )

    assert result.execution_time_ms >= 0