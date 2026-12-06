"""Unit tests for lightweight retrieval quality improvements."""

import pytest

from leangraph_ai.retrieval.citations import (
    Citation,
    Evidence,
)

from leangraph_ai.retrieval.reranker import (
    HybridReranker,
    tokenize,
    lexical_coverage,
    phrase_coverage,
)

from leangraph_ai.retrieval.passages import (
    PassageSelector,
)


def make_evidence(
    text,
    similarity=0.5,
    citation_id="S1",
    chunk_id="chunk-1",
    document_id="doc-1",
    start_char=100,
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
            chunk_id=chunk_id,
            start_char=start_char,
            end_char=start_char + len(text),
        ),
    )


def test_tokenization():

    assert tokenize("Project OWNER!") == [
        "project",
        "owner",
    ]


def test_lexical_match():

    assert lexical_coverage(
        "Who is the storage owner?",
        "The storage owner is Alice.",
    ) == 1.0


def test_lexical_no_match():

    assert lexical_coverage(
        "Who is the owner?",
        "An unrelated sentence.",
    ) == 0.0


def test_stop_words_only():

    assert lexical_coverage(
        "Who is the?",
        "Some text",
    ) == 0.0


def test_phrase_match():

    assert phrase_coverage(
        "Who is the project owner?",
        "The project owner is Alice.",
    ) == 1.0


def test_phrase_relationship_distinction():

    assert phrase_coverage(
        "Who is the project owner?",
        "The project runtime owner is Bob.",
    ) == 0.0


def test_invalid_weights():

    with pytest.raises(ValueError):

        HybridReranker(
            semantic_weight=0.9,
            lexical_weight=0.9,
            phrase_weight=0.9,
        )


def test_negative_weight():

    with pytest.raises(ValueError):

        HybridReranker(
            semantic_weight=-0.1,
            lexical_weight=0.5,
            phrase_weight=0.6,
        )


def test_rerank_correct_relationship():

    wrong = make_evidence(
        "The runtime owner is Bob.",
        similarity=0.60,
        chunk_id="wrong",
    )

    correct = make_evidence(
        "The project owner is Alice.",
        similarity=0.45,
        chunk_id="correct",
    )

    ranked = HybridReranker().rerank(
        "Who is the project owner?",
        [wrong, correct],
    )

    assert ranked[0].evidence == correct


def test_original_similarity_preserved():

    evidence = make_evidence(
        "The project owner is Alice.",
        similarity=0.45,
    )

    ranked = HybridReranker().score(
        "Who is the project owner?",
        evidence,
    )

    assert ranked.evidence.similarity == 0.45


def test_empty_reranking():

    assert HybridReranker().rerank(
        "Find information",
        [],
    ) == []


def test_sentence_split():

    evidence = make_evidence(
        "The project owner is Alice. "
        "The runtime owner is Bob."
    )

    passages = PassageSelector().split(
        evidence
    )

    assert len(passages) == 2

    assert passages[0].text == (
        "The project owner is Alice."
    )


def test_source_offsets():

    evidence = make_evidence(
        "The project owner is Alice. "
        "The runtime owner is Bob."
    )

    passages = PassageSelector().split(
        evidence
    )

    for passage in passages:

        start = (
            passage.citation.start_char
            - evidence.citation.start_char
        )

        end = (
            passage.citation.end_char
            - evidence.citation.start_char
        )

        assert evidence.text[start:end] == passage.text


def test_passage_preserves_provenance():

    evidence = make_evidence(
        "The project owner is Alice."
    )

    passage = PassageSelector().split(
        evidence
    )[0]

    assert (
        passage.citation.document_id
        == evidence.citation.document_id
    )

    assert (
        passage.citation.chunk_id
        == evidence.citation.chunk_id
    )


def test_passage_ranking():

    evidence = make_evidence(
        "The runtime owner is Bob. "
        "The project owner is Alice. "
        "The storage owner is Carol."
    )

    selected = PassageSelector(
        max_passages=1
    ).select(
        "Who is the project owner?",
        [evidence],
    )

    assert len(selected) == 1

    assert selected[0].evidence.text == (
        "The project owner is Alice."
    )


def test_duplicate_passages_removed():

    evidence = make_evidence(
        "The project owner is Alice."
    )

    selected = PassageSelector().select(
        "Who is the project owner?",
        [evidence, evidence],
    )

    assert len(selected) == 1


def test_passage_identifiers_are_unique():

    evidence = make_evidence(
        "The project owner is Alice. "
        "The runtime owner is Bob."
    )

    selected = PassageSelector().select(
        "Who is the owner?",
        [evidence],
    )

    identifiers = [
        item.evidence.citation.citation_id
        for item in selected
    ]

    assert identifiers == ["P1", "P2"]


def test_parent_citation_preserved():

    evidence = make_evidence(
        "The project owner is Alice.",
        citation_id="S7",
    )

    selected = PassageSelector().select(
        "Who is the project owner?",
        [evidence],
    )

    assert selected[0].parent_citation_id == "S7"


def test_maximum_passage_size():

    evidence = make_evidence(
        "x" * 1000
    )

    selected = PassageSelector(
        max_characters=600
    ).select(
        "Find information",
        [evidence],
    )

    assert selected == []


def test_empty_passage_selection():

    assert PassageSelector().select(
        "Find information",
        [],
    ) == []