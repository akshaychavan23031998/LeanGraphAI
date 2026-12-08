
"""Integration tests for scoped role lookup in HybridEngine."""

from dataclasses import replace

import pytest

from leangraph_ai.hybrid import HybridEngine

from test_hybrid_engine import system


def with_text(
    system,
    text,
    *,
    start=0,
    enabled=True,
):

    graph, source, vector, _ = system

    chunk = replace(
        source.chunk,
        text=text,
        start_char=start,
        end_char=start + len(text),
    )

    return HybridEngine(
        graph,
        vector,
        {
            chunk.id: chunk,
        },
        namespace="demo",
        literal_lookup_enabled=enabled,
    )


@pytest.mark.parametrize(
    "text,question,expected",
    [
        (
            "In Project Aurora, "
            "the team develops a system. "
            "The project owner is Elena Stone.",
            "Who is the project owner of Project Aurora?",
            "Elena Stone",
        ),
        (
            "In the fictional Project Cedar, "
            "the research team builds an assistant. "
            "The project owner is Mira Rao.",
            "Who is the project owner of Project Cedar?",
            "Mira Rao",
        ),
        (
            "The project owner of Project Aurora "
            "is Elena Stone.",
            "Who is the project owner of Project Aurora?",
            "Elena Stone",
        ),
        (
            "Project Aurora's project owner "
            "is Elena Stone.",
            "Who is the project owner of Project Aurora?",
            "Elena Stone",
        ),
    ],
)
def test_scoped_role_answer(
    system,
    text,
    question,
    expected,
):

    engine = with_text(
        system,
        text,
    )

    result = engine.ask(question)

    assert result.status == "answered"

    assert result.answer == expected

    assert result.literal_scan_chunks == 1

    assert result.embedding_calls == 0

    assert result.llm_calls == 0

    assert result.citations

    assert result.evidence[0].channels == (
        "literal",
    )

    engine._validate(
        result.evidence[0]
    )


def test_contextual_evidence_preserves_scope(
    system,
):

    engine = with_text(
        system,
        (
            "In Project Aurora, "
            "the team develops a system. "
            "The project owner is Elena Stone."
        ),
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status == "answered"

    assert "Project Aurora" in (
        result.evidence[0].text
    )

    assert "Elena Stone" in (
        result.evidence[0].text
    )


def test_scoped_conflict(system):

    engine = with_text(
        system,
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone. "
            "The project owner is Marcus Lee."
        ),
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status == "conflict"

    assert not result.citations

    assert result.llm_calls == 0


def test_explicit_and_contextual_conflict(system):

    engine = with_text(
        system,
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone. "
            "The project owner of Project Aurora "
            "is Marcus Lee."
        ),
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status == "conflict"

    assert not result.citations


def test_wrong_project_is_not_answered(system):

    engine = with_text(
        system,
        (
            "In Project Atlas, the team works. "
            "The project owner is Elena Stone."
        ),
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status != "answered"


def test_unscoped_statement_does_not_imply_scope(
    system,
):

    engine = with_text(
        system,
        "The project owner is Elena Stone.",
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status != "answered"


def test_contextual_scope_ambiguity(system):

    engine = with_text(
        system,
        (
            "In Project Aurora, the team works "
            "with Project Atlas. "
            "The project owner is Elena Stone."
        ),
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.status != "answered"


def test_contextual_lookup_can_be_disabled(system):

    engine = with_text(
        system,
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone."
        ),
        enabled=False,
    )

    result = engine.ask(
        "Who is the project owner of Project Aurora?"
    )

    assert result.literal_scan_chunks == 0
