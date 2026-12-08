
"""Regression tests for scoped contextual project facts."""

import pytest

from leangraph_ai.retrieval.contextual_facts import (
    scan_contextual_project_role,
)


@pytest.mark.parametrize(
    "text,subject,attribute,expected",
    [
        (
            "In Project Aurora Lake, "
            "the team builds a search system. "
            "The project owner is Elena Stone.",
            "Project Aurora Lake",
            "project owner",
            "Elena Stone",
        ),
        (
            "In the fictional Project Cedar, "
            "the research team builds a local assistant. "
            "Its objective is document retrieval. "
            "The project owner is Mira Rao.",
            "Project Cedar",
            "project owner",
            "Mira Rao",
        ),
        (
            "In Project Orion, "
            "the team develops a database. "
            "Its project lead is Marcus Lee.",
            "Project Orion",
            "project lead",
            "Marcus Lee",
        ),
        (
            "In Project North Star, "
            "the team develops an application. "
            "The project manager is Sarah Chen.",
            "Project North Star",
            "project manager",
            "Sarah Chen",
        ),
    ],
)
def test_contextual_project_roles(
    text,
    subject,
    attribute,
    expected,
):

    result = scan_contextual_project_role(
        text,
        subject,
        attribute,
    )

    assert not result.uncertain

    assert len(result.matches) == 1

    assert result.matches[0].value == expected


@pytest.mark.parametrize(
    "text",
    [
        (
            "The project owner is Elena Stone."
        ),
        (
            "In Project Atlas, the team builds "
            "a system. The project owner is "
            "Elena Stone."
        ),
        (
            "In Project Aurora, the team works "
            "with Project Atlas. The project "
            "owner is Elena Stone."
        ),
        (
            "In Project Aurora, the team builds "
            "a system.\n\n"
            "The project owner is Elena Stone."
        ),
        (
            "In Project Aurora, the team builds "
            "a system. The project owner is "
            "Elena Stone"
        ),
        (
            "A report claims that in Project Aurora, "
            "the team builds a system. "
            "The project owner is Elena Stone."
        ),
        (
            "In Project Aurora, the team builds "
            "a system. The storage owner "
            "is Elena Stone."
        ),
    ],
)
def test_unresolved_scope_is_rejected(text):

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert not result.matches


@pytest.mark.parametrize(
    "statement",
    [
        "The project owner is unknown.",
        "The project owner is not Elena Stone.",
        "The project owner is possibly Elena Stone.",
        "The project owner is probably Elena Stone.",
        "The project owner is formerly Elena Stone.",
    ],
)
def test_uncertain_role_is_not_answered(statement):

    result = scan_contextual_project_role(
        (
            "In Project Aurora, "
            "the team builds a system. "
            + statement
        ),
        "Project Aurora",
        "project owner",
    )

    assert not result.matches

    assert result.uncertain


def test_context_retains_exact_evidence():

    text = (
        "Document introduction.\n"
        "In Project Aurora, "
        "the team builds a system. "
        "The project owner is Elena Stone. "
        "Additional document information."
    )

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert len(result.matches) == 1

    match = result.matches[0]

    evidence = text[
        match.start:match.end
    ]

    assert evidence == (
        "In Project Aurora, "
        "the team builds a system. "
        "The project owner is Elena Stone."
    )


def test_context_length_is_bounded():

    text = (
        "In Project Aurora, "
        + ("technical context " * 100)
        + ". The project owner is Elena Stone."
    )

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert not result.matches


def test_context_sentence_count_is_bounded():

    text = (
        "In Project Aurora, the team works. "
        "The system operates. "
        "The application runs. "
        "The service exists. "
        "The database responds. "
        "The project owner is Elena Stone."
    )

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert not result.matches


def test_non_project_subject_is_not_inferred():

    result = scan_contextual_project_role(
        (
            "In Project Aurora, the team works. "
            "The project owner is Elena Stone."
        ),
        "Aurora pipeline",
        "project owner",
    )

    assert not result.matches


def test_conflicting_values_are_preserved():

    text = (
        "In Project Aurora, the team works. "
        "The project owner is Elena Stone. "
        "The project owner is Marcus Lee."
    )

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert {
        match.value
        for match in result.matches
    } == {
        "Elena Stone",
        "Marcus Lee",
    }


def test_pdf_line_wrapping():

    text = (
        "In Project Aurora, "
        "the team builds a local\n"
        "document assistant. "
        "The project owner is\n"
        "Elena Stone."
    )

    result = scan_contextual_project_role(
        text,
        "Project Aurora",
        "project owner",
    )

    assert len(result.matches) == 1

    assert (
        result.matches[0].value
        == "Elena Stone"
    )


def test_invalid_inputs_are_rejected():

    assert not scan_contextual_project_role(
        None,
        "Project Aurora",
        "project owner",
    ).matches

    assert not scan_contextual_project_role(
        "Some document text.",
        None,
        "project owner",
    ).matches
