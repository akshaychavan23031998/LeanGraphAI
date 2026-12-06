"""Tests for the RAG evaluation framework."""

from leangraph_ai.evaluation import (
    EvaluationCase,
    EvaluationReport,
    EvaluationRunner,
)

from leangraph_ai.rag import (
    RAGMetrics,
    RAGResponse,
)

from test_rag import make_evidence


def make_response(
    answer="Alice Smith [S1]",
    route="deterministic",
    calls=0,
):

    return RAGResponse(
        query="Who is the owner?",
        answer=answer,
        route=route,
        reason="Test response.",
        corpus_version=1,
        metrics=RAGMetrics(
            execution_time_ms=10,
            generative_llm_calls=calls,
        ),
        citations=[
            make_evidence().citation
        ],
    )


def test_correct_expected_answer():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(),
    )

    assert result.passed


def test_wrong_expected_answer():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Bob Jones",
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(),
    )

    assert not result.answer_correct


def test_expected_abstention():

    case = EvaluationCase(
        case_id="1",
        question="What is the revenue?",
        expected_answer=None,
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(
            answer="Insufficient evidence.",
            route="abstain",
        ),
    )

    assert result.passed


def test_false_abstention():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(
            answer="Insufficient evidence.",
            route="abstain",
        ),
    )

    report = EvaluationReport(
        results=[result]
    )

    assert not result.passed
    assert report.false_abstentions == 1


def test_resource_budget():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
        max_llm_calls=0,
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(calls=1),
    )

    assert not result.resource_correct
    assert not result.passed


def test_wrong_source():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
        expected_sources=(
            ("wrong.pdf", 99),
        ),
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(),
    )

    assert not result.sources_correct


def test_correct_source():

    response = make_response()

    citation = response.citations[0]

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
        expected_sources=(
            (
                citation.filename,
                citation.page_number,
            ),
        ),
    )

    result = EvaluationRunner().evaluate_response(
        case,
        response,
    )

    assert result.sources_correct
    assert result.passed


def test_accepted_alternative():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
        accepted_answers=(
            "The owner is Alice Smith",
        ),
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(
            answer="The owner is Alice Smith. [S1]"
        ),
    )

    assert result.passed


def test_extra_claim_not_accepted():

    case = EvaluationCase(
        case_id="1",
        question="Who is the owner?",
        expected_answer="Alice Smith",
    )

    result = EvaluationRunner().evaluate_response(
        case,
        make_response(
            answer=(
                "Alice Smith earns $10 million. [S1]"
            )
        ),
    )

    assert not result.passed


def test_empty_report():

    report = EvaluationReport()

    assert report.total == 0
    assert report.accuracy == 0
    assert report.mean_latency_ms == 0
    assert report.llm_calls == 0