"""Run repeatable evidence-aware evaluation cases."""

import re

from leangraph_ai.rag import RAGRequest

from .schemas import (
    EvaluationCase,
    EvaluationReport,
    EvaluationResult,
)


class EvaluationRunner:

    CITATIONS = re.compile(
        r"\[(?:S|P)[1-9][0-9]*\]"
    )

    @classmethod
    def normalize(cls, text: str) -> str:

        text = cls.CITATIONS.sub("", text)

        return " ".join(
            text.casefold().split()
        ).rstrip(".")

    def evaluate_response(
        self,
        case: EvaluationCase,
        response,
    ) -> EvaluationResult:

        if case.expected_answer is None:

            answer_correct = (
                response.route == "abstain"
            )

        else:

            expected = {
                self.normalize(case.expected_answer),
                *(
                    self.normalize(value)
                    for value in case.accepted_answers
                ),
            }

            answer_correct = (
                response.route != "abstain"
                and self.normalize(response.answer)
                in expected
            )

        actual_sources = {
            (
                citation.filename,
                citation.page_number,
            )
            for citation in response.citations
        }

        sources_correct = set(
            case.expected_sources
        ).issubset(actual_sources)

        route_correct = (
            case.expected_route is None
            or response.route == case.expected_route
        )

        metrics = response.metrics

        resource_correct = (
            case.max_llm_calls is None
            or metrics.generative_llm_calls
            <= case.max_llm_calls
        )

        return EvaluationResult(
            case_id=case.case_id,
            question=case.question,
            expected_answer=case.expected_answer,
            actual_answer=response.answer,
            route=response.route,
            answer_correct=answer_correct,
            sources_correct=sources_correct,
            route_correct=route_correct,
            resource_correct=resource_correct,
            execution_time_ms=metrics.execution_time_ms,
            embedding_calls=metrics.embedding_calls,
            vector_store_queries=metrics.vector_store_queries,
            generative_llm_calls=metrics.generative_llm_calls,
            total_tokens=metrics.total_tokens,
        )

    def run(
        self,
        engine,
        cases: list[EvaluationCase],
        mode="auto",
        model_role=None,
    ) -> EvaluationReport:

        report = EvaluationReport()

        for case in cases:

            response = engine.ask(
                RAGRequest(
                    query=case.question,
                    mode=mode,
                    model_role=model_role,
                )
            )

            result = self.evaluate_response(
                case,
                response,
            )

            report.results.append(result)

        return report