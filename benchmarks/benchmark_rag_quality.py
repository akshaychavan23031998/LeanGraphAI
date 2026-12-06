"""Evaluate intelligent RAG quality and resource usage."""

import argparse
import importlib
import sys

from pathlib import Path

import psutil

from leangraph_ai.evaluation import (
    EvaluationCase,
    EvaluationRunner,
)


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "examples"),
)

demo = importlib.import_module(
    "14_intelligent_rag"
)


def ownership_case(
    case_id,
    attribute,
    answer,
    filename,
    page,
):

    return EvaluationCase(
        case_id=case_id,
        question=(
            f"Who is the {attribute} of Project Cedar?"
        ),
        expected_answer=answer,
        expected_sources=((filename, page),),
        accepted_answers=(
            f"The {attribute} is {answer}",
            (
                f"The {attribute} of Project Cedar "
                f"is {answer}"
            ),
        ),
        max_llm_calls=0,
    )


CASES = [

    EvaluationCase(
        case_id="metadata",
        question="How many documents are indexed?",
        expected_answer="There are 6 indexed documents.",
        expected_route="metadata",
        max_llm_calls=0,
    ),

    ownership_case(
        "project-owner",
        "project owner",
        "Mira Rao",
        "ai_fundamentals.pdf",
        1,
    ),

    ownership_case(
        "runtime-owner",
        "model runtime owner",
        "Neha Iyer",
        "llm_fundamentals.pdf",
        1,
    ),

    ownership_case(
        "storage-owner",
        "storage owner",
        "Lina Bose",
        "vector_databases.pdf",
        1,
    ),

    ownership_case(
        "pipeline-owner",
        "RAG pipeline owner",
        "Arjun Mehta",
        "rag_architecture.pdf",
        1,
    ),

    ownership_case(
        "graph-owner",
        "graph owner",
        "Arjun Mehta",
        "knowledge_graphs.pdf",
        3,
    ),

    EvaluationCase(
        case_id="missing-revenue",
        question=(
            "What is the annual revenue "
            "of Project Cedar?"
        ),
        expected_answer=None,
        expected_route="abstain",
        max_llm_calls=0,
    ),

    EvaluationCase(
        case_id="missing-director",
        question=(
            "Who is the finance director "
            "of Project Cedar?"
        ),
        expected_answer=None,
        expected_route="abstain",
        max_llm_calls=0,
    ),
]


def print_report(label, report):

    print("\n" + "=" * 60)
    print(label)
    print("=" * 60)

    for result in report.results:

        print(f"\nCase: {result.case_id}")

        print(f"Question: {result.question}")

        print(
            f"Expected: {result.expected_answer}"
        )

        print(
            f"Actual: {result.actual_answer}"
        )

        print(f"Route: {result.route}")

        print(
            f"Answer correct: {result.answer_correct}"
        )

        print(
            f"Sources correct: {result.sources_correct}"
        )

        print(
            f"Resource budget passed: "
            f"{result.resource_correct}"
        )

        print(
            f"Latency: "
            f"{result.execution_time_ms:.4f} ms"
        )

        print(
            f"LLM calls: "
            f"{result.generative_llm_calls}"
        )

        print(
            f"Result: {'PASS' if result.passed else 'FAIL'}"
        )

    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)

    print(f"Total cases: {report.total}")

    print(f"Passed: {report.passed}")

    print(
        f"Failed: {report.total - report.passed}"
    )

    print(
        f"Overall pass rate: "
        f"{report.accuracy * 100:.2f}%"
    )

    print(
        f"Correct answerable cases: "
        f"{report.correct_answerable_count}/"
        f"{report.answerable_count}"
    )

    print(
        f"False abstentions: {report.false_abstentions}"
    )

    print(
        f"Mean latency: "
        f"{report.mean_latency_ms:.4f} ms"
    )

    print(
        f"Embedding calls: "
        f"{sum(r.embedding_calls for r in report.results)}"
    )

    print(
        f"Vector queries: "
        f"{sum(r.vector_store_queries for r in report.results)}"
    )

    print(f"Generative LLM calls: {report.llm_calls}")

    print(f"Total generation tokens: {report.total_tokens}")


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--with-llm",
        action="store_true",
    )

    args = parser.parse_args()

    runner = EvaluationRunner()

    with demo.build_intelligent_system(
        generation_enabled=args.with_llm,
        trusted_scope="Project Cedar",
    ) as engine:

        report = runner.run(
            engine,
            CASES,
        )

        print_report(
            "INTELLIGENT AUTO EXECUTION",
            report,
        )

        cached = runner.run(
            engine,
            CASES,
        )

        print_report(
            "WARM CACHE AUTO EXECUTION",
            cached,
        )

        assert report.llm_calls == 0
        assert cached.llm_calls == 0

        if args.with_llm:

            # Explicit generation comparison.
            # Test only the known ownership question
            # on each installed local model.

            from dataclasses import replace

            case = replace(
                CASES[1],
                max_llm_calls=1,
            )

            for role in ("fast", "reasoning"):

                generated = runner.run(
                    engine,
                    [case],
                    mode="generate",
                    model_role=role,
                )

                print_report(
                    f"FORCED GENERATION - {role.upper()}",
                    generated,
                )

                result = generated.results[0]

                if result.generative_llm_calls == 0:

                    print(
                        "WARNING: Model generation "
                        "was not executed."
                    )

                elif result.route == "deterministic":

                    print(
                        "Generated answer was replaced "
                        "by a validated deterministic fact."
                    )

                elif result.route != "generate":

                    print(
                        "Generated answer was not accepted."
                    )

    process = psutil.Process()

    memory = psutil.virtual_memory()

    print("\nRESOURCE SUMMARY")

    print(
        f"Python process RSS: "
        f"{process.memory_info().rss / 1024**2:.2f} MiB"
    )

    print(
        f"Available system RAM: "
        f"{memory.available / 1024**3:.2f} GiB"
    )

    print(f"System RAM usage: {memory.percent}%")

    print("\nQuality benchmark completed.")


if __name__ == "__main__":

    main()