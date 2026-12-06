"""Evaluate factual answer support against indexed PDFs."""

import importlib

from time import perf_counter

from leangraph_ai.retrieval.facts import (
    DeterministicFactExtractor,
)

from leangraph_ai.retrieval.validation import (
    AnswerSupportValidator,
)


demo = importlib.import_module(
    "09_multi_document_rag"
)


SCOPE = "Project Cedar"

QUESTION = (
    "Who is the project owner of Project Cedar?"
)


def main():

    validator = AnswerSupportValidator()

    extractor = DeterministicFactExtractor()

    results = []

    with demo.build_system(
        generation_enabled=False
    ) as engine:

        retrieval = engine.document_search.search(
            query=QUESTION,

            top_k=8,

            min_similarity=0.25,

            allow_semantic_cache=False,
        )

        evidence = retrieval.evidence

        fact = extractor.extract(
            QUESTION,

            evidence,

            trusted_scope=SCOPE,
        )

        if fact.status != "supported":

            raise RuntimeError(
                "Expected project ownership fact "
                "was not found."
            )

        correct_source = (
            fact.facts[0]
            .evidence
            .citation
            .citation_id
        )

        unrelated_source = next(
            (
                item.citation.citation_id

                for item in evidence

                if item.citation.filename
                == "llm_fundamentals.pdf"

                and "runtime owner"
                in " ".join(item.text.split()).lower()
            ),

            None,
        )

        if unrelated_source is None:

            raise RuntimeError(
                "Runtime ownership distractor "
                "was not retrieved."
            )

        cases = [
            (
                "Correct short answer",

                f"Mira Rao [{correct_source}]",

                "supported",
            ),

            (
                "Correct complete answer",

                "The project owner of Project Cedar "
                f"is Mira Rao. [{correct_source}]",

                "supported",
            ),

            (
                "Historical 3B failure - reconstructed",

                f"Neha Iyer [{unrelated_source}]",

                "insufficient",
            ),

            (
                "Correct answer with unrelated citation",

                f"Mira Rao [{unrelated_source}]",

                "insufficient",
            ),

            (
                "Incorrect value with correct citation",

                f"Neha Iyer [{correct_source}]",

                "contradicted",
            ),

            (
                "Invented citation",

                "Mira Rao [S999]",

                "invalid_citations",
            ),

            (
                "Missing citation",

                "Mira Rao",

                "invalid_citations",
            ),

            (
                "Additional unsupported claim",

                "Mira Rao owns the project and "
                "earns $10 million annually. "
                f"[{correct_source}]",

                "unverified",
            ),

            (
                "Negated answer",

                "The project owner is not Mira Rao. "
                f"[{correct_source}]",

                "unverified",
            ),

            (
                "Historical 1.5B abstention - reconstructed",

                "Insufficient evidence in the "
                "indexed documents.",

                "invalid_citations",
            ),
        ]

        print("=" * 60)

        print("LeanGraphAI - Answer Support Validation")

        print("=" * 60)

        print(f"Question: {QUESTION}")

        print(f"Trusted scope: {SCOPE}")

        print(
            f"Retrieved chunks: {len(evidence)}"
        )

        print(
            f"Correct citation: {correct_source}"
        )

        print(
            f"Unrelated citation: {unrelated_source}"
        )

        start = perf_counter()

        for label, answer, expected in cases:

            result = validator.validate(
                QUESTION,

                answer,

                evidence,

                retrieved_evidence=evidence,

                trusted_scope=SCOPE,
            )

            passed = (
                result.status == expected
            )

            results.append(
                (label, passed, result)
            )

            print("\n" + "=" * 60)

            print(f"Case: {label}")

            print(f"Answer: {answer}")

            print(f"Expected: {expected}")

            print(f"Actual: {result.status}")

            print(f"Reason: {result.reason}")

            print(
                f"Accepted: {result.accepted}"
            )

            print(
                f"Validation latency: "
                f"{result.execution_time_ms:.4f} ms"
            )

            print(
                f"Test: {'PASS' if passed else 'FAIL'}"
            )

        # Evaluate a missing factual attribute.

        revenue_question = (
            "What is the annual revenue "
            "of Project Cedar?"
        )

        revenue = engine.document_search.search(
            query=revenue_question,

            top_k=8,

            min_similarity=0.25,

            allow_semantic_cache=False,
        )

        if not revenue.evidence:

            raise RuntimeError(
                "Revenue test requires at least "
                "one unrelated retrieved passage."
            )

        citation_id = (
            revenue.evidence[0]
            .citation
            .citation_id
        )

        result = validator.validate(
            revenue_question,

            f"$10 million [{citation_id}]",

            revenue.evidence,

            trusted_scope=SCOPE,
        )

        passed = (
            result.status == "insufficient"
        )

        results.append(
            ("Invented annual revenue", passed, result)
        )

        print("\n" + "=" * 60)

        print("Case: Invented annual revenue")

        print("Expected: insufficient")

        print(f"Actual: {result.status}")

        print(f"Reason: {result.reason}")

        print(
            f"Test: {'PASS' if passed else 'FAIL'}"
        )

        elapsed_ms = (
            perf_counter() - start
        ) * 1000

        total = len(results)

        passed_count = sum(
            passed

            for _, passed, _ in results
        )

        validation_times = [
            result.execution_time_ms

            for _, _, result in results
        ]

        accepted_count = sum(
            result.accepted

            for _, _, result in results
        )

        print("\n" + "=" * 60)

        print("VALIDATION SUMMARY")

        print("=" * 60)

        print(f"Total cases: {total}")

        print(f"Passed: {passed_count}")

        print(f"Failed: {total - passed_count}")

        print(
            f"Expected outcome agreement: "
            f"{passed_count / total * 100:.2f}%"
        )

        print(
            f"Accepted answers: {accepted_count}"
        )

        print(
            f"Non-accepted answers: "
            f"{total - accepted_count}"
        )

        print(
            f"Mean validation latency: "
            f"{sum(validation_times) / total:.4f} ms"
        )

        print(
            f"Total experiment latency: "
            f"{elapsed_ms:.4f} ms"
        )

        print(
            f"Embedding calls: "
            f"{retrieval.metrics.embedding_calls + revenue.metrics.embedding_calls}"
        )

        print(
            f"Vector queries: "
            f"{retrieval.metrics.vector_store_queries + revenue.metrics.vector_store_queries}"
        )

        print("Generative LLM calls: 0")

        if passed_count != total:

            raise SystemExit(1)

        print("\nValidation experiment completed.")


if __name__ == "__main__":

    main()