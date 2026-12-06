"""Demonstrate zero-LLM explicit fact extraction."""

import argparse
import importlib

from time import perf_counter

from leangraph_ai.retrieval.facts import (
    DeterministicFactExtractor,
)

from leangraph_ai.retrieval.passages import (
    PassageSelector,
)


demo = importlib.import_module(
    "09_multi_document_rag"
)


DEFAULT_QUESTIONS = [
    "Who is the project owner of Project Cedar?",
    "Who is the model runtime owner of Project Cedar?",
    "Who is the storage owner of Project Cedar?",
    "Who is the RAG pipeline owner of Project Cedar?",
    "Who is the graph owner of Project Cedar?",
    "What is the annual revenue of Project Cedar?",
    "Who is the finance director of Project Cedar?",
]


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default=None,
    )

    parser.add_argument(
        "--scope",
        default=None,
        help=(
            "Explicit trusted scope of the "
            "indexed corpus."
        ),
    )

    args = parser.parse_args()

    questions = (
        [args.query]
        if args.query
        else DEFAULT_QUESTIONS
    )

    extractor = DeterministicFactExtractor()

    selector = PassageSelector(
        max_passages=5,
    )

    with demo.build_system(
        generation_enabled=False
    ) as engine:

        print("=" * 60)
        print("LeanGraphAI - Deterministic Facts")
        print("=" * 60)

        print(
            f"Trusted corpus scope: {args.scope}"
        )

        for question in questions:

            start = perf_counter()

            retrieval = engine.document_search.search(
                query=question,
                top_k=8,
                min_similarity=0.25,
                allow_semantic_cache=False,
            )

            extraction_start = perf_counter()

            # Inspect every retrieved candidate,
            # not only the five highest-ranked passages.
            # This improves conflict detection.

            result = extractor.extract(
                question,
                retrieval.evidence,
                trusted_scope=args.scope,
            )

            extraction_ms = (
                perf_counter() - extraction_start
            ) * 1000

            passages = selector.select(
                question,
                retrieval.evidence,
            )

            elapsed_ms = (
                perf_counter() - start
            ) * 1000

            print("\n" + "=" * 60)
            print(f"Question: {question}")
            print("=" * 60)

            print(f"Status: {result.status}")
            print(f"Reason: {result.reason}")

            print(
                f"Answer: {result.value or 'None'}"
            )

            if result.facts:

                print("\nMATCHING FACTS")

                for fact in result.facts:

                    print(
                        f"\nValue: {fact.value}"
                    )

                    print(
                        fact.evidence.citation.label
                    )

                    print(fact.evidence.text)

                    print(
                        "Offsets: "
                        f"{fact.evidence.citation.start_char}:"
                        f"{fact.evidence.citation.end_char}"
                    )

            if passages:

                print("\nTOP RANKED PASSAGE")

                print(
                    passages[0].evidence.text
                )

            print("\nEXECUTION METRICS")

            print(
                f"Retrieval source: {retrieval.source}"
            )

            print(
                f"Total latency: {elapsed_ms:.4f} ms"
            )

            print(
                f"Fact extraction: {extraction_ms:.4f} ms"
            )

            print(
                f"Embedding calls: "
                f"{retrieval.metrics.embedding_calls}"
            )

            print(
                f"Vector queries: "
                f"{retrieval.metrics.vector_store_queries}"
            )

            print("Generative LLM calls: 0")


if __name__ == "__main__":

    main()