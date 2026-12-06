"""Compare semantic ranking with lightweight hybrid retrieval."""

import argparse
import importlib

from time import perf_counter

from leangraph_ai.retrieval.reranker import (
    HybridReranker,
)

from leangraph_ai.retrieval.passages import (
    PassageSelector,
)


demo = importlib.import_module(
    "09_multi_document_rag"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default=(
            "Who is the project owner of Project Cedar?"
        ),
    )

    args = parser.parse_args()

    query = args.query

    reranker = HybridReranker()

    selector = PassageSelector(
        reranker=reranker,
        max_passages=5,
    )

    with demo.build_system(
        generation_enabled=False
    ) as engine:

        retrieval = engine.document_search.search(
            query=query,
            top_k=8,
            min_similarity=0.25,
            allow_semantic_cache=False,
        )

        print("=" * 60)
        print("LeanGraphAI - Retrieval Quality")
        print("=" * 60)

        print(f"\nQuestion: {query}")

        print(
            f"Corpus version: {retrieval.corpus_version}"
        )

        print(
            f"Retrieval source: {retrieval.source}"
        )

        original_context = engine.context_builder.build(
            query,
            retrieval.evidence,
        )

        print("\nORIGINAL SEMANTIC RANKING")
        print("=" * 60)

        for index, item in enumerate(
            retrieval.evidence,
            start=1,
        ):

            print(
                f"{index}. {item.citation.label} | "
                f"score={item.similarity:.4f}"
            )

        start = perf_counter()

        reranked = reranker.rerank(
            query,
            retrieval.evidence,
        )

        reranking_ms = (
            perf_counter() - start
        ) * 1000

        print("\nHYBRID RANKING")
        print("=" * 60)

        for index, item in enumerate(
            reranked,
            start=1,
        ):

            print(
                f"\n{index}. "
                f"{item.evidence.citation.label}"
            )

            print(
                f"Semantic: {item.semantic_score:.4f}"
            )

            print(
                f"Lexical: {item.lexical_score:.4f}"
            )

            print(
                f"Phrase: {item.phrase_score:.4f}"
            )

            print(
                f"Combined: {item.combined_score:.4f}"
            )

        start = perf_counter()

        passages = selector.select(
            query,
            retrieval.evidence,
        )

        passage_ms = (
            perf_counter() - start
        ) * 1000

        print("\nSELECTED PRECISE PASSAGES")
        print("=" * 60)

        for item in passages:

            evidence = item.evidence

            print(f"\n{evidence.citation.label}")

            print(
                f"Parent citation: "
                f"{item.parent_citation_id}"
            )

            print(f"Score: {item.score:.4f}")

            print(
                f"Offsets: "
                f"{evidence.citation.start_char}:"
                f"{evidence.citation.end_char}"
            )

            print(evidence.text)

        original_bytes = sum(
            len(item.text.encode("utf-8"))
            for item in original_context.evidence
        )

        selected_bytes = sum(
            len(item.evidence.text.encode("utf-8"))
            for item in passages
        )

        print("\nQUALITY AND PERFORMANCE SUMMARY")
        print("=" * 60)

        print(
            f"Original retrieved chunks: "
            f"{len(retrieval.evidence)}"
        )

        print(
            f"Original context chunks: "
            f"{len(original_context.evidence)}"
        )

        print(
            f"Original prompt bytes: "
            f"{original_context.prompt_bytes}"
        )

        print(
            f"Original evidence text bytes: "
            f"{original_bytes}"
        )

        print(
            f"Selected passages: {len(passages)}"
        )

        print(
            f"Selected evidence text bytes: "
            f"{selected_bytes}"
        )

        if original_bytes:

            reduction = (
                1 - selected_bytes / original_bytes
            ) * 100

            print(
                f"Evidence text reduction: "
                f"{reduction:.2f}%"
            )

        print(
            f"Reranking latency: "
            f"{reranking_ms:.4f} ms"
        )

        print(
            f"Passage selection latency: "
            f"{passage_ms:.4f} ms"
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

        print("\nExperiment completed.")


if __name__ == "__main__":
    main()