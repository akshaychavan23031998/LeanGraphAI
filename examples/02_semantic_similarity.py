"""Semantic similarity experiment."""

from leangraph_ai import (
    EmbeddingEngine,
    cosine_similarity,
)


def main() -> None:

    query = "I want to become an AI Engineer."

    sentences = [
        "I want to build artificial intelligence systems.",
        "My goal is to work in machine learning.",
        "I am learning Python programming.",
        "I enjoy watching cricket.",
        "The weather is sunny today.",
    ]

    engine = EmbeddingEngine()

    try:

        engine.load()

        query_result = engine.embed(query)
        results = engine.embed_batch(sentences)

        ranked_results = []

        for sentence, vector in zip(
            sentences,
            results.vectors,
            strict=True,
        ):

            score = cosine_similarity(
                query_result.vector,
                vector,
            )

            ranked_results.append(
                (sentence, score)
            )

        ranked_results.sort(
            key=lambda item: item[1],
            reverse=True,
        )

        print("=" * 60)
        print("LeanGraphAI - Semantic Similarity")
        print("=" * 60)

        print(f"\nQuery: {query}\n")

        for index, (sentence, score) in enumerate(
            ranked_results,
            start=1,
        ):

            print(f"Rank: {index}")
            print(f"Sentence: {sentence}")
            print(f"Similarity: {score:.4f}")
            print("-" * 60)

        print(
            f"\nBatch embedding time: "
            f"{results.execution_time_ms:.2f} ms"
        )

    finally:

        engine.unload()


if __name__ == "__main__":
    main()