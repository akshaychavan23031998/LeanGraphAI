"""Semantic search with minimum relevance filtering."""

from pathlib import Path

from leangraph_ai.config import (
    SearchConfig,
    VectorStoreConfig,
)

from leangraph_ai.retrieval import (
    SearchRequest,
    SemanticSearch,
)

from leangraph_ai.vector_store import VectorStoreEngine


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


def main():

    print("=" * 60)
    print("LeanGraphAI - Semantic Search")
    print("=" * 60)

    config = VectorStoreConfig(
        persist_directory=(
            PROJECT_ROOT / "data" / "vector_db"
        ),

        collection_name="leangraph_demo",
    )

    with VectorStoreEngine(
        config=config
    ) as vector_engine:

        print(
            f"Available documents: "
            f"{vector_engine.count()}"
        )

        search = SemanticSearch(
            vector_engine=vector_engine,

            config=SearchConfig(
                top_k=5,
                min_similarity=0.25,
                candidate_multiplier=3,
            ),
        )

        query = "I want to become an AI Engineer."

        for threshold in [0.0, 0.25, 0.5, 0.9]:

            print("\n" + "=" * 60)

            print(
                f"Minimum similarity: {threshold}"
            )

            response = search.search(
                SearchRequest(
                    query=query,

                    top_k=5,

                    min_similarity=threshold,
                )
            )

            for index, result in enumerate(
                response.results,

                start=1,
            ):

                print(f"\nRank: {index}")

                print(f"ID: {result.id}")

                print(f"Text: {result.text}")

                print(
                    f"Similarity: "
                    f"{result.similarity:.4f}"
                )

            print(
                f"\nCandidates retrieved: "
                f"{response.metrics.candidates_retrieved}"
            )

            print(
                f"Results returned: "
                f"{response.metrics.results_returned}"
            )

            print(
                f"Latency: "
                f"{response.metrics.execution_time_ms:.2f} ms"
            )

        print("\n" + "=" * 60)

        print("METADATA FILTERED SEARCH")

        response = search.search(
            SearchRequest(
                query="How is data stored?",

                top_k=5,

                min_similarity=0.2,

                where={
                    "category": "database"
                },
            )
        )

        for result in response.results:

            print(
                f"{result.id}: "
                f"{result.similarity:.4f} "
                f"{result.text}"
            )

        print("\nGenerative LLM calls: 0")


if __name__ == "__main__":
    main()