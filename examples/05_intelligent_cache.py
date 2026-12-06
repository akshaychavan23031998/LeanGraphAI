"""Exact and semantic retrieval cache demonstration."""

from pathlib import Path

from leangraph_ai.cache import (
    CacheEngine,
    CacheScope,
)

from leangraph_ai.config import (
    CacheConfig,
    SearchConfig,
    VectorStoreConfig,
)

from leangraph_ai.retrieval import (
    SemanticSearch,
    SearchRequest,
)

from leangraph_ai.vector_store import VectorStoreEngine


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


def print_response(response):

    print("\n" + "-" * 60)

    print(f"Query: {response.query}")

    print(f"Source: {response.source}")

    print(
        f"Approximate reuse: "
        f"{response.approximate}"
    )

    print(
        f"Cache hit: "
        f"{response.metrics.cache_hit}"
    )

    print(
        f"Embedding calls: "
        f"{response.metrics.embedding_calls}"
    )

    print(
        f"Vector database queries: "
        f"{response.metrics.vector_store_queries}"
    )

    print(
        f"Latency: "
        f"{response.metrics.execution_time_ms:.2f} ms"
    )

    if response.metrics.cache_similarity is not None:

        print(
            f"Cached query similarity: "
            f"{response.metrics.cache_similarity:.4f}"
        )

    for result in response.results:

        print(
            f"\n{result.id}: "
            f"{result.similarity:.4f}"
        )

        print(result.text)


def main():

    database_path = (
        PROJECT_ROOT
        / "data"
        / "vector_db"
    )

    with VectorStoreEngine(
        config=VectorStoreConfig(
            persist_directory=database_path,

            collection_name="leangraph_demo",
        )
    ) as vector_engine:

        search = SemanticSearch(
            vector_engine=vector_engine,

            config=SearchConfig(
                top_k=2,

                min_similarity=0.25,
            ),
        )

        info = vector_engine.info()

        scope = CacheScope(
            collection_name=info.name,

            corpus_version="demo-v1",

            embedding_model=info.embedding_model,

            embedding_revision=(
                vector_engine.store.embedding_revision
            ),

            embedding_dimensions=(
                info.embedding_dimensions
            ),

            namespace=str(
                database_path.resolve()
            ),

            principal_id="local-demo",
        )

        cache = CacheEngine(
            search_service=search,

            scope=scope,

            config=CacheConfig(
                database_path=(
                    PROJECT_ROOT
                    / "data"
                    / "cache"
                    / "retrieval_cache.sqlite3"
                ),

                semantic_cache_enabled=True,

                semantic_similarity_threshold=0.97,

                ttl_seconds=3600,

                max_entries=1000,
            ),
        )

        print("=" * 60)

        print("LeanGraphAI - Intelligent Cache")

        print("=" * 60)

        print(
            f"Existing active cache entries: "
            f"{cache.count()}"
        )

        queries = [
            "I want to become an AI Engineer.",
            "I want to become an AI Engineer.",
            "I want to become an AI Engineer!",
            "How is data stored in databases?",
            "How is data stored in databases?",
        ]

        total_embedding_calls = 0

        total_vector_queries = 0

        total_cache_hits = 0

        for query in queries:

            response = cache.search(
                SearchRequest(
                    query=query,

                    top_k=2,

                    min_similarity=0.25,

                    allow_semantic_cache=True,
                )
            )

            print_response(response)

            total_embedding_calls += (
                response.metrics.embedding_calls
            )

            total_vector_queries += (
                response.metrics.vector_store_queries
            )

            total_cache_hits += int(
                response.metrics.cache_hit
            )

        print("\n" + "=" * 60)

        print("EXECUTION SUMMARY")

        print("=" * 60)

        print(
            f"Total requests: "
            f"{len(queries)}"
        )

        print(
            f"Cache hits: "
            f"{total_cache_hits}"
        )

        print(
            f"Cache hit rate: "
            f"{total_cache_hits / len(queries) * 100:.2f}%"
        )

        print(
            f"Embedding calls: "
            f"{total_embedding_calls}"
        )

        print(
            f"Vector database queries: "
            f"{total_vector_queries}"
        )

        print(
            f"Active cache entries: "
            f"{cache.count()}"
        )

        print("Generative LLM calls: 0")


if __name__ == "__main__":
    main()