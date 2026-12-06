"""Benchmark normal retrieval and intelligent caching."""

import statistics

from pathlib import Path
from uuid import uuid4

import psutil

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


def summarize(label, responses):

    timings = [
        response.metrics.execution_time_ms

        for response in responses
    ]

    print("\n" + "-" * 60)

    print(label)

    print(
        f"Requests: {len(responses)}"
    )

    print(
        f"Mean latency: "
        f"{statistics.mean(timings):.2f} ms"
    )

    print(
        f"Median latency: "
        f"{statistics.median(timings):.2f} ms"
    )

    print(
        f"Minimum latency: "
        f"{min(timings):.2f} ms"
    )

    print(
        f"Maximum latency: "
        f"{max(timings):.2f} ms"
    )

    print(
        f"Total embedding calls: "
        f"{sum(r.metrics.embedding_calls for r in responses)}"
    )

    print(
        f"Vector database queries: "
        f"{sum(r.metrics.vector_store_queries for r in responses)}"
    )

    print(
        f"Cache hits: "
        f"{sum(r.metrics.cache_hit for r in responses)}"
    )

    return statistics.median(timings)


def main():

    process = psutil.Process()

    database_path = (
        PROJECT_ROOT
        / "data"
        / "vector_db"
    )

    cache_path = (
        PROJECT_ROOT
        / "data"
        / "benchmarks"
        / "cache"
        / f"run-{uuid4().hex[:8]}.sqlite3"
    )

    print("=" * 60)

    print("LeanGraphAI - Cache Benchmark")

    print("=" * 60)

    with VectorStoreEngine(
        config=VectorStoreConfig(
            persist_directory=database_path,

            collection_name="leangraph_demo",
        )
    ) as vector_engine:

        if vector_engine.count() == 0:

            raise RuntimeError(
                "Run examples/03_vector_database.py first."
            )

        service = SemanticSearch(
            vector_engine=vector_engine,

            config=SearchConfig(
                top_k=2,

                min_similarity=0.25,
            ),
        )

        info = vector_engine.info()

        scope = CacheScope(
            collection_name=info.name,

            corpus_version="benchmark-v1",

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

            principal_id="benchmark-user",
        )

        cache = CacheEngine(
            search_service=service,

            scope=scope,

            config=CacheConfig(
                database_path=cache_path,

                semantic_cache_enabled=True,

                semantic_similarity_threshold=0.97,
            ),
        )

        request = SearchRequest(
            query="I want to become an AI Engineer.",

            top_k=2,

            min_similarity=0.25,
        )

        # Warm up before recording measurements.

        service.search(request)

        # Experiment 1: Normal retrieval

        normal_responses = [
            service.search(request)

            for _ in range(20)
        ]

        normal_median = summarize(
            "NORMAL RETRIEVAL",

            normal_responses,
        )

        # Experiment 2: Exact cache hit

        cache.search(request)

        exact_responses = [
            cache.search(request)

            for _ in range(20)
        ]

        exact_median = summarize(
            "EXACT CACHE RETRIEVAL",

            exact_responses,
        )

        print(
            f"\nObserved median speed ratio: "
            f"{normal_median / max(exact_median, 1e-9):.2f}x"
        )

        print(
            f"Median latency reduction: "
            f"{(1 - exact_median / max(normal_median, 1e-9)) * 100:.2f}%"
        )

        # Verify returned IDs remain identical.

        original_ids = [
            result.id

            for result in normal_responses[0].results
        ]

        cached_ids = [
            result.id

            for result in exact_responses[0].results
        ]

        assert original_ids == cached_ids

        # Experiment 3: Semantic cache preparation

        cache.invalidate()

        prepared = cache.search(
            SearchRequest(
                query=request.query,

                top_k=2,

                min_similarity=0.25,

                allow_semantic_cache=True,
            )
        )

        summarize(
            "SEMANTIC CACHE PREPARATION",

            [prepared],
        )

        # Experiment 4: Semantic query variation

        semantic_responses = [

            cache.search(
                SearchRequest(
                    query=(
                        "I want to become an AI Engineer!"
                    ),

                    top_k=2,

                    min_similarity=0.25,

                    allow_semantic_cache=True,
                )
            )

            for _ in range(20)
        ]

        semantic_hits = [
            response

            for response in semantic_responses

            if response.source == "semantic_cache"
        ]

        fallback_count = sum(
            response.source == "vector_store"

            for response in semantic_responses
        )

        exact_hits = sum(
            response.source == "exact_cache"

            for response in semantic_responses
        )

        summarize(
            "QUERY VARIATION RETRIEVAL",

            semantic_responses,
        )

        print(
            f"Semantic hits: {len(semantic_hits)}"
        )

        print(
            f"Normal retrieval fallbacks: {fallback_count}"
        )

        print(
            f"Exact cache hits after fallback: {exact_hits}"
        )

        print(
            f"\nCache database size: "
            f"{cache_path.stat().st_size / 1024:.2f} KiB"
        )

        print(
            f"Process RSS: "
            f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
        )

        print(
            f"Available system RAM: "
            f"{psutil.virtual_memory().available / 1024 ** 3:.2f} GiB"
        )

        print(f"Cache database: {cache_path}")

        print("Generative LLM calls: 0")

        print("\nBenchmark completed.")


if __name__ == "__main__":
    main()