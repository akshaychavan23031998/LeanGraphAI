"""Benchmark optimized tiered retrieval caching."""

import statistics

from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import psutil

from leangraph_ai.cache import (
    CacheEngine,
    CacheScope,
    SQLiteExactCache,
    TieredCache,
)

from leangraph_ai.config import (
    CacheConfig,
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


def summarize(
    label,
    responses,
):

    timings = [
        response.metrics.execution_time_ms

        for response in responses
    ]

    median = statistics.median(timings)

    print("\n" + "-" * 60)

    print(label)

    print(f"Requests: {len(responses)}")

    print(
        f"Mean latency: "
        f"{statistics.mean(timings):.4f} ms"
    )

    print(
        f"Median latency: "
        f"{median:.4f} ms"
    )

    print(
        f"Minimum latency: "
        f"{min(timings):.4f} ms"
    )

    print(
        f"Maximum latency: "
        f"{max(timings):.4f} ms"
    )

    print(
        f"Embedding calls: "
        f"{sum(r.metrics.embedding_calls for r in responses)}"
    )

    print(
        f"Vector queries: "
        f"{sum(r.metrics.vector_store_queries for r in responses)}"
    )

    print(
        f"Cache hits: "
        f"{sum(r.metrics.cache_hit for r in responses)}"
    )

    return median


def result_signature(response):

    return [
        (
            result.id,
            result.text,
            result.metadata,
            result.similarity,
            result.distance,
        )

        for result in response.results
    ]


def main():

    print("=" * 60)

    print("LeanGraphAI - Tiered Cache Benchmark")

    print("=" * 60)

    process = psutil.Process()

    database_path = (
        PROJECT_ROOT
        / "data"
        / "vector_db"
    )

    run_directory = (
        PROJECT_ROOT
        / "data"
        / "benchmarks"
        / "tiered_cache"
        / f"run-{uuid4().hex[:8]}"
    )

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

            corpus_version="tiered-benchmark-v1",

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

        request = SearchRequest(
            query="I want to become an AI Engineer.",

            top_k=2,

            min_similarity=0.25,
        )

        # Warm up model and retrieval path.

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

        config = CacheConfig(
            database_path=(
                run_directory
                / "retrieval_cache.sqlite3"
            ),

            semantic_cache_enabled=False,

            memory_cache_enabled=True,

            memory_cache_max_entries=128,

            memory_cache_max_bytes=(
                16 * 1024 * 1024
            ),
        )

        persistent = SQLiteExactCache(
            config
        )

        # Experiment 2: Optimized SQLite only

        sqlite_engine = CacheEngine(
            search_service=service,

            scope=scope,

            config=replace(
                config,

                memory_cache_enabled=False,
            ),

            backend=persistent,
        )

        sqlite_engine.search(request)

        sqlite_responses = [

            sqlite_engine.search(request)

            for _ in range(20)
        ]

        sqlite_median = summarize(
            "OPTIMIZED SQLITE CACHE",

            sqlite_responses,
        )

        # Experiment 3: Tiered L2 hits with empty L1

        backend = TieredCache(
            config=config,

            persistent_backend=persistent,
        )

        tiered_engine = CacheEngine(
            search_service=service,

            scope=scope,

            config=config,

            backend=backend,
        )

        l2_responses = []

        for _ in range(20):

            backend.clear_memory()

            l2_responses.append(
                tiered_engine.search(request)
            )

        l2_median = summarize(
            "TIERED CACHE - L2 DISK HITS",

            l2_responses,
        )

        # Experiment 4: Warm L1 memory cache

        tiered_engine.search(request)

        l1_responses = [

            tiered_engine.search(request)

            for _ in range(20)
        ]

        l1_median = summarize(
            "TIERED CACHE - L1 MEMORY HITS",

            l1_responses,
        )

        # Verify exact cached output consistency.

        original = result_signature(
            normal_responses[0]
        )

        for response in (
            sqlite_responses
            + l2_responses
            + l1_responses
        ):

            assert (
                result_signature(response)
                == original
            )

            assert response.metrics.embedding_calls == 0

            assert response.metrics.vector_store_queries == 0

        print("\n" + "=" * 60)

        print("PERFORMANCE COMPARISON")

        print("=" * 60)

        print(
            f"Normal retrieval: "
            f"{normal_median:.4f} ms"
        )

        print(
            f"Optimized SQLite: "
            f"{sqlite_median:.4f} ms"
        )

        print(
            f"Tiered L2 hit: "
            f"{l2_median:.4f} ms"
        )

        print(
            f"Tiered L1 hit: "
            f"{l1_median:.4f} ms"
        )

        print(
            f"\nL1 speed ratio vs normal: "
            f"{normal_median / max(l1_median, 1e-9):.2f}x"
        )

        print(
            f"L1 latency reduction vs normal: "
            f"{(1 - l1_median / max(normal_median, 1e-9)) * 100:.2f}%"
        )

        print(
            f"SQLite speed ratio vs normal: "
            f"{normal_median / max(sqlite_median, 1e-9):.2f}x"
        )

        print(
            f"\nTiered cache statistics: "
            f"{backend.stats()}"
        )

        disk_size = sum(
            path.stat().st_size

            for path in run_directory.rglob("*")

            if path.is_file()
        )

        print(
            f"Cache database files: "
            f"{disk_size / 1024:.2f} KiB"
        )

        print(
            f"Process RSS: "
            f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
        )

        print(
            f"Available system RAM: "
            f"{psutil.virtual_memory().available / 1024 ** 3:.2f} GiB"
        )

        print("Cached output consistency: PASSED")

        print("Generative LLM calls: 0")

        print(
            f"Benchmark directory: "
            f"{run_directory}"
        )

        print("\nBenchmark completed.")


if __name__ == "__main__":

    main()