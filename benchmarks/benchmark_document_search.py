"""Benchmark persistent multi-document evidence retrieval."""

import statistics

from pathlib import Path
from uuid import uuid4

import psutil

from leangraph_ai.config import (
    CacheConfig,
    DocumentConfig,
    IndexConfig,
    VectorStoreConfig,
)

from leangraph_ai.documents import DocumentEngine

from leangraph_ai.indexing import IndexEngine

from leangraph_ai.retrieval.document_search import (
    DocumentSearch,
)

from leangraph_ai.vector_store import VectorStoreEngine


ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data"


def summarize(label, responses):

    timings = [
        response.metrics.execution_time_ms
        for response in responses
    ]

    print("\n" + "-" * 60)
    print(label)

    print(f"Requests: {len(responses)}")

    print(
        f"Mean latency: "
        f"{statistics.mean(timings):.4f} ms"
    )

    median = statistics.median(timings)

    print(f"Median latency: {median:.4f} ms")

    print(f"Minimum latency: {min(timings):.4f} ms")

    print(f"Maximum latency: {max(timings):.4f} ms")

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


def signature(response):

    return [
        (
            evidence.text,
            evidence.citation,
            evidence.similarity,
        )
        for evidence in response.evidence
    ]


def main():

    process = psutil.Process()

    run_path = (
        DATA / "benchmarks"
        / "document_search"
        / f"run-{uuid4().hex[:8]}"
    )

    index_config = IndexConfig(
        registry_path=(
            DATA / "indexing" / "registry.sqlite3"
        ),
    )

    with DocumentEngine(
        DocumentConfig(
            registry_path=(
                DATA / "documents" / "registry.sqlite3"
            ),
        )
    ) as documents:

        with VectorStoreEngine(
            config=VectorStoreConfig(
                persist_directory=DATA / "vector_db",
                collection_name=index_config.collection_name,
            )
        ) as vectors:

            index = IndexEngine(
                document_engine=documents,
                vector_engine=vectors,
                config=index_config,
            )

            snapshot = index.snapshot()

            if not snapshot.documents:
                raise RuntimeError(
                    "Run examples/07_multi_document_search.py first."
                )

            print("=" * 60)
            print("LeanGraphAI - Document Search Benchmark")
            print("=" * 60)

            print(
                f"Published documents: "
                f"{len(snapshot.documents)}"
            )

            print(
                f"Published chunks: {snapshot.chunk_count}"
            )

            print(
                f"Corpus version: {snapshot.corpus_version}"
            )

            normal = DocumentSearch(
                index_engine=index,

                cache_config=CacheConfig(
                    enabled=False,
                    database_path=run_path / "disabled.sqlite3",
                ),
            )

            cached = DocumentSearch(
                index_engine=index,

                cache_config=CacheConfig(
                    database_path=run_path / "enabled.sqlite3",
                ),
            )

            query = (
                "How do embeddings, vector databases "
                "and language models work together in RAG?"
            )

            # Warm up both paths before measurement.

            normal.search(query)

            cached.search(query)

            normal_responses = [
                normal.search(query)
                for _ in range(20)
            ]

            exact_responses = [
                cached.search(query)
                for _ in range(20)
            ]

            normal_median = summarize(
                "NORMAL MULTI-DOCUMENT RETRIEVAL",
                normal_responses,
            )

            exact_median = summarize(
                "WARM EXACT CACHE RETRIEVAL",
                exact_responses,
            )

            original = signature(
                normal_responses[0]
            )

            for response in exact_responses:

                assert signature(response) == original

                assert response.metrics.embedding_calls == 0

                assert response.metrics.vector_store_queries == 0

            print("\n" + "=" * 60)
            print("BENCHMARK SUMMARY")
            print("=" * 60)

            print(
                f"Observed speed ratio: "
                f"{normal_median / max(exact_median, 1e-9):.2f}x"
            )

            print(
                f"Latency reduction: "
                f"{(1 - exact_median / max(normal_median, 1e-9)) * 100:.2f}%"
            )

            print(
                f"Documents represented: "
                f"{exact_responses[0].document_count}"
            )

            print(
                f"Evidence chunks: "
                f"{len(exact_responses[0].evidence)}"
            )

            print("Cached evidence consistency: PASSED")

            print(
                f"Process RSS: "
                f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
            )

            print(
                f"Available system RAM: "
                f"{psutil.virtual_memory().available / 1024 ** 3:.2f} GiB"
            )

            print("Generative LLM calls: 0")

            print(f"Benchmark directory: {run_path}")


if __name__ == "__main__":
    main()