"""Benchmark deterministic, extractive and generated RAG."""

import argparse
import importlib
import statistics
import sys

from pathlib import Path
from uuid import uuid4

import psutil

from leangraph_ai.rag import RAGRequest


ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0,
    str(ROOT / "examples"),
)

demo = importlib.import_module(
    "09_multi_document_rag"
)


def summarize(label, responses):

    times = [
        response.metrics.execution_time_ms

        for response in responses
    ]

    print("\n" + "=" * 60)

    print(label)

    print("=" * 60)

    print(f"Requests: {len(responses)}")

    print(
        f"Mean latency: "
        f"{statistics.mean(times):.4f} ms"
    )

    print(
        f"Median latency: "
        f"{statistics.median(times):.4f} ms"
    )

    print(
        f"Minimum latency: {min(times):.4f} ms"
    )

    print(
        f"Maximum latency: {max(times):.4f} ms"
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
        f"Generative LLM calls: "
        f"{sum(r.metrics.generative_llm_calls for r in responses)}"
    )

    print(
        f"Generation tokens: "
        f"{sum(r.metrics.total_tokens for r in responses)}"
    )

    print(
        f"Execution routes: "
        f"{[r.route for r in responses]}"
    )

    return statistics.median(times)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--with-llm",

        action="store_true",

        help="Also benchmark both local models.",
    )

    args = parser.parse_args()

    process = psutil.Process()

    run_path = (
        ROOT
        / "data"
        / "benchmarks"
        / "rag"
        / f"run-{uuid4().hex[:8]}"
    )

    request = RAGRequest(
        query="Who is the project owner of Project Cedar?",

        mode="extractive",
    )

    print("=" * 60)

    print("LeanGraphAI - RAG Benchmark")

    print("=" * 60)

    # Baseline without retrieval cache.

    with demo.build_system(
        generation_enabled=False,

        cache_enabled=False,

        cache_path=run_path / "baseline.sqlite3",
    ) as engine:

        engine.ask(request)

        normal = [
            engine.ask(request)

            for _ in range(20)
        ]

    normal_median = summarize(
        "UNCACHED EXTRACTIVE RETRIEVAL",
        normal,
    )

    # Cached retrieval and metadata paths.

    with demo.build_system(
        generation_enabled=args.with_llm,

        cache_enabled=True,

        cache_path=run_path / "cached.sqlite3",
    ) as engine:

        metadata_request = RAGRequest(
            query="How many documents are indexed?"
        )

        engine.ask(metadata_request)

        metadata = [
            engine.ask(metadata_request)

            for _ in range(20)
        ]

        summarize(
            "DETERMINISTIC METADATA EXECUTION",
            metadata,
        )

        engine.ask(request)

        cached = [
            engine.ask(request)

            for _ in range(20)
        ]

        cached_median = summarize(
            "CACHED EXTRACTIVE RETRIEVAL",
            cached,
        )

        for response in metadata:

            assert response.route == "metadata"

            assert response.metrics.embedding_calls == 0

            assert response.metrics.vector_store_queries == 0

            assert response.metrics.generative_llm_calls == 0

        for response in cached:

            assert response.metrics.embedding_calls == 0

            assert response.metrics.vector_store_queries == 0

            assert response.metrics.generative_llm_calls == 0

            assert response.retrieval_source == "exact_cache"

            assert response.answer == normal[0].answer

            assert response.citations == normal[0].citations

        print(
            "\nCached evidence consistency: PASSED"
        )

        print(
            f"Observed cache speed ratio: "
            f"{normal_median / max(cached_median, 1e-9):.2f}x"
        )

        if args.with_llm:

            for role in [
                "fast",
                "reasoning",
            ]:

                response = engine.ask(
                    RAGRequest(
                        query=(
                            "Who is the project owner "
                            "of Project Cedar?"
                        ),

                        mode="generate",

                        model_role=role,
                    )
                )

                summarize(
                    f"LOCAL GENERATION - {role.upper()}",

                    [response],
                )

                demo.print_response(response)

                if response.route != "generate":

                    print(
                        "\nGeneration was not accepted. "
                        "Review the fallback reason."
                    )

        else:

            print(
                "\nLocal generation benchmark skipped."
            )

    print("\n" + "=" * 60)

    print("RESOURCE SUMMARY")

    print("=" * 60)

    print(
        f"Process RSS: "
        f"{process.memory_info().rss / 1024**2:.2f} MiB"
    )

    memory = psutil.virtual_memory()

    print(
        f"Available system RAM: "
        f"{memory.available / 1024**3:.2f} GiB"
    )

    print(
        f"System RAM usage: {memory.percent}%"
    )

    print(
        f"Benchmark directory: {run_path}"
    )

    print("\nBenchmark completed.")


if __name__ == "__main__":

    main()