"""Performance benchmark for local embedding generation."""

import gc
import statistics
from time import perf_counter

import psutil

from leangraph_ai import EmbeddingEngine
from leangraph_ai.config import EmbeddingConfig


GB = 1024 ** 3
MB = 1024 ** 2


def print_memory(label, process):

    memory = psutil.virtual_memory()

    print(f"\n{label}")
    print("-" * 60)

    print(
        f"System RAM used: "
        f"{(memory.total - memory.available) / GB:.2f} GB"
    )

    print(
        f"System RAM available: "
        f"{memory.available / GB:.2f} GB"
    )

    print(
        f"System RAM utilization: "
        f"{memory.percent:.1f}%"
    )

    print(
        f"Python process RSS: "
        f"{process.memory_info().rss / MB:.2f} MB"
    )


def main():

    process = psutil.Process()

    engine = EmbeddingEngine(
        config=EmbeddingConfig(
            device="cpu",
            batch_size=8,
            num_threads=2,
            local_files_only=True,
        )
    )

    print("=" * 60)
    print("LeanGraphAI - Embedding Benchmark")
    print("=" * 60)

    print(f"Logical CPU cores: {psutil.cpu_count()}")
    print(
        f"Physical CPU cores: "
        f"{psutil.cpu_count(logical=False)}"
    )

    print_memory(
        "Before model loading",
        process,
    )

    try:

        start = perf_counter()

        engine.load()

        loading_time = perf_counter() - start

        print(
            f"\nModel loading time: "
            f"{loading_time:.2f} seconds"
        )

        print_memory(
            "After model loading",
            process,
        )

        # Warm-up inference
        engine.embed(
            "Warm-up embedding request."
        )

        timings = []

        print("\nSingle-text benchmark")
        print("-" * 60)

        for index in range(10):

            result = engine.embed(
                "Artificial intelligence helps "
                "developers build intelligent systems."
            )

            timings.append(
                result.execution_time_ms
            )

            print(
                f"Run {index + 1}: "
                f"{result.execution_time_ms:.2f} ms"
            )

        print(
            f"\nMean latency: "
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

        print("\nBatch embedding benchmark")
        print("-" * 60)

        for batch_count in [8, 16, 32, 64]:

            texts = [
                f"Document chunk number {index} "
                "contains artificial intelligence "
                "and software engineering information."
                for index in range(batch_count)
            ]

            process.cpu_percent(interval=None)

            result = engine.embed_batch(texts)

            cpu_usage = process.cpu_percent(
                interval=None
            )

            seconds = (
                result.execution_time_ms / 1000
            )

            throughput = (
                batch_count / seconds
                if seconds > 0
                else 0
            )

            print(
                f"\nTexts: {batch_count}"
            )

            print(
                f"Execution time: "
                f"{result.execution_time_ms:.2f} ms"
            )

            print(
                f"Throughput: "
                f"{throughput:.2f} texts/sec"
            )

            print(
                f"Vector shape: "
                f"{result.vectors.shape}"
            )

            print(
                f"Vector memory: "
                f"{result.size_bytes / 1024:.2f} KiB"
            )

            print(
                f"Process CPU: "
                f"{cpu_usage:.1f}%"
            )

            print(
                f"Process RSS: "
                f"{process.memory_info().rss / MB:.2f} MB"
            )

            del result

        print_memory(
            "After benchmark execution",
            process,
        )

    finally:

        engine.unload()

        gc.collect()

        print_memory(
            "After model unload",
            process,
        )

        print("\nBenchmark completed.")
        print("Generative LLM calls: 0")


if __name__ == "__main__":
    main()