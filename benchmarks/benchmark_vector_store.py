"""Performance benchmark for persistent vector storage."""

import statistics
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import psutil

from leangraph_ai.config import VectorStoreConfig

from leangraph_ai.vector_store import (
    ChromaVectorStore,
    VectorRecord,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "benchmarks"
    / "vector_store"
)


DIMENSIONS = 384

MIB = 1024 ** 2

GIB = 1024 ** 3


def generate_records(
    count,
    start_index,
    rng,
):
    """Generate deterministic synthetic vector records."""

    vectors = rng.standard_normal(
        (count, DIMENSIONS)
    ).astype(np.float32)

    vectors /= np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True,
    )

    return [
        VectorRecord(
            id=f"benchmark-{start_index + index}",

            text=(
                f"Benchmark document "
                f"{start_index + index}"
            ),

            embedding=vector,

            metadata={
                "category": "benchmark",
                "index": start_index + index,
            },
        )

        for index, vector in enumerate(
            vectors
        )
    ]


def directory_size(path):

    return sum(
        file.stat().st_size

        for file in path.rglob("*")

        if file.is_file()
    )


def print_memory(process):

    memory = psutil.virtual_memory()

    print(
        f"Process RSS: "
        f"{process.memory_info().rss / MIB:.2f} MiB"
    )

    print(
        f"System RAM available: "
        f"{memory.available / GIB:.2f} GiB"
    )


def main():

    print("=" * 60)
    print("LeanGraphAI - Vector Store Benchmark")
    print("=" * 60)

    process = psutil.Process()

    rng = np.random.default_rng(
        seed=42
    )

    run_path = (
        DATABASE_PATH
        / f"run-{uuid4().hex[:8]}"
    )

    print("\nBefore database initialization")

    print_memory(process)

    start = perf_counter()

    store = ChromaVectorStore(
        embedding_model="synthetic-benchmark-model",

        embedding_dimensions=DIMENSIONS,

        config=VectorStoreConfig(
            persist_directory=run_path,

            collection_name="benchmark_collection",

            max_batch_size=256,
        ),
    )

    initialization_time = (
        perf_counter() - start
    ) * 1000

    print(
        f"\nDatabase initialization: "
        f"{initialization_time:.2f} ms"
    )

    total = 0

    for target in [100, 500, 1000]:

        additional = target - total

        records = generate_records(
            count=additional,
            start_index=total,
            rng=rng,
        )

        process.cpu_percent(
            interval=None
        )

        start = perf_counter()

        store.add(records)

        elapsed = (
            perf_counter() - start
        )

        cpu_usage = process.cpu_percent(
            interval=None
        )

        total = store.count()

        print("\n" + "-" * 60)

        print(
            f"Collection size: "
            f"{total} records"
        )

        print(
            f"Records inserted: "
            f"{additional}"
        )

        print(
            f"Insert latency: "
            f"{elapsed * 1000:.2f} ms"
        )

        print(
            f"Write throughput: "
            f"{additional / max(elapsed, 1e-9):.2f} "
            "vectors/sec"
        )

        print(
            f"Process CPU: "
            f"{cpu_usage:.1f}%"
        )

        query_vector = (
            records[0].embedding
        )

        # Warm-up query

        store.search(
            query_vector,
            top_k=5,
        )

        timings = []

        for _ in range(20):

            start = perf_counter()

            results = store.search(
                query_vector,
                top_k=5,
            )

            duration = (
                perf_counter() - start
            ) * 1000

            timings.append(duration)

        print(
            f"Mean search latency: "
            f"{statistics.mean(timings):.2f} ms"
        )

        print(
            f"Median search latency: "
            f"{statistics.median(timings):.2f} ms"
        )

        print(
            f"P95 search latency: "
            f"{np.percentile(timings, 95):.2f} ms"
        )

        print(
            f"Returned results: "
            f"{len(results)}"
        )

        raw_vector_size = (
            total * DIMENSIONS * 4
        )

        print(
            f"Raw vector size: "
            f"{raw_vector_size / MIB:.2f} MiB"
        )

        print(
            f"Database disk size: "
            f"{directory_size(run_path) / MIB:.2f} MiB"
        )

        print_memory(process)

        del records
        del results

    print("\n" + "=" * 60)

    print("BENCHMARK COMPLETED")

    print("=" * 60)

    print(
        f"Total stored records: "
        f"{store.count()}"
    )

    print(f"Benchmark database: {run_path}")

    print("Embedding model loaded: No")

    print("Generative LLM calls: 0")

    print_memory(process)


if __name__ == "__main__":
    main()