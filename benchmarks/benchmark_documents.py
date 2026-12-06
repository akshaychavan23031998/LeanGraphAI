"""Benchmark local PDF document processing."""

import statistics

from pathlib import Path
from time import perf_counter
from uuid import uuid4

import psutil

from leangraph_ai.config import DocumentConfig

from leangraph_ai.documents import DocumentEngine

from leangraph_ai.exceptions import (
    DocumentProcessingError,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


def main():

    upload_directory = (
        PROJECT_ROOT
        / "data"
        / "uploads"
    )

    files = sorted(
        path

        for path in upload_directory.iterdir()

        if (
            path.is_file()
            and path.suffix.lower() == ".pdf"
        )
    )[:6]

    if not files:

        print(
            "Copy PDF documents into data/uploads first."
        )

        return

    run_directory = (
        PROJECT_ROOT
        / "data"
        / "benchmarks"
        / "documents"
        / f"run-{uuid4().hex[:8]}"
    )

    config = DocumentConfig(
        registry_path=(
            run_directory
            / "registry.sqlite3"
        ),

        chunk_size_tokens=200,

        chunk_overlap_tokens=40,
    )

    process = psutil.Process()

    print("=" * 60)

    print("LeanGraphAI - Document Benchmark")

    print("=" * 60)

    print(f"Input PDFs: {len(files)}")

    print(
        f"Initial process RSS: "
        f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
    )

    with DocumentEngine(config) as engine:

        start = perf_counter()

        engine.chunker.load()

        tokenizer_load_ms = (
            perf_counter() - start
        ) * 1000

        print(
            f"Tokenizer loading: "
            f"{tokenizer_load_ms:.2f} ms"
        )

        processing_times = []

        processed_paths = []

        total_pages = 0

        total_chunks = 0

        total_tokens = 0

        total_file_bytes = 0

        skipped = 0

        failed = 0

        for path in files:

            try:

                result = engine.process(path)

            except DocumentProcessingError as exc:

                failed += 1

                print(
                    f"\nFailed: {path.name}: {exc}"
                )

                continue

            if result.status != "created":

                skipped += 1

                print(
                    f"\nSkipped: {path.name}: "
                    f"{result.status}"
                )

                continue

            processed_paths.append(path)

            processing_times.append(
                result.execution_time_ms
            )

            total_pages += (
                result.record.page_count
            )

            total_chunks += len(
                result.chunks
            )

            total_file_bytes += (
                result.record.file_size_bytes
            )

            total_tokens += sum(
                chunk.token_count

                for chunk in result.chunks
            )

            print("\n" + "-" * 60)

            print(f"Document: {path.name}")

            print(
                f"Pages: {result.record.page_count}"
            )

            print(
                f"Chunks: {len(result.chunks)}"
            )

            print(
                f"Processing time: "
                f"{result.execution_time_ms:.2f} ms"
            )

            print(
                f"Process RSS: "
                f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
            )

        if not processing_times:

            print(
                "\nNo documents successfully processed."
            )

            return

        duplicate_times = []

        print("\n" + "=" * 60)

        print("UNCHANGED DOCUMENT BENCHMARK")

        print("=" * 60)

        for path in processed_paths:

            result = engine.process(path)

            assert result.status == "unchanged"

            assert result.chunks == []

            duplicate_times.append(
                result.execution_time_ms
            )

        initial_median = statistics.median(
            processing_times
        )

        unchanged_median = statistics.median(
            duplicate_times
        )

        print(
            f"Initial processing median: "
            f"{initial_median:.2f} ms"
        )

        print(
            f"Unchanged document median: "
            f"{unchanged_median:.2f} ms"
        )

        print(
            f"Observed speed ratio: "
            f"{initial_median / max(unchanged_median, 1e-9):.2f}x"
        )

        print("\n" + "=" * 60)

        print("BENCHMARK SUMMARY")

        print("=" * 60)

        print(
            f"Documents processed: "
            f"{len(processed_paths)}"
        )

        print(f"Skipped: {skipped}")

        print(f"Failed: {failed}")

        print(f"Total pages: {total_pages}")

        print(f"Total chunks: {total_chunks}")

        print(
            f"Total chunk tokens including overlap: "
            f"{total_tokens}"
        )

        print(
            f"Total input file size: "
            f"{total_file_bytes / 1024 ** 2:.2f} MiB"
        )

        print(
            f"Total processing time: "
            f"{sum(processing_times):.2f} ms"
        )

        print(
            f"Mean processing time: "
            f"{statistics.mean(processing_times):.2f} ms"
        )

        print(
            f"Corpus version: "
            f"{engine.corpus_version()}"
        )

        disk_size = sum(
            path.stat().st_size

            for path in run_directory.rglob("*")

            if path.is_file()
        )

        print(
            f"Registry disk usage: "
            f"{disk_size / 1024:.2f} KiB"
        )

        print(
            f"Final process RSS: "
            f"{process.memory_info().rss / 1024 ** 2:.2f} MiB"
        )

        print(
            f"Available system RAM: "
            f"{psutil.virtual_memory().available / 1024 ** 3:.2f} GiB"
        )

        print("Embedding inference calls: 0")

        print("Generative LLM calls: 0")

        print(f"Registry directory: {run_directory}")


if __name__ == "__main__":

    main()