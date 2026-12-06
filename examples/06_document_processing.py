"""Multi-PDF document processing demonstration."""

from pathlib import Path

from leangraph_ai.config import DocumentConfig

from leangraph_ai.documents import DocumentEngine

from leangraph_ai.exceptions import (
    DocumentProcessingError,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


UPLOAD_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "uploads"
)


def main():

    print("=" * 60)

    print("LeanGraphAI - Document Processing")

    print("=" * 60)

    files = sorted(
        path

        for path in UPLOAD_DIRECTORY.iterdir()

        if (
            path.is_file()
            and path.suffix.lower() == ".pdf"
        )
    )

    if not files:

        print(
            "No PDF files found."
        )

        print(
            f"Copy PDF documents into: {UPLOAD_DIRECTORY}"
        )

        return

    config = DocumentConfig(
        registry_path=(
            PROJECT_ROOT
            / "data"
            / "documents"
            / "registry.sqlite3"
        ),

        chunk_size_tokens=200,

        chunk_overlap_tokens=40,
    )

    with DocumentEngine(config) as engine:

        print(f"\nPDF files found: {len(files)}")

        print(
            f"Existing registered documents: "
            f"{engine.count()}"
        )

        print(
            f"Initial corpus version: "
            f"{engine.corpus_version()}"
        )

        statuses = {
            "created": 0,
            "updated": 0,
            "unchanged": 0,
            "duplicate": 0,
            "reprocessed": 0,
            "failed": 0,
        }

        total_chunks = 0

        for path in files:

            print("\n" + "-" * 60)

            print(f"Processing: {path.name}")

            try:

                result = engine.process(path)

            except DocumentProcessingError as exc:

                statuses["failed"] += 1

                print(f"Failed: {exc}")

                continue

            statuses[result.status] += 1

            total_chunks += len(
                result.chunks
            )

            print(
                f"Status: {result.status}"
            )

            print(
                f"Document ID: "
                f"{result.record.document_id}"
            )

            print(
                f"Content hash: "
                f"{result.record.content_hash}"
            )

            print(
                f"Document version: "
                f"{result.record.version}"
            )

            print(
                f"Corpus version: "
                f"{result.corpus_version}"
            )

            print(
                f"Pages: "
                f"{result.record.page_count}"
            )

            print(
                f"Registered chunks: "
                f"{result.record.chunk_count}"
            )

            print(
                f"Newly generated chunks: "
                f"{len(result.chunks)}"
            )

            print(
                f"Pages without extracted text: "
                f"{result.empty_pages}"
            )

            print(
                f"Processing time: "
                f"{result.execution_time_ms:.2f} ms"
            )

            if result.chunks:

                first = result.chunks[0]

                print("\nFirst chunk metadata:")

                print(
                    first.metadata()
                )

                print("\nFirst chunk preview:")

                print(
                    first.text[:300]
                )

        print("\n" + "=" * 60)

        print("DOCUMENT PROCESSING SUMMARY")

        print("=" * 60)

        for status, count in statuses.items():

            print(f"{status}: {count}")

        print(
            f"Registered documents: "
            f"{engine.count()}"
        )

        print(
            f"Final corpus version: "
            f"{engine.corpus_version()}"
        )

        print(
            f"Newly generated chunks: "
            f"{total_chunks}"
        )

        print("Embedding inference calls: 0")

        print("Generative LLM calls: 0")


if __name__ == "__main__":

    main()