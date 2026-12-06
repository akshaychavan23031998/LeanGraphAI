"""Index and search multiple local PDF documents."""

from pathlib import Path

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


def print_response(response):

    print("\n" + "=" * 60)

    print(f"Query: {response.query}")

    print(f"Source: {response.source}")

    print(
        f"Corpus version: {response.corpus_version}"
    )

    print(
        f"Documents represented: {response.document_count}"
    )

    print(
        f"Evidence chunks: {len(response.evidence)}"
    )

    print(
        f"Embedding calls: "
        f"{response.metrics.embedding_calls}"
    )

    print(
        f"Vector queries: "
        f"{response.metrics.vector_store_queries}"
    )

    print(
        f"Latency: "
        f"{response.metrics.execution_time_ms:.2f} ms"
    )

    for evidence in response.evidence:

        print("\n" + "-" * 60)

        print(evidence.citation.label)

        print(
            f"Similarity: {evidence.similarity:.4f}"
        )

        print(evidence.text[:350])

    if not response.evidence:
        print("No relevant indexed evidence found.")


def main():

    files = sorted(
        path
        for path in (DATA / "uploads").glob("*.pdf")
        if path.is_file()
    )

    if not files:
        print("No PDFs found in data/uploads.")
        return

    index_config = IndexConfig(
        registry_path=(
            DATA / "indexing" / "registry.sqlite3"
        ),
    )

    document_config = DocumentConfig(
        registry_path=(
            DATA / "documents" / "registry.sqlite3"
        ),
    )

    vector_config = VectorStoreConfig(
        persist_directory=DATA / "vector_db",
        collection_name=index_config.collection_name,
    )

    with DocumentEngine(
        document_config
    ) as document_engine:

        with VectorStoreEngine(
            config=vector_config
        ) as vector_engine:

            index = IndexEngine(
                document_engine=document_engine,
                vector_engine=vector_engine,
                config=index_config,
            )

            print("=" * 60)
            print("LeanGraphAI - Multi-document Indexing")
            print("=" * 60)

            print(
                f"Existing indexed documents: "
                f"{len(index.snapshot().documents)}"
            )

            for path in files:

                result = index.index(path)

                print("\n" + "-" * 60)

                print(f"Document: {result.filename}")
                print(f"Status: {result.status}")

                print(
                    f"Newly indexed chunks: "
                    f"{result.indexed_chunks}"
                )

                print(
                    f"Embedding calls: "
                    f"{result.embedding_calls}"
                )

                print(
                    f"Corpus version: "
                    f"{result.corpus_version}"
                )

                print(
                    f"Indexing latency: "
                    f"{result.execution_time_ms:.2f} ms"
                )

            snapshot = index.snapshot()

            print("\n" + "=" * 60)

            print(
                f"Published documents: "
                f"{len(snapshot.documents)}"
            )

            print(
                f"Published chunks: "
                f"{snapshot.chunk_count}"
            )

            print(
                f"Physical collection count: "
                f"{vector_engine.count()}"
            )

            print(
                f"Indexed corpus version: "
                f"{snapshot.corpus_version}"
            )

            # Tokenization is no longer needed.

            document_engine.unload()

            search = DocumentSearch(
                index_engine=index,
                cache_config=CacheConfig(
                    database_path=(
                        DATA / "cache"
                        / "document_search.sqlite3"
                    ),
                ),
            )

            queries = [
                "What is artificial intelligence?",
                "How do embeddings and vector databases work together?",
                "How does RAG use embeddings, retrieval and language models?",
                "How can knowledge graphs improve document retrieval?",
                "What technologies are used in Project Cedar?",
                "What technologies are used in Project Cedar?",
            ]

            for query in queries:

                response = search.search(query)

                print_response(response)

            # Restrict search to a single document.

            ai_document = next(
                (
                    item
                    for item in snapshot.documents
                    if item.filename == "ai_fundamentals.pdf"
                ),
                None,
            )

            if ai_document is not None:

                response = search.search(
                    "What is artificial intelligence?",
                    document_ids=[
                        ai_document.document_id
                    ],
                )

                print_response(response)

            print("\nGenerative LLM calls: 0")


if __name__ == "__main__":
    main()