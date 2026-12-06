"""Persistent vector database experiment."""

from pathlib import Path
from time import perf_counter

from leangraph_ai.config import VectorStoreConfig

from leangraph_ai.vector_store import (
    Document,
    VectorStoreEngine,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]


DATABASE_PATH = (
    PROJECT_ROOT
    / "data"
    / "vector_db"
)


def print_results(results):

    for rank, result in enumerate(
        results,
        start=1,
    ):

        print(f"\nRank: {rank}")
        print(f"ID: {result.id}")
        print(f"Text: {result.text}")

        print(
            f"Similarity: "
            f"{result.similarity:.4f}"
        )

        print(
            f"Distance: "
            f"{result.distance:.4f}"
        )

        print(f"Metadata: {result.metadata}")

        print("-" * 60)


def main():

    print("=" * 60)
    print("LeanGraphAI - Persistent Vector Database")
    print("=" * 60)

    config = VectorStoreConfig(
        persist_directory=DATABASE_PATH,
        collection_name="leangraph_demo",
        default_top_k=5,
        max_batch_size=256,
    )

    engine = VectorStoreEngine(
        config=config
    )

    try:

        print(
            f"\nExisting documents: "
            f"{engine.count()}"
        )

        documents = [

            Document(
                id="ai-001",
                text=(
                    "Artificial intelligence enables "
                    "machines to perform intelligent tasks."
                ),
                metadata={
                    "category": "technology",
                    "source": "ai_notes.txt",
                },
            ),

            Document(
                id="ai-002",
                text=(
                    "Machine learning allows computers "
                    "to learn patterns from data."
                ),
                metadata={
                    "category": "technology",
                    "source": "ml_notes.txt",
                },
            ),

            Document(
                id="ai-003",
                text=(
                    "AI engineers build intelligent "
                    "applications using machine learning."
                ),
                metadata={
                    "category": "technology",
                    "source": "career_notes.txt",
                },
            ),

            Document(
                id="db-001",
                text=(
                    "Vector databases store embeddings "
                    "and perform semantic similarity search."
                ),
                metadata={
                    "category": "database",
                    "source": "database_notes.txt",
                },
            ),

            Document(
                id="db-002",
                text=(
                    "SQL databases store structured data "
                    "in relational tables."
                ),
                metadata={
                    "category": "database",
                    "source": "sql_notes.txt",
                },
            ),

            Document(
                id="sport-001",
                text=(
                    "Cricket is a popular sport "
                    "played between two teams."
                ),
                metadata={
                    "category": "sports",
                    "source": "sports_notes.txt",
                },
            ),

            Document(
                id="food-001",
                text=(
                    "Biryani is a traditional rice dish "
                    "prepared with spices."
                ),
                metadata={
                    "category": "food",
                    "source": "food_notes.txt",
                },
            ),

        ]

        start = perf_counter()

        # Upsert makes repeated demo runs reusable.

        inserted = engine.upsert_documents(
            documents
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        print(f"\nDocuments written: {inserted}")

        print(
            f"Total stored records: "
            f"{engine.count()}"
        )

        print(
            f"Ingestion time: "
            f"{elapsed:.2f} ms"
        )

        print("\nCollection information:")

        print(engine.info())

        # Experiment 1: Semantic search

        query = (
            "I want to become an AI Engineer."
        )

        print("\n" + "=" * 60)
        print("EXPERIMENT 1: SEMANTIC SEARCH")
        print("=" * 60)

        print(f"Query: {query}")

        start = perf_counter()

        results = engine.search(
            query=query,
            top_k=5,
        )

        elapsed = (
            perf_counter() - start
        ) * 1000

        print_results(results)

        print(
            f"\nSearch latency: "
            f"{elapsed:.2f} ms"
        )

        # Experiment 2: Metadata filtering

        print("\n" + "=" * 60)
        print("EXPERIMENT 2: METADATA FILTERING")
        print("=" * 60)

        results = engine.search(
            query="How is data stored?",
            top_k=5,

            where={
                "category": "database"
            },
        )

        print_results(results)

        # Experiment 3: Retrieve by ID

        print("\n" + "=" * 60)
        print("EXPERIMENT 3: RETRIEVE BY ID")
        print("=" * 60)

        documents = engine.get_documents(
            ["db-001"]
        )

        for document in documents:
            print(document)

        # Experiment 4: Update document

        print("\n" + "=" * 60)
        print("EXPERIMENT 4: UPDATE DOCUMENT")
        print("=" * 60)

        engine.upsert_documents(
            [
                Document(
                    id="db-001",

                    text=(
                        "Vector databases store high-dimensional "
                        "embeddings and support efficient "
                        "semantic retrieval using indexes "
                        "such as HNSW."
                    ),

                    metadata={
                        "category": "database",
                        "source": "database_notes.txt",
                        "version": 2,
                    },
                )
            ]
        )

        print(
            engine.get_documents(
                ["db-001"]
            )
        )

        print(
            f"Total records after update: "
            f"{engine.count()}"
        )

        # Experiment 5: Delete document

        print("\n" + "=" * 60)
        print("EXPERIMENT 5: DELETE DOCUMENT")
        print("=" * 60)

        engine.delete_documents(
            ["food-001"]
        )

        print(
            f"Total records after deletion: "
            f"{engine.count()}"
        )

        print(
            f"Deleted record lookup: "
            f"{engine.get_documents(['food-001'])}"
        )

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETED")
        print("=" * 60)

        print(
            f"Database location: "
            f"{DATABASE_PATH}"
        )

        print("Generative LLM calls: 0")

    finally:

        engine.unload()


if __name__ == "__main__":
    main()