"""Demonstrate persistent knowledge graph storage."""

import hashlib
import subprocess
import sys

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphTriple,
    SQLiteGraphStore,
)

from leangraph_ai.retrieval.citations import Citation


NAMESPACE = "persistent-demo"


def build_triples():

    project = GraphNode.create(
        "Atlas Search",
        "project",
        namespace=NAMESPACE,
    )

    pipeline = GraphNode.create(
        "RAG Pipeline",
        "component",
        namespace=NAMESPACE,
        aliases=("RAG", "Retrieval Pipeline"),
    )

    database = GraphNode.create(
        "Vector Database",
        "database",
        namespace=NAMESPACE,
        aliases=("Vector DB",),
    )

    model = GraphNode.create(
        "Embedding Model",
        "model",
        namespace=NAMESPACE,
    )

    owner = GraphNode.create(
        "Alice Smith",
        "person",
        namespace=NAMESPACE,
    )

    statements = [
        (
            project,
            "contains",
            pipeline,
            "Atlas Search contains the RAG Pipeline.",
        ),
        (
            pipeline,
            "uses",
            database,
            "The RAG Pipeline uses the Vector Database.",
        ),
        (
            database,
            "uses",
            model,
            "The Vector Database uses the Embedding Model.",
        ),
        (
            pipeline,
            "owned_by",
            owner,
            "The RAG Pipeline is owned by Alice Smith.",
        ),
        (
            pipeline,
            "uses",
            database,
            "The RAG Pipeline uses the Vector Database "
            "for retrieval.",
        ),
    ]

    source_text = "\n".join(
        statement[3]
        for statement in statements
    )

    content_hash = hashlib.sha256(
        source_text.encode("utf-8")
    ).hexdigest()

    triples = []

    offset = 0

    for index, statement in enumerate(
        statements,
        start=1,
    ):

        source, predicate, target, text = statement

        evidence = GraphEvidence(
            citation=Citation(
                citation_id=f"S{index}",
                document_id="persistent-graph-demo",
                filename="synthetic_persistent_demo.txt",
                page_number=1,
                document_version=1,
                content_hash=content_hash,
                chunk_id=f"chunk-{index}",
                start_char=offset,
                end_char=offset + len(text),
            ),
            text=text,
        )

        triples.append(
            GraphTriple(
                subject=source,
                relationship=GraphEdge.create(
                    source,
                    predicate,
                    target,
                    (evidence,),
                ),
                object=target,
            )
        )

        offset += len(text) + 1

    return triples


def database_size_bytes(path):

    return sum(
        item.stat().st_size
        for item in (
            path,
            Path(str(path) + "-wal"),
            Path(str(path) + "-shm"),
        )
        if item.exists()
    )


def verify_reopened_database(database_path):

    start = perf_counter()

    with SQLiteGraphStore(database_path) as store:

        reopen_ms = (
            perf_counter() - start
        ) * 1000

        stats = store.stats()

        assert stats.node_count == 5

        assert stats.edge_count == 4

        assert stats.evidence_count == 5

        assert store.revision == 5

        assert store.verify_integrity()

        print("\nREOPENED DATABASE")
        print("-" * 60)

        print(f"Nodes: {stats.node_count}")
        print(f"Edges: {stats.edge_count}")

        print(
            f"Evidence records: "
            f"{stats.evidence_count}"
        )

        print(f"Revision: {store.revision}")

        print(
            f"Database reopen latency: "
            f"{reopen_ms:.4f} ms"
        )

        start = perf_counter()

        pipeline = store.find_nodes(
            "RAG",
            namespace=NAMESPACE,
        )[0]

        owner_edges = store.outgoing_edges(
            pipeline.entity_id,
            predicate="owned_by",
        )

        owners = [
            store.get_node(
                edge.target_id
            ).name
            for edge in owner_edges
        ]

        lookup_ms = (
            perf_counter() - start
        ) * 1000

        assert owners == ["Alice Smith"]

        print("\nPERSISTENT OWNERSHIP QUERY")
        print("-" * 60)

        print("Question: Who owns the RAG Pipeline?")

        print(f"Answer: {', '.join(owners)}")

        for edge in owner_edges:

            for evidence in edge.evidence:

                print(f"Evidence: {evidence.text}")

                print(
                    f"Source: "
                    f"{evidence.citation.filename}"
                )

        print(
            f"Ownership lookup latency: "
            f"{lookup_ms:.4f} ms"
        )

        print("Integrity check: PASS")

        print("Separate process recovery: PASS")


def main():

    triples = build_triples()

    with TemporaryDirectory(
        prefix="leangraph-persistent-demo-"
    ) as directory:

        database_path = (
            Path(directory) / "graph.sqlite3"
        )

        print("=" * 60)
        print("LeanGraphAI - Persistent Knowledge Graph")
        print("=" * 60)

        start = perf_counter()

        with SQLiteGraphStore(database_path) as store:

            initialization_ms = (
                perf_counter() - start
            ) * 1000

            start = perf_counter()

            for triple in triples:

                store.add_triple(triple)

            insertion_ms = (
                perf_counter() - start
            ) * 1000

            stats = store.stats()

            print("\nINITIAL GRAPH")
            print("-" * 60)

            print(f"Nodes: {stats.node_count}")
            print(f"Edges: {stats.edge_count}")

            print(
                f"Unique evidence records: "
                f"{stats.evidence_count}"
            )

            print(f"Revision: {store.revision}")

            print(
                f"Evidence bytes: "
                f"{store.evidence_bytes}"
            )

            print(
                f"Initialization latency: "
                f"{initialization_ms:.4f} ms"
            )

            print(
                f"Insertion latency: "
                f"{insertion_ms:.4f} ms"
            )

            print(
                f"Database footprint while open: "
                f"{database_size_bytes(database_path)} bytes"
            )

            assert store.verify_integrity()

        print("\nFirst database connection closed.")

        print(
            f"Database footprint after close: "
            f"{database_size_bytes(database_path)} bytes"
        )

        assert database_path.exists()

        start = perf_counter()

        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--verify",
                str(database_path),
            ],
            check=True,
        )

        subprocess_ms = (
            perf_counter() - start
        ) * 1000

        print(
            f"\nSeparate process total latency: "
            f"{subprocess_ms:.4f} ms"
        )

        with SQLiteGraphStore(database_path) as store:

            previous_revision = store.revision

            store.add_triple(triples[0])

            assert store.revision == previous_revision

            print("\nDuplicate persistence check: PASS")

            database = store.find_nodes(
                "Vector DB",
                namespace=NAMESPACE,
            )[0]

            store.remove_node(database.entity_id)

            assert store.stats().node_count == 4
            assert store.stats().edge_count == 2
            assert store.stats().evidence_count == 2

            assert store.verify_integrity()

            print("Cascade deletion: PASS")

        with SQLiteGraphStore(database_path) as store:

            assert store.stats().node_count == 4
            assert store.stats().edge_count == 2
            assert store.stats().evidence_count == 2

            assert store.verify_integrity()

            print("Deletion persistence: PASS")

        print("\nRESOURCE SUMMARY")
        print("-" * 60)

        print("Embedding calls: 0")
        print("Vector queries: 0")
        print("Generative LLM calls: 0")
        print("Generation tokens: 0")

    print("\nTemporary database removed.")

    print("Persistent graph experiment completed.")


if __name__ == "__main__":

    if len(sys.argv) == 3 and sys.argv[1] == "--verify":

        verify_reopened_database(
            Path(sys.argv[2])
        )

    else:

        main()