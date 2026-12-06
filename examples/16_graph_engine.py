"""Demonstrate in-memory knowledge graph operations."""

import hashlib

from time import perf_counter

from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphTriple,
    NetworkXGraphStore,
)

from leangraph_ai.retrieval.citations import Citation


def main():

    namespace = "synthetic-demo"

    project = GraphNode.create(
        "Atlas Search",
        "project",
        namespace=namespace,
    )

    pipeline = GraphNode.create(
        "RAG Pipeline",
        "component",
        namespace=namespace,
        aliases=(
            "RAG",
            "Retrieval Pipeline",
        ),
    )

    database = GraphNode.create(
        "Vector Database",
        "database",
        namespace=namespace,
        aliases=("Vector DB",),
    )

    model = GraphNode.create(
        "Embedding Model",
        "model",
        namespace=namespace,
    )

    owner = GraphNode.create(
        "Alice Smith",
        "person",
        namespace=namespace,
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
                document_id="synthetic-graph-demo",
                filename="synthetic_graph_demo.txt",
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

    with NetworkXGraphStore() as store:

        print("=" * 60)
        print("LeanGraphAI - NetworkX Graph Engine")
        print("=" * 60)

        start = perf_counter()

        for triple in triples:

            store.add_triple(triple)

        construction_ms = (
            perf_counter() - start
        ) * 1000

        stats = store.stats()

        print("\nGRAPH STATISTICS")
        print("-" * 60)

        print(f"Nodes: {stats.node_count}")

        print(f"Edges: {stats.edge_count}")

        print(
            f"Unique evidence sources: "
            f"{stats.evidence_count}"
        )

        print(f"Revision: {store.revision}")

        print(
            f"Evidence payload bytes: "
            f"{store.evidence_bytes}"
        )

        print(
            f"Graph insertion latency: "
            f"{construction_ms:.4f} ms"
        )

        print("\nENTITY LOOKUP")
        print("-" * 60)

        start = perf_counter()

        matches = store.find_nodes(
            "RAG",
            namespace=namespace,
        )

        lookup_ms = (
            perf_counter() - start
        ) * 1000

        for node in matches:

            print(f"Matched entity: {node.name}")

            print(f"Aliases: {node.aliases}")

        print(
            f"Alias lookup latency: "
            f"{lookup_ms:.4f} ms"
        )

        print("\nOUTGOING RELATIONSHIPS")
        print("-" * 60)

        for edge in store.outgoing_edges(
            pipeline.entity_id
        ):

            target = store.get_node(
                edge.target_id
            )

            print(
                f"{pipeline.name} "
                f"--[{edge.predicate}]--> "
                f"{target.name}"
            )

            print(
                f"Supporting evidence: "
                f"{len(edge.evidence)}"
            )

            for evidence in edge.evidence:

                print(f"  {evidence.text}")

        print("\nINCOMING RELATIONSHIPS")
        print("-" * 60)

        for edge in store.incoming_edges(
            database.entity_id
        ):

            source = store.get_node(
                edge.source_id
            )

            print(
                f"{source.name} "
                f"--[{edge.predicate}]--> "
                f"{database.name}"
            )

        print("\nDIRECT OWNERSHIP QUERY")
        print("-" * 60)

        start = perf_counter()

        ownership_edges = store.outgoing_edges(
            pipeline.entity_id,
            predicate="owned_by",
        )

        owners = [
            store.get_node(
                edge.target_id
            ).name
            for edge in ownership_edges
        ]

        ownership_ms = (
            perf_counter() - start
        ) * 1000

        print("Question: Who owns the RAG Pipeline?")

        print(
            f"Answer: {', '.join(owners)}"
        )

        for edge in ownership_edges:

            for evidence in edge.evidence:

                print(
                    f"Evidence: {evidence.text}"
                )

        print(
            f"Graph lookup latency: "
            f"{ownership_ms:.4f} ms"
        )

        assert owners == ["Alice Smith"]

        assert stats.node_count == 5

        assert stats.edge_count == 4

        assert stats.evidence_count == 5

        print("\nDUPLICATE INSERTION")
        print("-" * 60)

        revision_before = store.revision

        store.add_triple(triples[0])

        assert store.revision == revision_before

        print("Duplicate triple: ignored")

        print(
            f"Nodes remain: "
            f"{store.stats().node_count}"
        )

        print(
            f"Edges remain: "
            f"{store.stats().edge_count}"
        )

        print("\nCASCADE DELETION")
        print("-" * 60)

        store.remove_node(database.entity_id)

        final_stats = store.stats()

        assert final_stats.node_count == 4

        assert final_stats.edge_count == 2

        assert final_stats.evidence_count == 2

        print(
            f"Remaining nodes: "
            f"{final_stats.node_count}"
        )

        print(
            f"Remaining edges: "
            f"{final_stats.edge_count}"
        )

        print(
            f"Remaining evidence sources: "
            f"{final_stats.evidence_count}"
        )

        print("\nRESOURCE SUMMARY")
        print("-" * 60)

        print("Embedding calls: 0")

        print("Vector queries: 0")

        print("Generative LLM calls: 0")

        print("Generation tokens: 0")

    print("\nGraph store closed.")

    print("Graph engine experiment completed.")


if __name__ == "__main__":

    main()