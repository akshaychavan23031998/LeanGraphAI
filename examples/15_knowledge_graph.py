"""Demonstrate knowledge graph foundation schemas."""

from time import perf_counter

from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphPath,
    GraphTriple,
)

from leangraph_ai.retrieval.citations import Citation


def make_demo_evidence(
    text,
    chunk_id,
    start_char,
):

    # Synthetic fixture, not an actual PDF citation.

    return GraphEvidence(
        citation=Citation(
            citation_id=f"S{chunk_id}",
            document_id="synthetic-demo-document",
            filename="synthetic_demo.txt",
            page_number=1,
            document_version=1,
            content_hash="synthetic-test-fixture",
            chunk_id=f"chunk-{chunk_id}",
            start_char=start_char,
            end_char=start_char + len(text),
        ),
        text=text,
    )


def main():

    start = perf_counter()

    namespace = "synthetic-demo"

    project = GraphNode.create(
        name="Atlas Search",
        entity_type="project",
        namespace=namespace,
    )

    pipeline = GraphNode.create(
        name="RAG Pipeline",
        entity_type="component",
        namespace=namespace,
    )

    database = GraphNode.create(
        name="Vector Database",
        entity_type="database",
        namespace=namespace,
    )

    model = GraphNode.create(
        name="Embedding Model",
        entity_type="model",
        namespace=namespace,
    )

    owner = GraphNode.create(
        name="Alice Smith",
        entity_type="person",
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
    ]

    triples = []

    offset = 0

    for index, statement in enumerate(
        statements,
        start=1,
    ):

        source, predicate, target, text = statement

        evidence = make_demo_evidence(
            text=text,
            chunk_id=index,
            start_char=offset,
        )

        edge = GraphEdge.create(
            source=source,
            predicate=predicate,
            target=target,
            evidence=(evidence,),
        )

        triple = GraphTriple(
            subject=source,
            relationship=edge,
            object=target,
        )

        triples.append(triple)

        offset += len(text) + 1

    path = GraphPath(
        nodes=(
            project,
            pipeline,
            database,
            model,
        ),
        edges=tuple(
            triple.relationship
            for triple in triples[:3]
        ),
    )

    elapsed_ms = (
        perf_counter() - start
    ) * 1000

    print("=" * 60)
    print("LeanGraphAI - Knowledge Graph Foundation")
    print("=" * 60)

    print("\nENTITIES")
    print("-" * 60)

    nodes = (
        project,
        pipeline,
        database,
        model,
        owner,
    )

    for node in nodes:

        print(
            f"{node.name} | "
            f"type={node.entity_type}"
        )

        print(f"ID: {node.entity_id}")

    print("\nKNOWLEDGE TRIPLES")
    print("-" * 60)

    for triple in triples:

        subject, predicate, target = triple.as_tuple()

        print(
            f"{subject} "
            f"--[{predicate}]--> "
            f"{target}"
        )

        for evidence in triple.relationship.evidence:

            print(
                f"  Evidence: {evidence.text}"
            )

            print(
                f"  Source: "
                f"{evidence.citation.filename}"
            )

            print(
                f"  Offsets: "
                f"{evidence.citation.start_char}:"
                f"{evidence.citation.end_char}"
            )

    print("\nMANUALLY CONSTRUCTED GRAPH PATH")
    print("-" * 60)

    for index, edge in enumerate(path.edges):

        print(
            f"{path.nodes[index].name} "
            f"--[{edge.predicate}]--> "
            f"{path.nodes[index + 1].name}"
        )

    print("\nSUMMARY")
    print("-" * 60)

    print(f"Entities: {len(nodes)}")
    print(f"Relationships: {len(triples)}")
    print(f"Path hops: {path.hop_count}")

    print(
        f"Path evidence sources: "
        f"{len(path.evidence)}"
    )

    print(
        f"Construction latency: "
        f"{elapsed_ms:.4f} ms"
    )

    print("Embedding calls: 0")
    print("Vector queries: 0")
    print("Generative LLM calls: 0")

    print("\nGraph foundation experiment completed.")


if __name__ == "__main__":

    main()