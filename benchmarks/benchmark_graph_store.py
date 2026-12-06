"""Benchmark in-memory knowledge graph storage."""

import argparse
import hashlib
import statistics

from time import perf_counter

import psutil

from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphTriple,
    NetworkXGraphStore,
)

from leangraph_ai.retrieval.citations import Citation


def percentile(values, fraction):

    ordered = sorted(values)

    index = int(
        (len(ordered) - 1) * fraction
    )

    return ordered[index]


def rss_mib():

    return (
        psutil.Process().memory_info().rss
        / (1024 * 1024)
    )


def benchmark(size, queries):

    namespace = f"benchmark-{size}"

    nodes = [
        GraphNode.create(
            name=f"Component {index}",
            entity_type="component",
            namespace=namespace,
            aliases=(f"C{index}",),
        )
        for index in range(size)
    ]

    statements = [
        f"Component {index} depends on "
        f"Component {index + 1}."
        for index in range(size - 1)
    ]

    source_text = "\n".join(statements)

    content_hash = hashlib.sha256(
        source_text.encode("utf-8")
    ).hexdigest()

    triples = []

    offset = 0

    for index, text in enumerate(statements):

        evidence = GraphEvidence(
            citation=Citation(
                citation_id=f"S{index + 1}",
                document_id=f"benchmark-{size}",
                filename="synthetic_benchmark.txt",
                page_number=1,
                document_version=1,
                content_hash=content_hash,
                chunk_id=f"chunk-{index}",
                start_char=offset,
                end_char=offset + len(text),
            ),
            text=text,
        )

        source = nodes[index]

        target = nodes[index + 1]

        edge = GraphEdge.create(
            source,
            "depends_on",
            target,
            (evidence,),
        )

        triples.append(
            GraphTriple(
                subject=source,
                relationship=edge,
                object=target,
            )
        )

        offset += len(text) + 1

    before_rss = rss_mib()

    with NetworkXGraphStore() as store:

        start = perf_counter()

        for triple in triples:

            store.add_triple(triple)

        insertion_seconds = (
            perf_counter() - start
        )

        start = perf_counter()

        stats = store.stats()

        stats_ms = (
            perf_counter() - start
        ) * 1000

        assert stats.node_count == size

        assert stats.edge_count == size - 1

        assert stats.evidence_count == size - 1

        lookup_times = []

        relationship_times = []

        identifier_times = []

        for index in range(queries):

            node_index = (
                index * 37
            ) % (size - 1)

            node = nodes[node_index]

            start = perf_counter()

            found = store.find_nodes(
                f"C{node_index}",
                namespace=namespace,
            )

            lookup_times.append(
                (perf_counter() - start) * 1000
            )

            assert len(found) == 1

            assert (
                found[0].entity_id
                == node.entity_id
            )

            start = perf_counter()

            stored = store.get_node(
                node.entity_id
            )

            identifier_times.append(
                (perf_counter() - start) * 1000
            )

            assert stored == node

            start = perf_counter()

            edges = store.outgoing_edges(
                node.entity_id,
                "depends_on",
            )

            relationship_times.append(
                (perf_counter() - start) * 1000
            )

            assert len(edges) == 1

            assert (
                edges[0].target_id
                == nodes[node_index + 1].entity_id
            )

        after_rss = rss_mib()

        print("\n" + "=" * 60)

        print(f"GRAPH SIZE: {size}")

        print("=" * 60)

        print(f"Nodes: {stats.node_count}")

        print(f"Edges: {stats.edge_count}")

        print(
            f"Evidence sources: "
            f"{stats.evidence_count}"
        )

        print(
            f"Insertion latency: "
            f"{insertion_seconds * 1000:.4f} ms"
        )

        print(
            f"Triple insertion throughput: "
            f"{len(triples) / insertion_seconds:.2f}/sec"
        )

        print(
            f"Statistics latency: "
            f"{stats_ms:.4f} ms"
        )

        print(
            f"Alias lookup median: "
            f"{statistics.median(lookup_times):.4f} ms"
        )

        print(
            f"Alias lookup p95: "
            f"{percentile(lookup_times, 0.95):.4f} ms"
        )

        print(
            f"Identifier lookup median: "
            f"{statistics.median(identifier_times):.4f} ms"
        )

        print(
            f"Relationship lookup median: "
            f"{statistics.median(relationship_times):.4f} ms"
        )

        print(
            f"Relationship lookup p95: "
            f"{percentile(relationship_times, 0.95):.4f} ms"
        )

        print(
            f"Evidence payload: "
            f"{store.evidence_bytes / 1024:.2f} KiB"
        )

        print(
            f"RSS before insertion: "
            f"{before_rss:.2f} MiB"
        )

        print(
            f"RSS after queries: "
            f"{after_rss:.2f} MiB"
        )

        print(
            f"Observed RSS difference: "
            f"{after_rss - before_rss:.2f} MiB"
        )

        print(
            f"Available RAM: "
            f"{psutil.virtual_memory().available / (1024 ** 3):.2f} GiB"
        )

        print(
            f"Verified query operations: "
            f"{queries * 3}"
        )

        print("Embedding calls: 0")

        print("Vector queries: 0")

        print("Generative LLM calls: 0")

        print("Validation: PASS")


def main():

    parser = argparse.ArgumentParser(
        description="Benchmark LeanGraphAI graph storage."
    )

    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[100, 500, 1000],
    )

    parser.add_argument(
        "--queries",
        type=int,
        default=500,
    )

    args = parser.parse_args()

    if args.queries < 1:

        parser.error(
            "--queries must be positive."
        )

    if any(
        size < 2 or size > 10_000
        for size in args.sizes
    ):

        parser.error(
            "Graph sizes must be between 2 and 10000."
        )

    print("=" * 60)

    print("LeanGraphAI - Graph Store Benchmark")

    print("=" * 60)

    print(f"Graph sizes: {args.sizes}")

    print(
        f"Iterations per lookup type: "
        f"{args.queries}"
    )

    for size in args.sizes:

        benchmark(
            size,
            args.queries,
        )

    print("\nGraph store benchmark completed.")


if __name__ == "__main__":

    main()