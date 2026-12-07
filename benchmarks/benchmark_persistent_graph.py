"""Compare in-memory and persistent graph storage."""

import argparse
import hashlib
import statistics

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import psutil

from leangraph_ai.graph import (
    GraphEdge,
    GraphEvidence,
    GraphNode,
    GraphTriple,
    NetworkXGraphStore,
    SQLiteGraphStore,
)

from leangraph_ai.retrieval.citations import Citation


def rss_mib():

    return (
        psutil.Process().memory_info().rss
        / (1024 * 1024)
    )


def percentile(values, fraction):

    ordered = sorted(values)

    index = int(
        (len(ordered) - 1) * fraction
    )

    return ordered[index]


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


def build_fixture(size):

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
                filename="synthetic_graph_benchmark.txt",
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
                subject=nodes[index],
                relationship=GraphEdge.create(
                    nodes[index],
                    "depends_on",
                    nodes[index + 1],
                    (evidence,),
                ),
                object=nodes[index + 1],
            )
        )

        offset += len(text) + 1

    return nodes, triples, namespace


def benchmark_store(
    store,
    nodes,
    triples,
    namespace,
    queries,
):

    before_rss = rss_mib()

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

    assert stats.node_count == len(nodes)

    assert stats.edge_count == len(triples)

    assert stats.evidence_count == len(triples)

    alias_times = []

    identifier_times = []

    relationship_times = []

    for index in range(queries):

        node_index = (
            index * 37
        ) % (len(nodes) - 1)

        node = nodes[node_index]

        start = perf_counter()

        found = store.find_nodes(
            f"C{node_index}",
            namespace=namespace,
        )

        alias_times.append(
            (perf_counter() - start) * 1000
        )

        assert found == [node]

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

    return {
        "nodes": stats.node_count,
        "edges": stats.edge_count,
        "evidence": stats.evidence_count,
        "insertion_ms": insertion_seconds * 1000,
        "throughput": len(triples) / insertion_seconds,
        "stats_ms": stats_ms,
        "alias_median": statistics.median(alias_times),
        "alias_p95": percentile(alias_times, 0.95),
        "identifier_median": statistics.median(
            identifier_times
        ),
        "identifier_p95": percentile(
            identifier_times,
            0.95,
        ),
        "relationship_median": statistics.median(
            relationship_times
        ),
        "relationship_p95": percentile(
            relationship_times,
            0.95,
        ),
        "evidence_bytes": store.evidence_bytes,
        "revision": store.revision,
        "rss_before": before_rss,
        "rss_after": after_rss,
        "verified_queries": queries * 3,
    }


def print_results(label, result):

    print("\n" + label)

    print("-" * 60)

    print(f"Nodes: {result['nodes']}")

    print(f"Edges: {result['edges']}")

    print(
        f"Evidence records: "
        f"{result['evidence']}"
    )

    print(
        f"Insertion latency: "
        f"{result['insertion_ms']:.4f} ms"
    )

    print(
        f"Triple insertion throughput: "
        f"{result['throughput']:.2f}/sec"
    )

    print(
        f"Statistics latency: "
        f"{result['stats_ms']:.4f} ms"
    )

    print(
        f"Alias lookup median: "
        f"{result['alias_median']:.4f} ms"
    )

    print(
        f"Alias lookup p95: "
        f"{result['alias_p95']:.4f} ms"
    )

    print(
        f"Identifier lookup median: "
        f"{result['identifier_median']:.4f} ms"
    )

    print(
        f"Identifier lookup p95: "
        f"{result['identifier_p95']:.4f} ms"
    )

    print(
        f"Relationship lookup median: "
        f"{result['relationship_median']:.4f} ms"
    )

    print(
        f"Relationship lookup p95: "
        f"{result['relationship_p95']:.4f} ms"
    )

    print(
        f"Evidence payload: "
        f"{result['evidence_bytes'] / 1024:.2f} KiB"
    )

    print(
        f"RSS before insertion: "
        f"{result['rss_before']:.2f} MiB"
    )

    print(
        f"RSS after queries: "
        f"{result['rss_after']:.2f} MiB"
    )

    print(
        f"Observed RSS difference: "
        f"{result['rss_after'] - result['rss_before']:.2f} MiB"
    )

    print(
        f"Verified lookup operations: "
        f"{result['verified_queries']}"
    )

    print("Embedding calls: 0")

    print("Vector queries: 0")

    print("Generative LLM calls: 0")

    print("Validation: PASS")


def benchmark(size, queries):

    nodes, triples, namespace = build_fixture(size)

    print("\n" + "=" * 60)

    print(f"GRAPH SIZE: {size}")

    print("=" * 60)

    with NetworkXGraphStore() as memory:

        memory_result = benchmark_store(
            memory,
            nodes,
            triples,
            namespace,
            queries,
        )

    print_results(
        "NETWORKX IN-MEMORY BACKEND",
        memory_result,
    )

    with TemporaryDirectory(
        prefix="leangraph-sqlite-benchmark-"
    ) as directory:

        database_path = (
            Path(directory) / "graph.sqlite3"
        )

        start = perf_counter()

        with SQLiteGraphStore(database_path) as disk:

            initialization_ms = (
                perf_counter() - start
            ) * 1000

            disk_result = benchmark_store(
                disk,
                nodes,
                triples,
                namespace,
                queries,
            )

            open_size = database_size_bytes(
                database_path
            )

            start = perf_counter()

            assert disk.verify_integrity()

            integrity_ms = (
                perf_counter() - start
            ) * 1000

        closed_size = database_size_bytes(
            database_path
        )

        print_results(
            "SQLITE PERSISTENT BACKEND",
            disk_result,
        )

        print(
            f"Database initialization: "
            f"{initialization_ms:.4f} ms"
        )

        print(
            f"Database footprint while open: "
            f"{open_size / 1024:.2f} KiB"
        )

        print(
            f"Database footprint after close: "
            f"{closed_size / 1024:.2f} KiB"
        )

        print(
            f"Integrity check latency: "
            f"{integrity_ms:.4f} ms"
        )

        start = perf_counter()

        with SQLiteGraphStore(database_path) as reopened:

            reopen_ms = (
                perf_counter() - start
            ) * 1000

            stats = reopened.stats()

            assert stats.node_count == len(nodes)

            assert stats.edge_count == len(triples)

            assert stats.evidence_count == len(triples)

            assert (
                reopened.revision
                == disk_result["revision"]
            )

            assert (
                reopened.evidence_bytes
                == disk_result["evidence_bytes"]
            )

            for triple in (
                triples[0],
                triples[len(triples) // 2],
                triples[-1],
            ):

                assert reopened.get_node(
                    triple.subject.entity_id
                ) == triple.subject

                assert reopened.get_edge(
                    triple.relationship.edge_id
                ) == triple.relationship

            assert reopened.verify_integrity()

        print(
            f"Database reopen latency: "
            f"{reopen_ms:.4f} ms"
        )

        print("Persistent recovery: PASS")

    for field in (
        "nodes",
        "edges",
        "evidence",
        "evidence_bytes",
        "revision",
    ):

        assert (
            memory_result[field]
            == disk_result[field]
        )

    print("\nBACKEND COMPARISON")

    print("-" * 60)

    print(
        f"SQLite / NetworkX insertion latency ratio: "
        f"{disk_result['insertion_ms'] / memory_result['insertion_ms']:.2f}x"
    )

    print(
        f"SQLite / NetworkX alias latency ratio: "
        f"{disk_result['alias_median'] / memory_result['alias_median']:.2f}x"
    )

    print(
        f"SQLite / NetworkX relationship latency ratio: "
        f"{disk_result['relationship_median'] / memory_result['relationship_median']:.2f}x"
    )

    print(
        f"Available system RAM: "
        f"{psutil.virtual_memory().available / (1024 ** 3):.2f} GiB"
    )

    print("Backend parity: PASS")


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Benchmark persistent and in-memory "
            "knowledge graph storage."
        )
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

    print("LeanGraphAI - Persistent Graph Benchmark")

    print("=" * 60)

    print(f"Dataset sizes: {args.sizes}")

    print(
        f"Queries per operation: "
        f"{args.queries}"
    )

    for size in args.sizes:

        benchmark(size, args.queries)

    print("\nPersistent graph benchmark completed.")


if __name__ == "__main__":

    main()