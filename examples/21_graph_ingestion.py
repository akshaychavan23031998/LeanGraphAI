"""Ingest existing PDFs into an isolated temporary SQLite graph.

Run from repository root. Uses the already installed local tokenizer.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from leangraph_ai.config import DocumentConfig
from leangraph_ai.documents.engine import DocumentEngine
from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor, GraphIngestionEngine, IngestionConfig, VocabularyEntry,
)
from leangraph_ai.graph import SQLiteGraphStore

VOCAB = tuple(VocabularyEntry(name, kind) for name, kind in (
    ("Cedar Search", "project"), ("Mira Rao", "person"), ("Dev Sen", "person"),
    ("Lina Bose", "person"), ("Arjun Mehta", "person"), ("Neha Iyer", "person"),
    ("RAG Pipeline", "component"), ("cedar_manuals", "collection"), ("Cedar-Mini", "model"),
    ("Cedar-Fast", "model"), ("Cedar-Reason", "model"),
))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", nargs="*", type=Path)
    args = parser.parse_args()
    paths = args.pdf or sorted(Path("data/uploads").rglob("*.pdf"))[:1]
    if not paths:
        parser.error("No PDF found. Pass the path to an existing PDF.")
    print("LeanGraphAI - PDF to graph ingestion")
    with TemporaryDirectory(prefix="leangraph-ingestion-") as folder:
        root = Path(folder)
        config = DocumentConfig(registry_path=root / "documents.sqlite3", local_files_only=True)
        graph_path = root / "graph.sqlite3"
        with DocumentEngine(config=config) as docs, DeterministicRelationshipExtractor(VOCAB) as provider:
            with SQLiteGraphStore(graph_path) as graph:
                engine = GraphIngestionEngine(docs, graph, provider, IngestionConfig(namespace="cedar-demo"))
                for path in paths:
                    result = engine.ingest(path)
                    print(f"\nPDF: {path}")
                    print(f"Chunks: {result.chunks_processed}")
                    print(f"Mentions: {result.entity_mentions}")
                    print(f"Candidates: {result.relationship_candidates}")
                    print(f"Graph: {result.after}")
                    print(f"Elapsed (ms): {result.execution_time_ms:.4f}")
                    for warning in result.warnings:
                        print(f"Warning: {warning}")
                    revision = graph.revision
                    repeated = engine.ingest(path)
                    assert repeated.after == result.after
                    assert graph.revision == revision
                    print("Repeated ingestion: PASS")
                stats = graph.stats()
                assert graph.verify_integrity()
                print("Integrity: PASS")
            with SQLiteGraphStore(graph_path) as reopened:
                assert reopened.stats() == stats
                assert reopened.verify_integrity()
                print("Reopen: PASS")
                for entry in VOCAB:
                    for node in reopened.find_nodes(entry.text, namespace="cedar-demo", entity_type=entry.entity_type):
                        for edge in reopened.outgoing_edges(node.entity_id):
                            target = reopened.get_node(edge.target_id)
                            print(f"{node.name} --[{edge.predicate}]--> {target.name}")
                            for evidence in edge.evidence:
                                print(f"  {evidence.citation.label}: {evidence.text}")
                print("Final graph:", reopened.stats())
        print("Embedding calls: 0 (deterministic extraction; local tokenizer only)")
        print("Vector queries: 0")
        print("Generative LLM calls: 0")
        print("Generation tokens: 0")
    print("Temporary snapshot removed. Existing project databases unchanged.")


if __name__ == "__main__":
    main()
