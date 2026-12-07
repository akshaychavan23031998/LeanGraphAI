"""Paired six-PDF development evaluation using the same real token chunks.

Both graph snapshots and the document registry are temporary. Existing stores
are never opened. The original 18-target checklist is preserved.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory
from time import perf_counter
from leangraph_ai.config import DocumentConfig
from leangraph_ai.documents import DocumentEngine
from leangraph_ai.extraction import DeterministicRelationshipExtractor, GraphIngestionEngine, IngestionConfig
from leangraph_ai.graph import SQLiteGraphStore, normalize_name
from leangraph_ai.resolution import ContextualRelationshipExtractor, ResolvingGraphIngestionEngine

# Reuse the committed development target annotations rather than rewriting gold.
BASE = run_path(str(Path(__file__).with_name('22_pdf_graph_evaluation.py')))
VOCAB, FILES, GOLD = (BASE[key] for key in ('VOCAB','FILES','GOLD'))
EXPECTED = {(filename,page,*triple) for (filename,page),triples in GOLD.items() for triple in triples}
# Previously reviewed explicitly supported extra; still excluded from target recall.
REVIEWED_EXTRA = {('rag_architecture.pdf',1,'project cedar','uses','cedar_manuals')}


def validate_evidence(evidence,chunks):
    c = evidence.citation
    chunk = chunks[c.chunk_id]
    assert (c.filename,c.page_number,c.document_id,c.document_version,c.content_hash) == (
        chunk.filename,chunk.page_number,chunk.document_id,chunk.document_version,chunk.content_hash)
    left,right = c.start_char-chunk.start_char,c.end_char-chunk.start_char
    assert 0 <= left < right <= len(chunk.text) and chunk.text[left:right] == evidence.text


def collect_predictions(graph, chunks, namespace):
    predicted, seen_nodes, seen_edges = set(),set(),set()
    for entry in VOCAB:
        for node in graph.find_nodes(entry.text,namespace=namespace,entity_type=entry.entity_type):
            if node.entity_id in seen_nodes:
                continue
            seen_nodes.add(node.entity_id)
            for evidence in node.evidence:
                validate_evidence(evidence,chunks)
            for edge in graph.outgoing_edges(node.entity_id):
                if edge.edge_id in seen_edges:
                    continue
                seen_edges.add(edge.edge_id)
                target = graph.get_node(edge.target_id)
                triple = (normalize_name(node.name),edge.predicate,normalize_name(target.name))
                for evidence in edge.evidence:
                    validate_evidence(evidence,chunks)
                    c = evidence.citation
                    predicted.add((c.filename,c.page_number,*triple))
    stats = graph.stats()
    assert len(seen_nodes) == stats.node_count and len(seen_edges) == stats.edge_count
    return predicted


def summarize(predicted):
    return dict(matched=predicted & EXPECTED, missed=EXPECTED-predicted,
                extra=predicted-EXPECTED, recall=len(predicted & EXPECTED)/len(EXPECTED))


def evaluate(root, repeat=False, *, chunker=None):
    """Optional injected chunker is for isolated tests, not the CLI benchmark."""
    paths = [Path(root)/name for name in FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    if chunker is not None:
        print('DIAGNOSTIC ONLY: injected test chunker; not the pinned tokenizer benchmark.')
    ns = 'cedar-resolution-evaluation'
    with TemporaryDirectory(prefix='leangraph-resolution-eval-') as folder:
        temp = Path(folder)
        cfg = DocumentConfig(registry_path=temp/'documents.sqlite3',local_files_only=True)
        graph_paths = {name:temp/f'{name}.sqlite3' for name in ('explicit','contextual')}
        chunks = {}
        timings = {name:0.0 for name in graph_paths}
        process_ms = 0.0
        with ExitStack() as stack:
            docs = stack.enter_context(DocumentEngine(config=cfg,chunker=chunker))
            graphs = {n:stack.enter_context(SQLiteGraphStore(p)) for n,p in graph_paths.items()}
            explicit = stack.enter_context(DeterministicRelationshipExtractor(VOCAB,use_default_rules=False))
            contextual = stack.enter_context(ContextualRelationshipExtractor(VOCAB,use_default_rules=False))
            config = IngestionConfig(namespace=ns)
            engines = {'explicit':GraphIngestionEngine(docs,graphs['explicit'],explicit,config),
                       'contextual':ResolvingGraphIngestionEngine(docs,graphs['contextual'],contextual,config)}
            for path in paths:
                started = perf_counter()
                processed = docs.process(path,force_reprocess=True)
                process_ms += (perf_counter()-started)*1000
                for chunk in processed.chunks:
                    chunks[chunk.id] = chunk
                for name,engine in engines.items():
                    started = perf_counter()
                    result = engine.ingest_processed(processed)
                    elapsed = (perf_counter()-started)*1000
                    timings[name] += elapsed
                    print(f'{path.name} {name}: chunks={result.chunks_processed} mentions={result.entity_mentions} candidates={result.relationship_candidates} ingestion_ms={elapsed:.4f}')
                    for warning in result.warnings:
                        print('WARNING:',warning)
                    if repeat:
                        revision = graphs[name].revision
                        again = engine.ingest_processed(processed)
                        assert again.after == result.after and graphs[name].revision == revision
            stats = {name:graph.stats() for name,graph in graphs.items()}
            assert all(graph.verify_integrity() for graph in graphs.values())
        predictions = {}
        for name,path in graph_paths.items():
            with SQLiteGraphStore(path) as graph:
                assert graph.stats() == stats[name] and graph.verify_integrity()
                predictions[name] = collect_predictions(graph,chunks,ns)
                print(name,'graph:',stats[name])
        print(f'Document processing ms (shared): {process_ms:.4f}; unique chunks: {len(chunks)}')
        summaries = {name:summarize(value) for name,value in predictions.items()}
        for name,summary in summaries.items():
            print(f'{name}: target matches={len(summary["matched"])}/{len(EXPECTED)} recall={summary["recall"]:.4f} ingestion_ms={timings[name]:.4f}')
            for item in sorted(summary['extra']):
                print('REVIEWED EXTRA' if item in REVIEWED_EXTRA else 'REVIEW EXTRA',item)
        gained = predictions['contextual']-predictions['explicit']
        lost = predictions['explicit']-predictions['contextual']
        for item in sorted(gained):
            print('GAINED',item)
        for item in sorted(lost):
            print('LOST',item)
        for item in sorted(summaries['contextual']['missed']):
            print('MISSED',item)
        assert not lost, 'Contextual extraction must preserve explicit predictions.'
        if repeat:
            print('Repeated ingestion: PASS (both graphs)')
        print('Integrity, reopen, node and edge chunk provenance: PASS')
        print('Embedding calls: 0; vector queries: 0; generative LLM calls: 0; generation tokens: 0')
        print('Target recall only; gold is non-exhaustive and this is not a held-out corpus.')
        print('Temporary snapshots removed; existing stores untouched.')
        return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--repeat',action='store_true')
    args = parser.parse_args()
    evaluate(args.root,args.repeat)


if __name__ == '__main__':
    main()
