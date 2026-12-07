"""Evaluate targeted project facts over actual PDF chunks, in temporary stores."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import argparse
from leangraph_ai.config import DocumentConfig
from leangraph_ai.documents.engine import DocumentEngine
from leangraph_ai.extraction import (DeterministicRelationshipExtractor, GraphIngestionEngine,
    IngestionConfig, VocabularyEntry)
from leangraph_ai.graph import SQLiteGraphStore
from leangraph_ai.graph.schemas import normalize_name

# Domain vocabulary supplied by the caller, not hardcoded into the extractor.
VOCAB = tuple(VocabularyEntry(n,t) for n,t in (
    ('Cedar Search','project'), ('Project Cedar','project'), ('Mira Rao','person'),
    ('Dev Sen','person'), ('Lina Bose','person'), ('Arjun Mehta','person'), ('Neha Iyer','person'),
    ('RAG pipeline','component'), ('cedar_manuals','collection'), ('Cedar-Mini','model'),
    ('Cedar-Fast','model'), ('Cedar-Reason','model'), ('evaluation','concept'),
    ('evaluation set','concept'), ('model runtime','component'), ('context assembly','component'),
    ('abstention policy','concept'), ('Cedar model roles','concept'), ('project acceptance criteria','concept')))

FILES = ('ai_fundamentals.pdf','knowledge_graphs.pdf','llm_fundamentals.pdf',
         'machine_learning.pdf','rag_architecture.pdf','vector_databases.pdf')
# Page-specific development targets, not an exhaustive annotation of every fact.
GOLD = {
    ('ai_fundamentals.pdf',1): {('cedar search','owned_by','mira rao')},
    ('knowledge_graphs.pdf',1): {('cedar search','owned_by','mira rao'),('evaluation','owned_by','dev sen'),
        ('cedar_manuals','owned_by','lina bose'),('rag pipeline','owned_by','arjun mehta'),('model runtime','owned_by','neha iyer')},
    ('knowledge_graphs.pdf',2): {('cedar search','contains','rag pipeline'),('rag pipeline','uses','cedar_manuals'),
        ('cedar_manuals','uses','cedar-mini'),('cedar-mini','maintained_by','dev sen')},
    ('llm_fundamentals.pdf',1): {('model runtime','owned_by','neha iyer')},
    ('machine_learning.pdf',3): {('evaluation set','owned_by','dev sen'),('project acceptance criteria','owned_by','mira rao')},
    ('rag_architecture.pdf',1): {('rag pipeline','owned_by','arjun mehta'),('cedar_manuals','owned_by','lina bose'),('rag pipeline','uses','cedar-mini')},
    ('vector_databases.pdf',1): {('cedar_manuals','owned_by','lina bose'),('cedar_manuals','uses','cedar-mini')},
}


class TimedExtractor(DeterministicRelationshipExtractor):
    def __init__(self):
        super().__init__(VOCAB, use_default_rules=False)
        self.elapsed_ms = 0.0
        self.calls = 0

    def extract(self, request):
        start = perf_counter()
        result = super().extract(request)
        self.elapsed_ms += (perf_counter()-start)*1000
        self.calls += 1
        return result


def evaluate(root, repeat=False):
    paths = [root / name for name in FILES]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    with TemporaryDirectory(prefix='leangraph-pdf-eval-') as folder:
        temp = Path(folder)
        graph_path = temp / 'graph.sqlite3'
        cfg = DocumentConfig(registry_path=temp/'documents.sqlite3', local_files_only=True)
        namespace = 'cedar-evaluation'
        with DocumentEngine(config=cfg) as docs, TimedExtractor() as provider:
            with SQLiteGraphStore(graph_path) as graph:
                engine = GraphIngestionEngine(docs, graph, provider, IngestionConfig(namespace=namespace))
                chunks = {}
                totals = [0.0,0.0,0.0]
                for path in paths:
                    start = perf_counter()
                    processed = docs.process(path, force_reprocess=True)
                    process_ms = (perf_counter()-start)*1000
                    for chunk in processed.chunks:
                        chunks[chunk.id] = chunk
                    previous = provider.elapsed_ms
                    start = perf_counter()
                    result = engine.ingest_processed(processed)
                    ingest_ms = (perf_counter()-start)*1000
                    extract_ms = provider.elapsed_ms-previous
                    totals[0] += process_ms; totals[1] += extract_ms; totals[2] += ingest_ms
                    print(f'{path.name}: chunks={result.chunks_processed} mentions={result.entity_mentions} candidates={result.relationship_candidates}')
                    print(f'  processing_ms={process_ms:.4f} extraction_ms={extract_ms:.4f} ingestion_including_extraction_ms={ingest_ms:.4f}')
                    for warning in result.warnings:
                        print('  Warning:', warning)
                    if repeat:
                        revision = graph.revision
                        again = engine.ingest_processed(processed)
                        assert again.after == result.after and graph.revision == revision
                stats = graph.stats()
                assert graph.verify_integrity()
                print('Graph:', stats)
                print('Processing total ms:', round(totals[0],4))
                print('Extraction total ms:', round(totals[1],4))
                print('Ingestion total ms (includes extraction):', round(totals[2],4))
                print('Other ingestion overhead ms (includes validation and writes):', round(totals[2]-totals[1],4))
                if repeat:
                    print('Repeated ingestion: PASS')
            with SQLiteGraphStore(graph_path) as graph:
                assert graph.stats() == stats and graph.verify_integrity()
                predicted = set()
                seen = set()
                for entry in VOCAB:
                    for node in graph.find_nodes(entry.text, namespace=namespace, entity_type=entry.entity_type):
                        for edge in graph.outgoing_edges(node.entity_id):
                            if edge.edge_id in seen:
                                continue
                            seen.add(edge.edge_id)
                            target = graph.get_node(edge.target_id)
                            triple = (normalize_name(node.name),edge.predicate,normalize_name(target.name))
                            for evidence in edge.evidence:
                                c = evidence.citation
                                chunk = chunks[c.chunk_id]
                                assert (c.filename,c.page_number,c.document_id,c.document_version,c.content_hash) == (chunk.filename,chunk.page_number,chunk.document_id,chunk.document_version,chunk.content_hash)
                                left,right = c.start_char-chunk.start_char,c.end_char-chunk.start_char
                                assert 0 <= left < right <= len(chunk.text) and chunk.text[left:right] == evidence.text
                                predicted.add((c.filename,c.page_number,*triple))
                                print('EDGE', triple, c.label, repr(evidence.text))
                assert len(seen) == stats.edge_count, 'Evaluation vocabulary did not enumerate all graph edges.'
                expected = {(filename,page,*triple) for (filename,page),triples in GOLD.items() for triple in triples}
                matched, missed, extra = predicted & expected, expected-predicted, predicted-expected
                print('Target matches:',len(matched),'/',len(expected))
                print('Target recall:',f'{len(matched)/len(expected):.4f}')
                print('Additional page-triples requiring review:',len(extra))
                for item in sorted(missed): print('MISSED',item)
                for item in sorted(extra): print('REVIEW',item)
                print('Precision/F1: pending review of additional predictions; gold is not exhaustive.')
                print('Integrity, reopen and chunk provenance: PASS')
        print('Embedding calls: 0; vector queries: 0; generative LLM calls: 0; generation tokens: 0')
        print('Temporary snapshot removed after evaluation; existing project databases untouched.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--repeat',action='store_true')
    args = parser.parse_args()
    evaluate(args.root,args.repeat)


if __name__ == '__main__':
    main()
