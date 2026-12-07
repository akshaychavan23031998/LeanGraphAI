"""Structured multi-hop development evaluation using the six actual PDF files.

Query plans and expected endpoints are independently specified test annotations.
The graph is created only by extraction/ingestion, never from those annotations.
No natural-language parser or answer generator is exercised in this phase.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
from runpy import run_path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from leangraph_ai.config import DocumentConfig
from leangraph_ai.documents import DocumentEngine
from leangraph_ai.extraction import IngestionConfig
from leangraph_ai.graph import SQLiteGraphStore, normalize_name
from leangraph_ai.resolution import ContextualRelationshipExtractor, ResolvingGraphIngestionEngine
from leangraph_ai.traversal import GraphTraversalEngine, TraversalConfig, TraversalRequest, TraversalStep

BASE=run_path(str(Path(__file__).with_name('27_pdf_resolution_evaluation.py')))
VOCAB,FILES=BASE['VOCAB'],BASE['FILES']
NS='cedar-traversal-evaluation'


@dataclass(frozen=True)
class Case:
    name: str
    start: str
    expected: tuple[str, ...]
    steps: tuple[TraversalStep, ...] = ()
    target: str | None = None
    target_type: str | None = None
    direction: str = 'outgoing'
    max_hops: int = 4
    shortest: bool = False
    hops: int | None = None


def step(predicate,target_type=None,direction='outgoing'):
    return TraversalStep(predicate,direction,target_type)


CONTAINS=step('contains','component')
COLLECTION=step('uses','collection')
MODEL=step('uses','model')
OWNER=step('owned_by','person')
MAINTAINER=step('maintained_by','person')
CASES=(
    Case('project owner','Cedar Search',('mira rao',),(OWNER,),hops=1),
    Case('pipeline owner','Cedar Search',('arjun mehta',),(CONTAINS,OWNER),hops=2),
    Case('collection owner','Cedar Search',('lina bose',),(CONTAINS,COLLECTION,OWNER),hops=3),
    Case('four-hop model maintainer','Cedar Search',('dev sen',),(CONTAINS,COLLECTION,MODEL,MAINTAINER),hops=4),
    Case('three-hop model maintainer','Cedar Search',('dev sen',),(CONTAINS,MODEL,MAINTAINER),hops=3),
    Case('pipeline model','RAG pipeline',('cedar-mini',),(MODEL,),hops=1),
    Case('reverse maintainer chain','Dev Sen',('cedar search',),(
        step('maintained_by','model','incoming'),step('uses','collection','incoming'),
        step('uses','component','incoming'),step('contains','project','incoming')),hops=4),
    Case('project collection owner','Project Cedar',('lina bose',),(COLLECTION,OWNER),hops=2),
    Case('runtime owner','model runtime',('neha iyer',),(OWNER,),hops=1),
    Case('shortest Dev Sen route','Cedar Search',('dev sen',),target='Dev Sen',shortest=True,hops=3),
    Case('unconnected runtime owner','Cedar Search',(),target='Neha Iyer'),
    Case('insufficient hop bound','Cedar Search',(),target='Dev Sen',max_hops=2),
    Case('wrong direct predicate','Cedar Search',(),(COLLECTION,)),
    Case('wrong direction','Dev Sen',(),(MAINTAINER,)),
    Case('unresolved project ownership','Project Cedar',(),(OWNER,)),
)


def run_case(engine, case, chunks, namespace=NS):
    start=engine.resolve_node(case.start,namespace=namespace)
    target=engine.resolve_node(case.target,namespace=namespace) if case.target else None
    query=TraversalRequest(start.entity_id,namespace=namespace,target_id=target.entity_id if target else None,
        target_type=case.target_type,steps=case.steps,direction=case.direction,shortest_only=case.shortest,
        config=TraversalConfig(max_hops=case.max_hops))
    result=engine.search(query)
    actual=tuple(sorted({normalize_name(p.nodes[-1].name) for p in result.paths}))
    assert result.complete, f'{case.name}: incomplete: {result.stop_reason}'
    assert actual==case.expected, f'{case.name}: expected {case.expected}, got {actual}'
    if case.hops is not None:
        assert result.paths and all(p.hop_count==case.hops for p in result.paths)
    if case.shortest:
        assert result.shortest_proven
    for path in result.paths:
        assert path.evidence or not path.edges
        for proof in path.evidence:
            BASE['validate_evidence'](proof,chunks)
    return result


def evaluate(root, *, rounds=1, chunker=None):
    if type(rounds) is not int or not 1<=rounds<=100:
        raise ValueError('rounds must be an integer in [1,100].')
    paths=[Path(root)/name for name in FILES]
    missing=[str(p) for p in paths if not p.is_file()]
    if missing:
        raise FileNotFoundError(', '.join(missing))
    if chunker is not None:
        print('DIAGNOSTIC ONLY: injected test chunker, not pinned tokenizer.')
    with TemporaryDirectory(prefix='leangraph-traversal-eval-') as folder:
        temp=Path(folder); db_path=temp/'graph.sqlite3'
        config=DocumentConfig(registry_path=temp/'documents.sqlite3',local_files_only=True)
        chunks={}; processing_ms=ingestion_ms=0.0
        with DocumentEngine(config=config,chunker=chunker) as docs, ContextualRelationshipExtractor(VOCAB,use_default_rules=False) as provider, SQLiteGraphStore(db_path) as graph:
            engine=ResolvingGraphIngestionEngine(docs,graph,provider,IngestionConfig(namespace=NS))
            for path in paths:
                started=perf_counter(); processed=docs.process(path,force_reprocess=True)
                processing_ms+=(perf_counter()-started)*1000
                chunks.update({c.id:c for c in processed.chunks})
                started=perf_counter(); result=engine.ingest_processed(processed)
                ingestion_ms+=(perf_counter()-started)*1000
                print(path.name,'chunks=',len(processed.chunks),'candidates=',result.relationship_candidates)
            stats=graph.stats(); assert graph.verify_integrity()
        with SQLiteGraphStore(db_path) as graph:
            assert graph.stats()==stats and graph.verify_integrity()
            predictions=BASE['collect_predictions'](graph,chunks,NS)
            summary=BASE['summarize'](predictions)
            print('Graph:',stats,'target matches:',len(summary['matched']),'/',len(BASE['EXPECTED']))
            print(f'Document processing ms: {processing_ms:.4f}; graph ingestion ms: {ingestion_ms:.4f}; chunks: {len(chunks)}')
            assert len(summary['matched'])>=15, 'Previously verified development coverage regressed.'
            assert not (summary['extra']-BASE['REVIEWED_EXTRA']), 'Unexpected relationship predictions need review.'
            revision=graph.revision; traversal=GraphTraversalEngine(graph)
            samples=[]; total_expansions=total_examined=0; max_frontier=0
            for run in range(rounds):
                for case in CASES:
                    started=perf_counter(); result=run_case(traversal,case,chunks)
                    samples.append((perf_counter()-started)*1000)
                    total_expansions+=result.expansions; total_examined+=result.edges_examined
                    max_frontier=max(max_frontier,result.peak_frontier)
                    if run==0:
                        print('PASS',case.name,'=>',case.expected or 'NO PATH IN SCOPE',
                              'hops=',[p.hop_count for p in result.paths], 'evidence=',len(result.evidence))
            assert graph.revision==revision and graph.stats()==stats and graph.verify_integrity()
            ordered=sorted(samples)
            from math import ceil
            print(f'Structured query cases: {len(CASES)}/{len(CASES)} PASS; requests: {len(samples)}')
            print(f'End-to-end lookup/traversal/validation median_ms={median(samples):.4f}; p95_ms={ordered[ceil(.95*len(ordered))-1]:.4f}')
            print('Total expansions:',total_expansions,'edges examined:',total_examined,'peak queued paths:',max_frontier)
            print('Integrity, reopen, source provenance, read-only traversal: PASS')
            print('Embedding calls: 0; vector queries: 0; LLM calls: 0; generation tokens: 0')
            print('Development fixture only; no natural-language parser, inference of absent facts or held-out evaluation.')
    print('Temporary graph and document registry removed; existing stores untouched.')
    return len(CASES)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--rounds',type=int,default=1)
    args=parser.parse_args()
    evaluate(args.root,rounds=args.rounds)


if __name__=='__main__':
    main()
