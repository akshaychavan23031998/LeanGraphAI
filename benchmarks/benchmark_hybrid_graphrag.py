"""Compare graph-only, vector-only, forced hybrid and auto on identical PDFs.

Measures development-corpus factual answers and abstention separately from
retrieval-only source hits. No LLM or new downloads required. No forced accuracy
threshold; misses are reported. Existing project data is never modified.
"""
if __name__ == '__main__':
    from pathlib import Path
    from runpy import run_path
    run_path(str(Path(__file__).resolve().parents[1]/'examples/hybrid_cli_isolation.py'))['isolate_cli']()

import argparse
from collections import Counter
from dataclasses import dataclass
from math import ceil
from pathlib import Path
from runpy import run_path
from statistics import median
from threading import Event, Thread
from contextlib import contextmanager
import psutil

DEMO = run_path(str(Path(__file__).resolve().parents[1]/'examples/30_hybrid_graphrag.py'))


@dataclass(frozen=True)
class Case:
    question: str
    expected: str | None
    kind: str = 'fact'
    sources: tuple[tuple[str,int], ...] = ()


# Explicit development annotations, separate from extraction and query grammar.
# None means no sufficiently supported answer in the fixture, not real-world
# nonexistence. Semantic retrieval questions use independent page annotations.
CASES = (
    Case('Who owns Cedar Search?', 'Mira Rao'),
    Case('Who owns the pipeline in Cedar Search?', 'Arjun Mehta','multi-hop'),
    Case('Who owns the collection used by Cedar Search?', 'Lina Bose','multi-hop'),
    Case('Who maintains the embedding model used by Cedar Search?', 'Dev Sen','multi-hop'),
    Case('Who owns the collection used by Project Cedar?', 'Lina Bose','multi-hop'),
    Case('Who owns the collection used by RAG pipeline?', 'Lina Bose','multi-hop'),
    Case('Who maintains the embedding model used by RAG pipeline?', 'Dev Sen','multi-hop'),
    Case('Who owns model runtime?', 'Neha Iyer'),
    Case('What embedding model does RAG pipeline use?', 'Cedar-Mini'),
    Case('What embedding model does cedar_manuals use?', 'Cedar-Mini'),
    Case('Who maintains Cedar-Mini?', 'Dev Sen'),
    Case('Who is the project owner?', 'Mira Rao'),
    Case('Who is the storage owner?', 'Lina Bose'),
    Case('Who is the model runtime owner?', 'Neha Iyer'),
    Case('Who is the RAG pipeline owner?', 'Arjun Mehta'),
    Case('Who is the machine learning lead?', 'Dev Sen'),
    Case('Who is the fictional graph owner?', 'Arjun Mehta'),
    Case('What is the annual revenue of Project Cedar?', None,'unanswerable'),
    Case('Who is the finance director?', None,'unanswerable'),
    Case('Who maintains Cedar-Fast?', None,'insufficient'),
    Case('Who owns Project Cedar?', None,'ambiguous'),
    Case('Explain the difference between an embedding encoder and a generative model.',None,'retrieval',(('llm_fundamentals.pdf',1),)),
    Case('Find passages about invalidating retrieval caches after a document update.',None,'retrieval',(('rag_architecture.pdf',3),('vector_databases.pdf',3))),
)
MODES = ('vector','graph','hybrid','auto')


def normalize(text):
    return ' '.join(text.casefold().strip().rstrip('.').split())


def score(case,result):
    if case.kind == 'retrieval':
        pages = {(e.citation.filename,e.citation.page_number) for e in result.evidence}
        return 'source_hit' if pages.intersection(case.sources) else 'source_miss'
    if case.expected is None:
        return 'correct_abstention' if result.status != 'answered' else 'wrong_answer'
    if result.status != 'answered':
        return 'missed_answer'
    return 'correct_answer' if normalize(result.answer)==normalize(case.expected) else 'wrong_answer'


@contextmanager
def sampled_rss():
    """Sample process RSS, not system or Ollama RAM; may miss brief peaks."""
    process = psutil.Process()
    state = {'start':process.memory_info().rss,'peak':0}
    stop = Event()
    def sample():
        while not stop.is_set():
            state['peak'] = max(state['peak'],process.memory_info().rss)
            stop.wait(.01)
    thread = Thread(target=sample,daemon=True)
    thread.start()
    try:
        yield state
    finally:
        stop.set(); thread.join()
        state['peak'] = max(state['start'],state['peak'],process.memory_info().rss)


def evaluate(engine, *, rounds=3, modes=MODES, cases=CASES):
    if type(rounds) is not int or not 1<=rounds<=20:
        raise ValueError('rounds must be integer in [1,20].')
    if not modes or any(mode not in MODES for mode in modes):
        raise ValueError('Invalid evaluation mode.')
    results = {}
    # Interleave mode order per question/round. Vector cache is disabled by
    # default in the builder, avoiding shared exact-cache warmness bias.
    counts = {m:Counter() for m in modes}; samples = {m:[] for m in modes}
    calls = {m:Counter() for m in modes}
    for round_id in range(rounds):
        for case_id,case in enumerate(cases):
            offset = (round_id+case_id)%len(modes)
            for mode in modes[offset:]+modes[:offset]:
                result = engine.ask(case.question,mode=mode)
                assert result.llm_calls==0 and result.tokens==0
                for e in result.evidence:
                    engine._validate(e)
                outcome = score(case,result)
                if round_id==0:
                    counts[mode][outcome]+=1
                    print(mode, outcome, case.question, '=>',result.answer, 'status=',result.status)
                samples[mode].append(result.elapsed_ms)
                calls[mode].update(embeddings=result.embedding_calls,vector_queries=result.vector_queries,
                                   graph_searches=result.graph_searches,graph_expansions=result.graph_expansions,
                                   graph_edges=result.graph_edges_examined,llm_calls=result.llm_calls,tokens=result.tokens,
                                   literal_scan_chunks=result.literal_scan_chunks)
    for mode in modes:
        ordered=sorted(samples[mode]); c=counts[mode]
        results[mode] = dict(outcomes=dict(c),requests=len(ordered),median_ms=median(ordered),
                             p95_ms=ordered[ceil(.95*len(ordered))-1],calls=dict(calls[mode]))
        print(mode, results[mode])
    print('First-round case outcomes; latency and call counters across all rounds.')
    print('Development fixture, not held-out accuracy. Source hits are not factual answers.')
    print('Auto/hybrid can use bounded literal role lookup; graph/vector baselines unchanged.')
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--rounds',type=int,default=3)
    args=parser.parse_args()
    if not 1<=args.rounds<=20:
        parser.error('rounds must be in [1,20]')
    with sampled_rss() as memory:
        with DEMO['build_system'](args.root,cache_enabled=False) as engine:
            with sampled_rss() as query_memory:
                evaluate(engine,rounds=args.rounds)
            print('Query process RSS sampled peak MiB:',round(query_memory['peak']/1048576,2))
    print('Build + query process RSS sampled peak MiB:',round(memory['peak']/1048576,2))
    print('RSS sampling interval 10ms; not guaranteed true peak; excludes other processes.')


if __name__=='__main__':
    main()
