"""Compare BFS and DFS on a deterministic branching synthetic graph."""
import argparse
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from leangraph_ai.graph import GraphNode, GraphEdge, GraphEvidence, NetworkXGraphStore, SQLiteGraphStore
from leangraph_ai.retrieval.citations import Citation
from leangraph_ai.traversal import GraphTraversalEngine, TraversalConfig, TraversalRequest


def build_graph(graph,width):
    """Each synthetic edge has its own exact synthetic source record."""
    root=graph.add_node(GraphNode.create('Root','project'))
    target=graph.add_node(GraphNode.create('Target','model'))
    index=0
    def add(a,b):
        nonlocal index
        text=f'{a.name} uses {b.name}.'; index+=1
        doc=f'synthetic-{index}'
        digest=sha256(text.encode('utf-8')).hexdigest()
        proof=GraphEvidence(Citation('E1',doc,f'{doc}.txt',1,1,digest,doc,0,len(text)),text)
        graph.add_edge(GraphEdge.create(a,'uses',b,(proof,),.9))
    for i in range(width):
        parent=graph.add_node(GraphNode.create(f'Branch {i}','component')); add(root,parent)
        for j in range(width):
            child=graph.add_node(GraphNode.create(f'Leaf {i}-{j}','collection'))
            add(parent,child); add(child,target)
    return root,target


def benchmark(width=8,rounds=30):
    if type(width) is not int or not 1<=width<=16 or type(rounds) is not int or not 1<=rounds<=1000:
        raise ValueError('width must be 1..16; rounds must be 1..1000.')
    with TemporaryDirectory(prefix='leangraph-traversal-bench-') as folder:
        reference=None
        for name in ('NetworkX','SQLite'):
            with (NetworkXGraphStore() if name=='NetworkX' else SQLiteGraphStore(Path(folder)/'graph.sqlite3')) as graph:
                started=perf_counter(); root,target=build_graph(graph,width)
                print(name,'graph:',graph.stats(),'build_ms=',round((perf_counter()-started)*1000,4))
                engine=GraphTraversalEngine(graph); revision=graph.revision
                for algorithm,shortest in (('bfs',False),('dfs',False),('bfs',True)):
                    cfg=TraversalConfig(max_hops=3,max_paths=width*width)
                    req=TraversalRequest(root.entity_id,target_id=target.entity_id,algorithm=algorithm,shortest_only=shortest,config=cfg)
                    # Untimed correctness and warmup.
                    result=engine.search(req)
                    assert result.complete and len(result.paths)==width*width and all(p.hop_count==3 for p in result.paths)
                    expected=tuple(p.rank_key for p in result.paths)
                    if reference is None: reference=expected
                    assert expected==reference
                    samples=[]
                    for _ in range(rounds):
                        start=perf_counter(); result=engine.search(req); elapsed=(perf_counter()-start)*1000
                        assert result.complete and tuple(p.rank_key for p in result.paths)==reference
                        samples.append(elapsed)
                    print(f'{name} {algorithm} shortest={shortest}: requests={rounds}; paths={len(result.paths)}; '
                          f'median_ms={median(samples):.4f}; p95_ms={sorted(samples)[ceil(.95*rounds)-1]:.4f}; '
                          f'expansions={result.expansions}; examined={result.edges_examined}; peak_frontier={result.peak_frontier}')
                assert graph.revision==revision
                # Explicitly validate an incomplete high-degree search.
                limited=engine.search(TraversalRequest(root.entity_id,target_id=target.entity_id,
                           config=TraversalConfig(max_edges_examined=1)))
                assert not limited.complete and limited.stop_reason=='max_edges_examined'
        print('Backend parity, deterministic ranking, budget stop and read-only search: PASS')
        print('Timing includes traversal and result validation, excludes graph build and query construction.')
        print('Embedding calls: 0; vector queries: 0; LLM calls: 0; generation tokens: 0')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width',type=int,default=8)
    parser.add_argument('--rounds',type=int,default=30)
    args=parser.parse_args(); benchmark(args.width,args.rounds)


if __name__=='__main__':
    main()
