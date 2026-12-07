"""Bounded traversal, directed evidence, parity and failure-mode regression."""
from dataclasses import replace
import pytest
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph import GraphNode, GraphEdge, GraphEvidence, NetworkXGraphStore, SQLiteGraphStore
from leangraph_ai.retrieval.citations import Citation
from leangraph_ai.traversal import GraphTraversalEngine, TraversalConfig, TraversalPath, TraversalRequest, TraversalStep


def evidence(text='a source assertion', label='E1'):
    return GraphEvidence(Citation(label, 'doc', 'fixture.pdf', 1, 1, 'hash', 'chunk', 0, len(text)), text)


def add(graph, source, target, predicate='uses', confidence=1.0, proof=None):
    edge = GraphEdge.create(source, predicate, target, (proof or evidence(),), confidence)
    return graph.add_edge(edge)


@pytest.fixture(params=['networkx', 'sqlite'])
def graph(request, tmp_path):
    with (NetworkXGraphStore() if request.param == 'networkx' else SQLiteGraphStore(tmp_path/'test.sqlite3')) as store:
        yield store


@pytest.fixture
def diamond(graph):
    nodes = {name: graph.add_node(GraphNode.create(name, 'component' if name != 'D' else 'model')) for name in 'ABCD'}
    a,b,c,d = (nodes[k] for k in 'ABCD')
    add(graph,a,b,confidence=.8)
    add(graph,b,d,confidence=.9)
    add(graph,a,c,confidence=.95)
    add(graph,c,d,confidence=.95)
    add(graph,d,a,'depends_on')
    add(graph,b,b,'supports')
    return nodes


@pytest.mark.parametrize('algorithm',['bfs','dfs'])
def test_diamond_paths(graph,diamond,algorithm):
    before = graph.revision
    a,d = diamond['A'],diamond['D']
    out = GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=d.entity_id,algorithm=algorithm))
    assert out.complete and len(out.paths)==2
    assert [p.confidence for p in out.paths]==[.95,.8]
    assert all(p.hop_count==2 for p in out.paths)
    assert len(out.evidence)==1  # identical source proof deduplicated across paths
    assert graph.revision==before


def test_shortest(graph,diamond):
    a,d = diamond['A'],diamond['D']
    add(graph,a,d,'supports',.6)
    out = GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=d.entity_id,shortest_only=True))
    assert out.shortest_proven and len(out.paths)==1 and out.paths[0].hop_count==1


def test_equal_shortest(graph,diamond):
    out = GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id,target_id=diamond['D'].entity_id,shortest_only=True))
    assert out.shortest_proven and len(out.paths)==2


def test_reverse_original_edges(graph,diamond):
    a,d=diamond['A'],diamond['D']
    out=GraphTraversalEngine(graph).search(TraversalRequest(d.entity_id,target_id=a.entity_id,direction='incoming',predicates=('uses',)))
    assert out.complete and len(out.paths)==2
    for p in out.paths:
        assert p.directions==('incoming','incoming')
        assert p.edges[0].target_id==d.entity_id
        assert p.edges[-1].source_id==a.entity_id


def test_mixed_walk(graph,diamond):
    a,b,c=(diamond[k] for k in 'ABC')
    out=GraphTraversalEngine(graph).search(TraversalRequest(b.entity_id,target_id=c.entity_id,steps=(TraversalStep('uses','incoming'),TraversalStep('uses'))))
    assert out.complete and len(out.paths)==1
    assert out.paths[0].nodes[1]==a and out.paths[0].directions==('incoming','outgoing')


def test_exact_sequence_and_type(graph,diamond):
    a,d=diamond['A'],diamond['D']
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_type='model',steps=(TraversalStep('uses',target_type='component'),TraversalStep('uses',target_type='model'))))
    assert out.complete and out.endpoint_ids==(d.entity_id,) and len(out.paths)==2
    miss=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,steps=(TraversalStep('uses',target_type='person'),)))
    assert miss.complete and not miss.paths


def test_predicate_and_confidence(graph,diamond):
    a,d=diamond['A'],diamond['D']
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=d.entity_id,predicates=('USES',),config=TraversalConfig(min_confidence=.9)))
    assert out.complete and len(out.paths)==1 and out.paths[0].confidence==.95


def test_hop_bound_and_zero(graph,diamond):
    a,d=diamond['A'],diamond['D']
    engine=GraphTraversalEngine(graph)
    miss=engine.search(TraversalRequest(a.entity_id,target_id=d.entity_id,config=TraversalConfig(max_hops=1)))
    assert miss.complete and not miss.paths
    zero=engine.search(TraversalRequest(a.entity_id,target_id=a.entity_id,shortest_only=True,config=TraversalConfig(max_hops=0)))
    assert zero.shortest_proven and zero.paths[0].hop_count==0 and not zero.evidence


def test_neighborhood_no_cycles(graph,diamond):
    out=GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id,direction='both'))
    assert out.complete and out.paths
    assert all(len({n.entity_id for n in p.nodes})==len(p.nodes) for p in out.paths)
    assert all(p.hop_count<=3 for p in out.paths)


@pytest.mark.parametrize('limit,reason',[
    ({'max_expansions':1},'max_expansions'),
    ({'max_edges_examined':1},'max_edges_examined'),
    ({'max_frontier':1},'max_frontier'),
    ({'max_paths':1},'max_paths'),
])
def test_budget_stops(graph,diamond,limit,reason):
    out=GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id,target_id=diamond['D'].entity_id,shortest_only=True,config=TraversalConfig(**limit)))
    assert not out.complete and out.stop_reason==reason and not out.shortest_proven
    assert out.expansions<=out.request.config.max_expansions
    assert out.edges_examined<=out.request.config.max_edges_examined
    assert out.peak_frontier<=out.request.config.max_frontier
    assert len(out.paths)<=out.request.config.max_paths


def test_exact_budget_not_false_truncation(graph):
    a,b=[graph.add_node(GraphNode.create(k,'concept')) for k in 'AB']
    add(graph,a,b)
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=b.entity_id,config=TraversalConfig(max_expansions=1,max_edges_examined=1,max_frontier=1,max_paths=1)))
    assert out.complete and len(out.paths)==1


def test_namespace_and_identity(graph,diamond):
    other=graph.add_node(GraphNode.create('A','component',namespace='private'))
    engine=GraphTraversalEngine(graph)
    assert engine.resolve_node('A')==diamond['A']
    assert engine.resolve_node('A',namespace='private')==other
    for request in (TraversalRequest(other.entity_id),TraversalRequest(diamond['A'].entity_id,target_id=other.entity_id),TraversalRequest('missing')):
        with pytest.raises(GraphStoreError): engine.search(request)
    graph.add_node(GraphNode.create('A','component',identity_key='second'))
    with pytest.raises(GraphStoreError,match='ambiguous'): engine.resolve_node('A')
    with pytest.raises(GraphStoreError): engine.resolve_node('unknown')


def test_conflicting_owners_not_collapsed(graph):
    project=graph.add_node(GraphNode.create('project','project'))
    owners=[graph.add_node(GraphNode.create(n,'person')) for n in ('Alice','Bob')]
    for owner in owners: add(graph,project,owner,'owned_by')
    out=GraphTraversalEngine(graph).search(TraversalRequest(project.entity_id,steps=(TraversalStep('owned_by',target_type='person'),)))
    assert out.complete and len(out.endpoint_ids)==2


def test_mutation_detected(graph,diamond,monkeypatch):
    original=graph.bounded_edges
    def mutate(*args,**kwargs):
        graph.add_node(GraphNode.create('new','concept'))
        return original(*args,**kwargs)
    monkeypatch.setattr(graph,'bounded_edges',mutate)
    with pytest.raises(GraphStoreError,match='changed'): GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id))


def test_invalid_path(graph,diamond):
    a,b=diamond['A'],diamond['B']
    edge=graph.outgoing_edges(a.entity_id)[0]
    with pytest.raises(GraphStoreError): TraversalPath((a,a),(edge,),('outgoing',))
    with pytest.raises(GraphStoreError): TraversalPath((a,b),(edge,),('incoming',))


@pytest.mark.parametrize('kwargs',[{'max_hops':-1},{'max_hops':13},{'max_frontier':0},{'max_paths':513},{'max_edges_examined':True},{'max_expansions':0},{'min_confidence':True},{'min_confidence':float('nan')}])
def test_invalid_config(kwargs):
    with pytest.raises(GraphStoreError): TraversalConfig(**kwargs)


@pytest.mark.parametrize('kwargs',[{'algorithm':'random'},{'direction':'up'},{'predicates':['uses']},{'target_type':'invalid'},{'shortest_only':True},{'shortest_only':True,'target_id':'b','algorithm':'dfs'},{'steps':(TraversalStep('uses'),),'predicates':('uses',)},{'steps':(TraversalStep('uses'),),'config':TraversalConfig(max_hops=0)}])
def test_invalid_request(kwargs):
    with pytest.raises(GraphStoreError): TraversalRequest('a',**kwargs)


def test_invalid_step():
    with pytest.raises(GraphStoreError): TraversalStep('uses','bad')
    with pytest.raises(GraphStoreError): TraversalStep('uses',target_type='bad')


def test_result_validation(graph,diamond):
    out=GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id,target_id=diamond['D'].entity_id))
    for changes in ({'complete':False},{'paths':out.paths[::-1]},{'expansions':1000000}):
        with pytest.raises(GraphStoreError): replace(out,**changes)


def test_bounded_adjacency(graph,diamond):
    a,d=diamond['A'],diamond['D']
    assert graph.bounded_edges(a.entity_id,limit=1)==graph.outgoing_edges(a.entity_id)[:1]
    assert graph.bounded_edges(d.entity_id,'USES',incoming=True,limit=1)==graph.incoming_edges(d.entity_id,'uses')[:1]
    for limit in (0,True,50002):
        with pytest.raises(GraphStoreError): graph.bounded_edges(a.entity_id,limit=limit)


def test_native_budget_does_not_call_unbounded(graph,diamond,monkeypatch):
    original=graph.bounded_edges
    calls=[]
    def track(*args,**kwargs):
        calls.append(kwargs['limit'])
        return original(*args,**kwargs)
    def fail(*args,**kwargs):
        raise AssertionError('Unbounded adjacency was requested.')
    monkeypatch.setattr(graph,'bounded_edges',track)
    monkeypatch.setattr(graph,'outgoing_edges',fail)
    monkeypatch.setattr(graph,'incoming_edges',fail)
    out=GraphTraversalEngine(graph).search(TraversalRequest(diamond['A'].entity_id,
         direction='both',config=TraversalConfig(max_edges_examined=1)))
    assert not out.complete and out.stop_reason=='max_edges_examined' and calls==[2]


def test_shortest_checks_entire_level_before_expanding(graph,diamond):
    a,d=diamond['A'],diamond['D']
    add(graph,a,d,'supports')
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=d.entity_id,
        shortest_only=True,config=TraversalConfig(max_expansions=1)))
    assert out.shortest_proven and out.expansions==1 and out.paths[0].hop_count==1


def test_resolve_registered_alias(graph):
    node=graph.add_node(GraphNode.create('Canonical Name','project',aliases=('Short Name',)))
    assert GraphTraversalEngine(graph).resolve_node('SHORT\nNAME',entity_type='project')==node


def test_multipredicate_filters(graph,diamond):
    a,d=diamond['A'],diamond['D']
    add(graph,a,d,'supports')
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=d.entity_id,
        predicates=('supports','USES','uses')))
    assert out.complete and [p.hop_count for p in out.paths]==[1,2,2]


def test_parallel_predicates_preserve_distinct_paths(graph):
    a,b=[graph.add_node(GraphNode.create(k,'concept')) for k in 'AB']
    add(graph,a,b,'uses'); add(graph,a,b,'supports')
    result=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,target_id=b.entity_id,shortest_only=True))
    assert result.complete and len(result.paths)==2 and result.endpoint_ids==(b.entity_id,)
    assert {p.edges[0].predicate for p in result.paths}=={'uses','supports'}


def test_both_directions_share_fetch_budget(graph,monkeypatch):
    a,b,c=[graph.add_node(GraphNode.create(k,'concept')) for k in 'ABC']
    add(graph,a,b); add(graph,c,a)
    original=graph.bounded_edges; calls=[]
    def track(*args,**kwargs):
        calls.append((kwargs.get('incoming',False),kwargs['limit']))
        return original(*args,**kwargs)
    monkeypatch.setattr(graph,'bounded_edges',track)
    out=GraphTraversalEngine(graph).search(TraversalRequest(a.entity_id,direction='both',config=TraversalConfig(max_edges_examined=1)))
    assert not out.complete and out.stop_reason=='max_edges_examined'
    assert calls==[(False,2),(True,1)] and out.edges_examined==1
