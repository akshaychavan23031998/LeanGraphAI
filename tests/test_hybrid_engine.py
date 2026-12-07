from dataclasses import replace
from types import SimpleNamespace
from runpy import run_path
from pathlib import Path
import pytest
from leangraph_ai.graph import NetworkXGraphStore, GraphNode, GraphEdge, GraphTriple
from leangraph_ai.hybrid import HybridEngine, interpret
from leangraph_ai.indexing.schemas import IndexSnapshot, IndexedDocument
from leangraph_ai.rag.schemas import RAGResponse
from leangraph_ai.retrieval.citations import Evidence
from leangraph_ai.exceptions import RetrievalError
from leangraph_ai.traversal import TraversalConfig

DEMO = run_path(str(Path(__file__).resolve().parents[1]/'examples/28_graph_traversal.py'))

class Vector:
    def __init__(self, chunk):
        self.calls=0
        self.config=SimpleNamespace(generation_enabled=False)
        self.snapshot=IndexSnapshot('registry',1,[IndexedDocument(chunk.document_id,chunk.filename,chunk.content_hash,1,'sig','batch',['batch:'+chunk.id],0)])
        self.document_search=SimpleNamespace(index_engine=SimpleNamespace(snapshot=lambda:self.snapshot))
        self.response=RAGResponse('q','unknown','abstain','no support',1)
    def ask(self, request):
        self.calls+=1
        return replace(self.response,query=request.query)

@pytest.fixture
def system():
    with NetworkXGraphStore() as graph:
        source=DEMO['build_demo'](graph)
        v=Vector(source.chunk)
        yield graph,source,v,HybridEngine(graph,v,{source.chunk.id:source.chunk},namespace='demo')

@pytest.mark.parametrize('q,expected', [('Who maintains Atlas-Mini?','Alice Brown'),('What embedding model does atlas_docs use?','Atlas-Mini')])
def test_graph(system,q,expected):
    _,_,v,e=system
    r=e.ask(q)
    assert r.status=='answered' and r.answer==expected and r.evidence and v.calls==0

@pytest.mark.parametrize('q', ['Who owns Atlas Search?','Who owns Unknown?','Who owns Atlas Search and Atlas Pipeline?'])
def test_unresolved(system,q):
    _,_,v,e=system
    assert e.ask(q).status=='unresolved' and v.calls==0

def test_unsupported(system):
    _,_,v,e=system
    assert e.ask('Explain caching',mode='graph').status=='unsupported'
    assert e.ask('Explain caching').status=='unresolved' and v.calls==1

def test_hybrid(system):
    _,_,v,e=system
    r=e.ask('Who maintains Atlas-Mini?',mode='hybrid')
    assert r.status=='answered' and v.calls==1 and r.paths

def test_vector_validated(system):
    _,source,v,e=system
    proof=source.build_evidence(__import__('leangraph_ai.extraction',fromlist=['SourceSpan']).SourceSpan(0,len(source.chunk.text)))
    citation=replace(proof.citation,citation_id='S1')
    v.response=RAGResponse('q','Alice Brown [S1]','deterministic','supported',1,citations=[citation],evidence=[Evidence(proof.text,0.8,citation)],validation_status='supported')
    assert e.ask('Who maintains Atlas-Mini?',mode='vector').answer=='Alice Brown'
    assert e.ask('Who maintains Atlas-Mini?',mode='hybrid').status=='answered'
    v.response.answer='Bob [S1]'
    assert e.ask('Who maintains Atlas-Mini?',mode='hybrid').status=='conflict'
    v.response.evidence[0].text='tampered'
    with pytest.raises(RetrievalError): e.ask('Who maintains Atlas-Mini?',mode='vector')

def test_snapshot_change(system):
    _,_,v,e=system
    v.snapshot.corpus_version+=1
    with pytest.raises(RetrievalError): e.ask('Who maintains Atlas-Mini?')

def test_graph_change(system):
    graph,_,_,e=system
    graph.add_node(GraphNode.create('New','person',namespace='demo'))
    with pytest.raises(RetrievalError): e.ask('Who maintains Atlas-Mini?')

def test_corpus_mismatch(system):
    graph,source,v,_=system
    with pytest.raises(RetrievalError): HybridEngine(graph,v,{source.chunk.id:replace(source.chunk,content_hash='changed')})

def test_generation_gate(system):
    _,_,v,e=system
    v.config.generation_enabled=True
    with pytest.raises(RetrievalError): e.ask('Explain caching')
    assert e.ask('Who maintains Atlas-Mini?').status=='answered'

def test_budget(system):
    graph,source,v,_=system
    e=HybridEngine(graph,v,{source.chunk.id:source.chunk},namespace='demo',config=TraversalConfig(max_hops=0))
    assert e.ask('Who maintains Atlas-Mini?').status=='incomplete'

@pytest.mark.parametrize('q', ['Who maintains Atlas-Mini?','Who owns the collection used by Atlas Search?','Who owns the pipeline in Atlas Search?','Who is the owner of Atlas Search?'])
def test_interpret(q):
    assert interpret(q).steps


def test_four_hop_alternative(system):
    _,_,v,e=system
    r=e.ask('Who maintains the embedding model used by Atlas Search?')
    assert r.status=='answered' and r.answer=='Alice Brown'
    assert [p.hop_count for p in r.paths]==[4] and r.citations and v.calls==0


def test_component_route(system):
    _,_,_,e=system
    assert e.ask('Who maintains the embedding model used by Atlas Pipeline?').answer=='Alice Brown'


def test_exact_span_fusion(system):
    _,_,_,e=system
    g=e.ask('Who maintains Atlas-Mini?').evidence[0]
    both=e._fuse(graph_items=(g,),vector_items=(Evidence(g.text,.8,g.citation),))
    assert len(both)==1 and both[0].channels==('graph','vector') and both[0].similarity==.8


def test_citation_gate(system):
    _,source,v,e=system
    proof=source.build_evidence(__import__('leangraph_ai.extraction',fromlist=['SourceSpan']).SourceSpan(0,len(source.chunk.text)))
    citation=replace(proof.citation,citation_id='S1')
    v.response=RAGResponse('q','Alice Brown [S99]','deterministic','supported',1,citations=[citation],evidence=[Evidence(proof.text,.8,citation)],validation_status='supported')
    with pytest.raises(RetrievalError,match='citations'): e.ask('Who maintains Atlas-Mini?',mode='vector')


def test_graph_conflict(system):
    graph,source,v,_=system
    model=graph.find_nodes('Atlas-Mini',namespace='demo')[0]
    person=GraphNode.create('Bob Smith','person',namespace='demo')
    # Synthetic competing graph claim: the same span is a stand-in for a
    # second source here, testing conflict handling rather than entailment.
    proof=graph.outgoing_edges(model.entity_id,'maintained_by')[0].evidence
    graph.add_triple(GraphTriple(model,GraphEdge.create(model,'maintained_by',person,proof),person))
    e=HybridEngine(graph,v,{source.chunk.id:source.chunk},namespace='demo')
    r=e.ask('Who maintains Atlas-Mini?',mode='hybrid')
    assert r.status=='conflict' and len(r.paths)==2 and not r.citations and v.calls==0


def test_ambiguous_identity(system):
    graph,source,v,_=system
    graph.add_node(GraphNode.create('Atlas-Mini','model',namespace='demo',identity_key='other'))
    e=HybridEngine(graph,v,{source.chunk.id:source.chunk},namespace='demo')
    assert e.ask('Who maintains Atlas-Mini?',mode='hybrid').status=='ambiguous' and v.calls==0


def test_evidence_budget(system):
    graph,source,v,_=system
    e=HybridEngine(graph,v,{source.chunk.id:source.chunk},namespace='demo',max_evidence=1)
    with pytest.raises(RetrievalError,match='budget'): e.ask('Who maintains the embedding model used by Atlas Search?')


def test_stale_graph_evidence(system):
    graph,source,v,_=system
    # Matching IDs/hashes alone cannot prove source text; exact span checks fail.
    c=replace(source.chunk,text='x'*len(source.chunk.text))
    e=HybridEngine(graph,v,{c.id:c},namespace='demo')
    with pytest.raises(RetrievalError,match='source text'): e.ask('Who maintains Atlas-Mini?')


def test_vector_conflict(system):
    _,_,v,e=system
    v.response.validation_status='conflicting'
    assert e.ask('Who maintains Atlas-Mini?',mode='hybrid').status=='conflict'
