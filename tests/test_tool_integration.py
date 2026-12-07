from types import SimpleNamespace
import pytest
from leangraph_ai.tools import ToolSession, ToolError, create_registry, propose_call
from leangraph_ai.models import GenerationResponse, GenerationMetrics
from test_hybrid_engine import system


class FakeModel:
    def __init__(self, text): self.text=text; self.calls=0
    def generate(self, request):
        self.calls+=1
        assert request.max_output_tokens==256 and request.temperature==0
        return GenerationResponse(self.text,'fake','test',metrics=GenerationMetrics(prompt_tokens=10,output_tokens=5))


class FakeRegistry:
    def __init__(self, text): self.provider=FakeModel(text)
    def select(self, role): return SimpleNamespace(provider='test',name='fake')
    def get_provider(self, name): return self.provider


class Guard:
    def check(self): pass


RAW='{"name":"calculate","arguments":{"operation":"multiply","left":3,"right":5}}'


@pytest.mark.parametrize('raw,status',[(RAW,'proposed'),('null','no_tool'),('not JSON','invalid'),
    ('{"name":"shell","arguments":{}}','invalid'),('{"name":"calculate","arguments":{}}','invalid')])
def test_proposal(raw,status):
    s=ToolSession(create_registry(),allowed=('calculate',))
    models=FakeRegistry(raw)
    p=propose_call('Calculate a total',s,models,enabled=True,resource_guard=Guard())
    assert p.status==status and p.llm_calls==1 and p.tokens==15 and s.calls==0
    assert models.provider.calls==1
    if p.status=='proposed': assert s.execute_json(p.raw).output=={'value':15}
    else: assert p.raw is None


def test_model_gate():
    s=ToolSession(create_registry(),allowed=('calculate',)); models=FakeRegistry(RAW)
    with pytest.raises(ToolError): propose_call('Calculate a total',s,models)
    assert models.provider.calls==s.calls==0


def test_resource_gate():
    class Denied:
        def check(self): raise ToolError('RAM')
    models=FakeRegistry(RAW); s=ToolSession(create_registry(),allowed=('calculate',))
    with pytest.raises(ToolError): propose_call('Calculate',s,models,enabled=True,resource_guard=Denied())
    assert models.provider.calls==0


def test_graph_tool(system):
    graph,_,v,engine=system
    rev=graph.revision
    s=ToolSession(create_registry(engine),allowed=('ask_documents','list_documents'))
    out=s.execute('ask_documents',{'question':'Who maintains Atlas-Mini?'}).output
    assert out['answer']=='Alice Brown' and out['citations'] and out['paths']
    assert out['paths'][0]['edges'][0]['predicate']=='maintained_by'
    assert out['metrics']['llm_calls']==0 and v.calls==0 and graph.revision==rev
    assert len(s.execute('list_documents',{}).output['documents'])==1


def test_document_generation_gate(system):
    _,_,v,e=system; v.config.generation_enabled=True
    s=ToolSession(create_registry(e),allowed=('ask_documents',))
    r=s.execute('ask_documents',{'question':'Explain caching','mode':'vector'})
    assert r.status=='error' and v.calls==0
