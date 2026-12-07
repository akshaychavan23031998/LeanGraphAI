"""Existing GraphRAG and BYOM integration; no external model calls."""
from types import SimpleNamespace
import pytest
from leangraph_ai.agents import Action, AgentConfig, AgentEngine, OutputRef, Plan, Step
from leangraph_ai.tools import create_registry, ToolRegistry, ToolSpec, Parameter
from test_hybrid_engine import system
from test_tool_integration import FakeRegistry, Guard, RAW


def agent(e,**kwargs):
    return AgentEngine(create_registry(e),allowed=('calculate','list_documents','ask_documents'),**kwargs)


def test_real_graph_adapter(system):
    graph,_,vector,e=system; rev=graph.revision
    r=agent(e).run('Who maintains Atlas-Mini? then multiply 6 by 7')
    assert r.status=='completed' and r.tool_calls==2
    assert r.outputs['step_1']['answer']=='Alice Brown' and r.outputs['step_1']['citations']
    assert r.outputs['step_2']['value']==42
    assert r.document_metrics['llm_calls']==r.document_metrics['embedding_calls']==0
    assert graph.revision==rev and vector.calls==0


def test_count_metadata(system):
    _,_,_,e=system
    r=agent(e).run('How many indexed documents? then multiply previous result by 7')
    assert r.status=='completed' and r.outputs['step_2']=={'value':7}


def test_abstention_stops(system):
    _,_,_,e=system
    r=agent(e).run('Who owns Unknown? then multiply 2 by 3')
    assert r.status=='unresolved' and r.tool_calls==1 and not r.outputs


def test_document_fallback(system):
    _,_,v,e=system
    p=Plan((Step('a',Action.create('ask_documents',question='Who maintains Atlas-Mini?',mode='vector'),
                 Action.create('ask_documents',question='Who maintains Atlas-Mini?',mode='graph')),))
    r=agent(e).run(p)
    assert r.status=='completed' and r.replans==1 and r.tool_calls==2
    assert r.outputs['a']['answer']=='Alice Brown' and r.outputs['a']['citations'] and v.calls==1


def test_conflict_never_fallback():
    reg=ToolRegistry(); calls=[]
    def ask(question,mode):
        calls.append(mode); return {'status':'conflict','citations':[]}
    reg.register(ToolSpec('ask_documents','Document question', (Parameter('question','string'),Parameter('mode','string')),ask))
    p=Plan((Step('a',Action.create('ask_documents',question='q',mode='auto'),Action.create('ask_documents',question='q',mode='graph')),))
    r=AgentEngine(reg,allowed=('ask_documents',)).run(p)
    assert r.status=='conflict' and calls==['auto'] and r.replans==0


@pytest.mark.parametrize('enabled,execute,expected,calls',[(False,False,'unsupported',0),(True,False,'approval_required',0),(True,True,'completed',1)])
def test_model_permissions(enabled,execute,expected,calls):
    models=FakeRegistry(RAW)
    e=AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(allow_model_planning=enabled,execute_model_proposals=execute),model_registry=models,resource_guard=Guard())
    r=e.run('Please work out the product.')
    assert r.status==expected and r.tool_calls==calls and models.provider.calls==int(enabled)
    if enabled: assert r.planning_tokens==15 and r.planning_calls==1
    if execute: assert r.outputs['step_1']=={'value':15}
    if expected=='approval_required': assert r.proposal==RAW


@pytest.mark.parametrize('raw',['null','not JSON','{"name":"shell","arguments":{}}'])
def test_model_invalid(raw):
    e=AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(allow_model_planning=True,execute_model_proposals=True),model_registry=FakeRegistry(raw),resource_guard=Guard())
    r=e.run('Please calculate.')
    assert r.status=='unsupported' and r.tool_calls==0 and r.planning_calls==1


def test_model_token_gate():
    e=AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(allow_model_planning=True,execute_model_proposals=True,max_planning_tokens=10),model_registry=FakeRegistry(RAW),resource_guard=Guard())
    r=e.run('Please calculate.')
    assert r.status=='budget' and r.planning_tokens==15 and r.tool_calls==0


def test_model_resource_gate():
    class Denied:
        def check(self): raise RuntimeError('secret')
    models=FakeRegistry(RAW)
    e=AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(allow_model_planning=True),model_registry=models,resource_guard=Denied())
    r=e.run('Please calculate.')
    assert r.status=='error' and not r.planning_usage_known and models.provider.calls==r.tool_calls==0
    assert 'secret' not in r.reason


def test_deterministic_preferred():
    models=FakeRegistry(RAW)
    e=AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(allow_model_planning=True),model_registry=models,resource_guard=Guard())
    assert e.run('Multiply 6 by 7').status=='completed' and models.provider.calls==0


@pytest.mark.parametrize('status',['ambiguous','incomplete','unresolved'])
def test_no_bypass_graph_abstention(status):
    reg=ToolRegistry(); calls=[]
    def ask(question,mode):
        calls.append(mode); return {'status':status,'citations':[]}
    reg.register(ToolSpec('ask_documents','Document question',(Parameter('question','string'),Parameter('mode','string')),ask))
    p=Plan((Step('a',Action.create('ask_documents',question='q',mode='graph'),Action.create('ask_documents',question='q',mode='vector')),))
    r=AgentEngine(reg,allowed=('ask_documents',)).run(p)
    assert r.status==status and calls==['graph'] and r.replans==0


def test_document_error_not_retried():
    reg=ToolRegistry(); calls=[]
    def ask(question,mode):
        calls.append(mode); raise RuntimeError('stale corpus')
    reg.register(ToolSpec('ask_documents','Document question',(Parameter('question','string'),Parameter('mode','string')),ask))
    p=Plan((Step('a',Action.create('ask_documents',question='q',mode='vector'),Action.create('ask_documents',question='q',mode='graph')),))
    r=AgentEngine(reg,allowed=('ask_documents',)).run(p)
    assert r.status=='error' and calls==['vector'] and r.replans==0
