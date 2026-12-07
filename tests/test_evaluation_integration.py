"""Real graph/tool/agent APIs with the existing small test corpus; no model downloads."""
from dataclasses import asdict
from types import SimpleNamespace
import json
from pathlib import Path
from runpy import run_path
import pytest
from leangraph_ai.evaluation import (Case, Page, Dataset, CorpusFile, Evaluator, RAGAdapter,
    ToolAdapter, AgentAdapter, ProposalAdapter, GenerationAdapter, Prediction, score)
from leangraph_ai.evaluation.adapters import check_sources
from leangraph_ai.tools import create_registry
from leangraph_ai.agents import AgentEngine
from test_hybrid_engine import system
from test_tool_integration import FakeRegistry, RAW, Guard


def test_rag_adapter(system):
    _,source,vector,engine=system
    c=Case('a','rag','answer','Who maintains Atlas-Mini?',('Alice Brown',),pages=(Page(source.chunk.filename,source.chunk.page_number),),require_citations=True)
    p=RAGAdapter(engine)(c,'graph')
    assert score(c,p)[0]=='correct_answer' and p.citations_valid==p.citations_total>0
    assert p.counters['embedding_calls']==0 and vector.calls==0


def test_provenance_tampering(system):
    _,source,_,engine=system
    r=engine.ask('Who maintains Atlas-Mini?')
    e=[asdict(x) for x in r.evidence]; c=[asdict(x) for x in r.citations]
    assert check_sources(e,c,engine.chunks)[2:]==(len(c),len(c),0)
    e[0]['text']='forged'
    result=check_sources(e,c,engine.chunks); assert result[4]==1 and result[3]<result[2]


@pytest.mark.parametrize('key,value',[('filename','wrong.pdf'),('document_version',99),('content_hash','wrong'),('start_char',-1),('page_number',0),('chunk_id','missing')])
def test_citation_mismatch(system,key,value):
    _,_,_,engine=system
    r=engine.ask('Who maintains Atlas-Mini?'); e=[asdict(x) for x in r.evidence]; c=[asdict(x) for x in r.citations]
    c[0][key]=value
    assert check_sources(e,c,engine.chunks)[3]<len(c)


def test_tools_and_agent_adapter(system):
    _,source,_,engine=system
    reg=create_registry(engine); allowed=('calculate','list_documents','ask_documents')
    tool=ToolAdapter(reg,allowed=allowed,chunks=engine.chunks)
    agent=AgentAdapter(AgentEngine(reg,allowed=allowed),engine.chunks)
    page=Page(source.chunk.filename,source.chunk.page_number)
    c=Case('ask','tool','answer',json.dumps({'name':'ask_documents','arguments':{'question':'Who maintains Atlas-Mini?'}}),('Alice Brown',),(page,),expected_tool='ask_documents',require_citations=True)
    assert score(c,tool(c,'tool'))[0]=='correct_answer'
    c=Case('dependent','agent','answer','How many indexed documents? then multiply previous result by 7',(7,),expected_tool='calculate',max_tool_calls=2)
    p=agent(c,'agent'); assert score(c,p)[0]=='correct_answer' and p.counters['tool_calls']==2
    c=Case('stop','agent','status','Who owns Unknown? then multiply 2 by 3',statuses=('unresolved',),max_tool_calls=1)
    assert score(c,agent(c,'agent'))[0]=='correct_abstention'


def test_agent_source_before_calculator(system):
    _,source,_,engine=system
    agent=AgentAdapter(AgentEngine(create_registry(engine),allowed=('calculate','ask_documents')),engine.chunks)
    c=Case('a','agent','answer','Who maintains Atlas-Mini? then multiply 6 by 7',(42,),(Page(source.chunk.filename,source.chunk.page_number),),require_citations=True)
    assert score(c,agent(c,'agent'))[0]=='correct_answer'


@pytest.mark.parametrize('task,status',[("not json",'rejected'),('{"name":"shell","arguments":{}}','rejected'),('{"name":"calculate","arguments":{"operation":"divide","left":2,"right":0}}','tool_error')])
def test_tool_failures(task,status):
    c=Case('a','tool','status',task,statuses=(status,))
    p=ToolAdapter(create_registry())(c,'tool')
    assert p.status==status and score(c,p)[0]=='correct_status'


def test_mock_model_proposal(monkeypatch):
    import leangraph_ai.tools.planner as planner
    monkeypatch.setattr(planner,'ResourceGuard',Guard)
    c=Case('a','proposal','answer','Please calculate.',(15,),expected_tool='calculate',max_tool_calls=1)
    p=ProposalAdapter(FakeRegistry(RAW))(c,'proposal')
    assert p.counters['llm_calls']==1 and p.counters['tokens']==15 and score(c,p)[0]=='correct_answer'


def test_mock_model_generation(monkeypatch):
    import leangraph_ai.models.resources as resource
    from leangraph_ai.models import GenerationResponse,GenerationMetrics
    monkeypatch.setattr(resource,'ResourceGuard',Guard)
    fake=SimpleNamespace(select=lambda **kwargs:SimpleNamespace(name='fake',provider='fake'),get_provider=lambda p:SimpleNamespace(generate=lambda req:GenerationResponse('Ada Roy','fake','fake',metrics=GenerationMetrics(prompt_tokens=10,output_tokens=3))))
    c=Case('g','generation','answer','Who?',('Ada Roy',))
    p=GenerationAdapter(fake)(c,'generation'); assert score(c,p)[0]=='correct_answer' and p.counters['tokens']==13


def test_new_cli_model_permission():
    demo=run_path(str(Path(__file__).resolve().parents[1]/'examples'/'35_evaluation.py'))
    with pytest.raises(ValueError,match='registry'): demo['run_suite']('models',Path('.'))
