"""Agent orchestration and fail-closed boundaries."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event
import time
import pytest
from leangraph_ai.agents import (Action, AgentConfig, AgentEngine, AgentError,
                                OutputRef, Plan, Step, deterministic_plan)
from leangraph_ai.tools import create_registry, ToolSpec, Parameter


def engine(**kwargs):
    return AgentEngine(create_registry(),allowed=('calculate',),config=AgentConfig(**kwargs))


def calc(a,b,operation='multiply'):
    return Action.create('calculate',operation=operation,left=a,right=b)


@pytest.mark.parametrize('task,value',[
    ('Multiply 6 by 7',42),('Add 4 and 5.',9),('Subtract 3 from 8',5),
    ('Divide 12 by 4',3),('Multiply -2.5 by 4',-10),
    ('Multiply 6 by 7 then multiply previous result by 2',84),
    ('Add 2 and 3 then multiply the result by 4',20),
])
def test_commands(task,value):
    r=engine().run(task)
    assert r.status=='completed' and list(r.outputs.values())[-1]['value']==value
    assert r.planning_calls==r.planning_tokens==0


@pytest.mark.parametrize('task',['Delete files','Multiply 2 and 3','Multiply 2 by 3 then delete files',
                               'multiply 2 by 3 then','Multiply previous result by 2'])
def test_unsupported(task):
    r=engine().run(task)
    assert r.status=='unsupported' and r.tool_calls==0


@pytest.mark.parametrize('kwargs',[{'max_steps':0},{'max_tool_calls':33},{'max_replans':-1},
    {'max_elapsed_ms':True},{'max_trace_bytes':1},{'max_tool_output_bytes':0},
    {'allow_model_planning':1},{'execute_model_proposals':True},{'max_planning_tokens':0}])
def test_config(kwargs):
    with pytest.raises(AgentError): AgentConfig(**kwargs)


@pytest.mark.parametrize('task',['', ' '*3, 'x'*1025, 1])
def test_invalid_task(task):
    with pytest.raises(AgentError): engine().run(task)


def test_plan_static_validation_before_dispatch():
    r=engine().run(Plan((Step('a',calc(2,3)),Step('b',Action.create('shell')))))
    assert r.status=='rejected' and r.tool_calls==0


def test_invalid_static_argument():
    r=engine().run(Plan((Step('a',calc(2,3)),Step('b',calc(True,4)))))
    assert r.status=='rejected' and r.tool_calls==0


@pytest.mark.parametrize('steps',[
    (Step('a',calc(OutputRef('a','value'),3)),),
    (Step('a',calc(OutputRef('b','value'),3)),Step('b',calc(2,3))),
    (Step('a',calc(1,2)),Step('a',calc(3,4))),
])
def test_invalid_plan(steps):
    with pytest.raises(AgentError): Plan(steps)


def test_references_and_fresh_memory():
    e=engine(); p=Plan((Step('a',calc(2,3)),Step('b',calc(OutputRef('a','value'),4))))
    r=e.run(p); assert r.outputs['b']['value']==24 and r.tool_calls==2
    r.outputs['a']['value']=100
    assert r.outputs['a']['value']==6
    assert e.run(p).outputs['b']['value']==24


def test_missing_reference():
    r=engine().run(Plan((Step('a',calc(2,3)),Step('b',calc(OutputRef('a','missing'),2)))))
    assert r.status=='rejected' and r.tool_calls==1


def test_count_requires_list():
    r=engine().run(Plan((Step('a',calc(2,3)),Step('b',calc(OutputRef('a','value',True),2)))))
    assert r.status=='rejected' and r.tool_calls==1


@pytest.mark.parametrize('kwargs',[{'max_steps':1},{'max_tool_calls':1}])
def test_plan_budget(kwargs):
    r=engine(**kwargs).run('Multiply 2 by 3 then multiply 4 by 5')
    assert r.status=='budget' and r.tool_calls==0


def test_fallback():
    p=Plan((Step('a',calc(1,0,'divide'),calc(2,3)),Step('b',calc(OutputRef('a','value'),2))))
    r=engine().run(p)
    assert r.status=='completed' and r.tool_calls==3 and r.replans==1
    assert r.outputs['b']=={'value':12} and r.observations[0].status=='error'
    assert r.observations[1].fallback


@pytest.mark.parametrize('kwargs',[{'max_replans':0},{'max_tool_calls':1}])
def test_fallback_budget(kwargs):
    r=engine(**kwargs).run(Plan((Step('a',calc(1,0,'divide'),calc(2,3)),)))
    assert r.status=='budget' and r.tool_calls==1 and r.replans==0


def test_error_terminates():
    r=engine().run('Divide 1 by 0 then multiply 2 by 3')
    assert r.status=='error' and r.tool_calls==1


def test_loop():
    r=engine().run('Multiply 2 by 3 then multiply 2 by 3')
    assert r.status=='loop' and r.tool_calls==1


def test_trace_budget():
    reg=create_registry(); reg.register(ToolSpec('large','Large output',(),lambda:{'data':'x'*2000}))
    r=AgentEngine(reg,allowed=('large',),config=AgentConfig(max_trace_bytes=1024)).run(Plan((Step('a',Action.create('large')),)))
    assert r.status=='budget' and r.tool_calls==1 and not r.observations


def test_cooperative_time_limit():
    reg=create_registry(); reg.register(ToolSpec('slow','Slow output',(),lambda:time.sleep(.02) or {'value':1}))
    r=AgentEngine(reg,allowed=('slow',),config=AgentConfig(max_elapsed_ms=1)).run(Plan((Step('a',Action.create('slow')),)))
    assert r.status=='budget' and r.tool_calls==1


def test_busy_and_release():
    entered=Event(); release=Event()
    def slow():
        entered.set(); release.wait(2); return {'value':1}
    reg=create_registry(); reg.register(ToolSpec('slow','Slow output',(),slow))
    e=AgentEngine(reg,allowed=('slow',)); plan=Plan((Step('a',Action.create('slow')),))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(e.run,plan)
        try:
            assert entered.wait(2)
            assert e.run(plan).status=='busy'
        finally: release.set()
        assert future.result().status=='completed'
    assert e.run(plan).status=='completed'


def test_unapproved_tool():
    assert engine().run('List documents').status=='rejected'


def test_duplicate_action_argument():
    with pytest.raises(AgentError): Action('calculate',(('left',1),('left',2)))


def test_bad_fallback_preflight():
    r=engine().run(Plan((Step('a',calc(2,3),Action.create('shell')),)))
    assert r.status=='rejected' and r.tool_calls==0
