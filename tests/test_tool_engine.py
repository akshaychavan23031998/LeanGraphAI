import json
from concurrent.futures import ThreadPoolExecutor
import pytest
from leangraph_ai.tools import Parameter, ToolSpec, ToolRegistry, ToolSession, ToolError, create_registry


def session(**kwargs):
    return ToolSession(create_registry(),allowed=('calculate',),**kwargs)


@pytest.mark.parametrize('operation,left,right,expected',[('add',2,3,5),('subtract',2,3,-1),('multiply',3,7,21),('divide',8,2,4)])
def test_calculator(operation,left,right,expected):
    r=session().execute('calculate',dict(operation=operation,left=left,right=right))
    assert r.status=='ok' and r.output=={'value':expected} and r.elapsed_ms>=0


@pytest.mark.parametrize('raw',[
    '', '[]', 'null', '{}', '```json {} ```', '{"name":"calculate","name":"calculate","arguments":{}}',
    '{"name":"calculate","arguments":{"operation":"add","left":1,"left":2,"right":1}}',
    '{"name":"calculate","arguments":{"operation":"add","left":NaN,"right":1}}',
    '{"name":"calculate","arguments":{"operation":"add","left":Infinity,"right":1}}',
    '{"name":"calculate","arguments":{"operation":"add","left":1e1000,"right":1}}',
    '{"name":"shell","arguments":{}}', '{"name":"calculate","arguments":{},"extra":1}',
    '{"name":"calculate","arguments":[]}',
])
def test_invalid_json(raw):
    s=session()
    with pytest.raises(ToolError): s.execute_json(raw)
    assert s.calls==1


@pytest.mark.parametrize('args',[
    {}, {'operation':'add','left':1}, {'operation':'add','left':True,'right':1},
    {'operation':'add','left':'1','right':1}, {'operation':'add','left':1,'right':{}},
    {'operation':'add','left':1,'right':2,'extra':1}, {'operation':'eval','left':1,'right':2},
    {'operation':'add','left':10**16,'right':1},
])
def test_invalid_arguments(args):
    with pytest.raises(ToolError): session().execute('calculate',args)


@pytest.mark.parametrize('name,kind', [('a b','string'),('x','object'),('x','array'),('X','integer')])
def test_invalid_parameter(name,kind):
    with pytest.raises(ToolError): Parameter(name,kind)


@pytest.mark.parametrize('kind,value',[('integer',True),('integer',1.0),('number',True),('boolean',1),('string',' '),('string','abcd')])
def test_parameter_validation(kind,value):
    with pytest.raises(ToolError): Parameter('x',kind,max_length=3).validate(value)


def test_schema_and_duplicate():
    r=create_registry()
    schema=r.schemas(('calculate',))[0]['function']['parameters']
    assert schema['additionalProperties'] is False and set(schema['required'])=={'operation','left','right'}
    with pytest.raises(ToolError): r.register(r.get('calculate'))


def test_allowlist_and_preview():
    s=session(max_calls=1)
    raw='{"name":"calculate","arguments":{"operation":"add","left":1,"right":2}}'
    assert s.preview_json(raw)['name']=='calculate' and s.calls==0
    assert s.execute_json(raw).output=={'value':3}
    with pytest.raises(ToolError): s.execute_json(raw)
    with pytest.raises(ToolError): ToolSession(create_registry(),allowed=()).execute_json(raw)


@pytest.mark.parametrize('kwargs',[{'max_calls':0},{'max_calls':True},{'max_input_bytes':0},{'max_output_bytes':0},{'max_calls':33}])
def test_limits(kwargs):
    with pytest.raises(ToolError): session(**kwargs)


def test_input_output_bounds():
    args={'operation':'add','left':1,'right':2}
    with pytest.raises(ToolError): session(max_input_bytes=10).execute('calculate',args)
    r=session(max_output_bytes=1).execute('calculate',args)
    assert r.status=='error' and r.output is None


def test_error_redaction():
    def fail(): raise ValueError('private path')
    r=ToolRegistry(); r.register(ToolSpec('fail','Fail.',(),fail))
    out=ToolSession(r,allowed=('fail',)).execute('fail',{})
    assert out.status=='error' and 'private path' not in out.error
    assert session().execute('calculate',{'operation':'divide','left':1,'right':0}).status=='error'


def test_concurrent_budget():
    s=session(max_calls=4)
    def attempt(_):
        try: return s.execute('calculate',{'operation':'add','left':1,'right':1}).status
        except ToolError: return 'rejected'
    with ThreadPoolExecutor(max_workers=8) as pool:
        outcomes=list(pool.map(attempt,range(16)))
    assert outcomes.count('ok')==4 and s.calls==4


def test_nonserializable_output():
    r=ToolRegistry(); r.register(ToolSpec('bad','Bad output.',(),lambda:object()))
    assert ToolSession(r,allowed=('bad',)).execute('bad',{}).status=='error'
