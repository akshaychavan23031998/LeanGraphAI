"""Cross-interface acceptance: same synthetic data, distinct workspaces.

Empty/transport cases use real subprocess workers without indexing. Real Iris
cases are opt-in through the existing RUN_LEANGRAPH_REAL_APP convention.
No LLM generation, download, or private corpus required.
"""
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from apps.backend.main import create_app
from leangraph_ai import LeanGraphAI
from leangraph_ai.sdk import SDKValidationError, SDKResourceLimitError, SDKWorkspaceInUseError, SDKConflictError
from test_project13_batch3 import invoke, result, failure, REAL, FIXTURES

HEAD = {'X-LeanGraphAI': 'local'}
Q = 'Who is the project owner?'
TASK = 'Multiply 6 by 7 then multiply previous result by 2'
ARGS = {'operation': 'multiply', 'left': 6, 'right': 7}
STAT_KEYS = ('node_count','edge_count','evidence_count','chunk_count')


def http(root):
    return TestClient(create_app(root, hosts=frozenset({'testserver'}), serve_frontend=False))


def call(client, method, path, code=200, **kwargs):
    response = client.request(method, '/api/v1/'+path, headers=HEAD, **kwargs)
    assert response.status_code == code, response.text
    return response.json()


def cli(root, *args, timeout=330):
    return result(invoke(*args,'--workspace',root,'--json',timeout=timeout,console=True))


def cli_error(root, code, error, *args):
    return failure(invoke(*args,'--workspace',root,'--json',console=True),code,error)


def answer_projection(answer):
    # Per-workspace document/chunk IDs and trace/timing values are not stable.
    fields = ('question','mode','status','answer','reason','workspace_revision','selected_route','llm_calls','tokens')
    cites = ('filename','page_number','document_version','content_hash','start_char','end_char')
    return {k:answer[k] for k in fields} | {'citations': sorted(tuple(c[k] for k in cites) for c in answer['citations'])}


def retrieval_projection(search):
    evidence = search['retrieval']['evidence']
    return [(e['citation']['filename'], e['citation']['page_number'], e['citation']['content_hash']) for e in evidence]


def stats_projection(data):
    return tuple(data[k] for k in STAT_KEYS)


def assert_released(root):
    assert not list((root/'scratch').glob('worker-*'))
    # Reopen verifies the actual ownership lock, not existence of app.lock.
    with LeanGraphAI(root) as sdk:
        assert not sdk.status().worker_running


def test_empty_three_interface_parity(tmp_path):
    h, s, c = (tmp_path/x for x in ('http','sdk','cli'))
    with http(h) as client:
        health = call(client,'GET','health')
        assert health['local_only'] and not health['generation_default']
        a = call(client,'POST','ask',json={'question':Q})
        assert call(client,'POST','tools/execute',json={'name':'calculate','arguments':ARGS})['output'] == {'value':42}
        agent = call(client,'POST','agents/run',json={'task':TASK})
        assert agent['status']=='completed' and agent['outputs']['step_2']=={'value':84}
        assert call(client,'GET','history')['messages']==[]
        assert call(client,'GET','documents')['revision']==0
        call(client,'POST','ask',code=422,json={'question':' '})
        with pytest.raises(SDKWorkspaceInUseError):
            LeanGraphAI(h)
        cli_error(h,3,'workspace_in_use','status')
    with LeanGraphAI(s) as sdk:
        status = sdk.status()
        assert status.local_only and not status.generation_default and not status.history_default
        b = sdk.ask(Q).to_dict()
        assert sdk.execute_tool('calculate',ARGS).output=={'value':42}
        agent = sdk.run_agent(TASK)
        assert agent.status=='completed' and agent.outputs['step_2']=={'value':84}
        assert sdk.chat_history()==[]
        with pytest.raises(SDKValidationError):
            sdk.ask(' ')
        cli_error(s,3,'workspace_in_use','status')
    status = cli(c,'init')
    assert status['local_only'] and not status['generation_default'] and not status['history_default']
    d = cli(c,'ask',Q)
    assert cli(c,'tools','calculate','multiply','6','7')['output']=={'value':42}
    agent = cli(c,'agents','run',TASK)
    assert agent['status']=='completed' and agent['outputs']['step_2']=={'value':84}
    assert cli(c,'history','list')==[]
    cli_error(c,2,'invalid_input','ask',' ')
    assert answer_projection(a)==answer_projection(b)==answer_projection(d)
    assert a['status']=='unresolved' and a['llm_calls']==a['tokens']==0 and not a['citations']
    for root in (h,s,c):
        assert_released(root)


def test_batch_limits_and_atomic_rejection_three_interfaces(tmp_path):
    # Rejection before model work: duplicate and over-limit batches, no publication.
    pdf = sorted(FIXTURES.glob('*.pdf'))[0]
    h,s,c = (tmp_path/x for x in ('http','sdk','cli'))
    f = ('files',(pdf.name,pdf.read_bytes(),'application/pdf'))
    with http(h) as client:
        call(client,'POST','documents/batch',code=409,files=[f,f])
        call(client,'POST','documents/batch',code=413,files=[f]*21)
        assert call(client,'GET','documents')=={'revision':0,'documents':[]}
    with LeanGraphAI(s) as sdk:
        with pytest.raises(SDKConflictError):
            sdk.ingest_many([pdf,pdf])
        with pytest.raises(SDKResourceLimitError):
            sdk.ingest_many([pdf]*21)
        assert sdk.document_snapshot().to_dict()=={'revision':0,'documents':[]}
    cli(c,'init')
    cli_error(c,3,'conflict','ingest',pdf,pdf)
    cli_error(c,5,'resource_limit','ingest',*([pdf]*21))
    assert cli(c,'documents','list')==[] and cli(c,'status')['workspace_revision']==0
    for root in (h,s,c):
        assert_released(root)


@REAL
def test_real_iris_three_interface_parity(tmp_path):
    paths = sorted(FIXTURES.glob('*.pdf'))
    assert len(paths)==3
    h,s,c = (tmp_path/x for x in ('http','sdk','cli'))
    files = [('files',(p.name,p.read_bytes(),'application/pdf')) for p in paths]
    expected = {p.name:sha256(p.read_bytes()).hexdigest() for p in paths}
    def manifest(data):
        assert data['revision']==1
        assert {d['filename']:d['sha256'] for d in data['documents']}==expected
    with http(h) as client:
        manifest(call(client,'POST','documents/batch',code=201,files=files))
        a = call(client,'POST','ask',json={'question':Q})
        for cite in a['citations']:
            response = client.get(f"/api/v1/sources/{cite['document_id']}/{cite['content_hash']}")
            assert response.status_code==200 and sha256(response.content).hexdigest()==expected[cite['filename']]==cite['content_hash']
        ar = call(client,'POST','inspector/retrieve',json={'question':Q,'mode':'vector','revision':1})
        ag = call(client,'GET','overview')
        assert call(client,'GET','history')['messages']==[]
        call(client,'POST','documents/batch',code=409,files=files)
        manifest(call(client,'GET','documents'))
    assert_released(h)
    with LeanGraphAI(s) as sdk:
        manifest(sdk.ingest_many(paths).to_dict())
        b = sdk.ask(Q).to_dict()
        for cite in b['citations']:
            assert sha256(sdk.read_source(cite['document_id'],cite['content_hash'])).hexdigest()==expected[cite['filename']]==cite['content_hash']
        br = sdk.search(Q,mode='vector',revision=1).to_dict()
        bg = sdk.graph_stats().to_dict()
        assert sdk.chat_history()==[]
        with pytest.raises(SDKConflictError):
            sdk.ingest_many(paths)
        manifest(sdk.document_snapshot().to_dict())
    assert_released(s)
    cli(c,'init')
    manifest(cli(c,'ingest',*paths))
    d = cli(c,'ask',Q)
    for cite in d['citations']:
        verified = cli(c,'documents','verify-source',cite['document_id'],cite['content_hash'])
        assert verified['verified'] and verified['content_hash']==expected[cite['filename']]==cite['content_hash']
    dr = cli(c,'search',Q,'--mode','vector','--revision','1')
    dg = cli(c,'graph','stats')
    assert cli(c,'history','list')==[]
    cli_error(c,3,'conflict','ingest',*paths)
    assert cli(c,'status')['workspace_revision']==1
    assert_released(c)
    assert answer_projection(a)==answer_projection(b)==answer_projection(d)
    assert a['status']=='answered' and a['answer']=='Nora Hale' and a['selected_route']=='literal'
    assert a['llm_calls']==a['tokens']==0 and len(a['citations'])==1
    assert retrieval_projection(ar)==retrieval_projection(br)==retrieval_projection(dr)
    assert len(retrieval_projection(ar))==2
    assert stats_projection(ag)==stats_projection(bg)==stats_projection(dg)==(8,4,27,6)
    # Reopen after all owners close. No second index upload.
    for root in (h,s,c):
        with LeanGraphAI(root) as sdk:
            manifest(sdk.document_snapshot().to_dict())
            assert sdk.chat_history()==[]
