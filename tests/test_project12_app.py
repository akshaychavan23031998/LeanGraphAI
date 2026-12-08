"""HTTP and workspace contracts; fake worker is explicitly not an AI quality test."""
from hashlib import sha256
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient
from apps.backend.main import create_app
from apps.backend.workspace import Workspace, AppError, validate_filename

HEAD = {'X-LeanGraphAI':'local'}
PDF = b'%PDF-1.4\nsynthetic-contract-only\n%%EOF'
PDF2 = b'%PDF-1.4\nreplacement-contract-only\n%%EOF'


class FakeWorker:
    fail = False
    block = None
    def __init__(self, scratch, entries, **kwargs):
        if type(self).fail:
            raise AppError('Synthetic build failure.',422)
        self.alive=True
        self.entries=entries
        self.initial={'documents':[{'id':d['id'],'filename':d['filename'],'sha256':d['sha256'],'engine_document_id':sha256(d['path'].encode()).hexdigest(),'pages':1,'chunks':2} for d in entries], 'node_count':len(entries),'edge_count':0,'evidence_count':0,'chunk_count':2*len(entries),'warnings':[]}
    def close(self): self.alive=False
    def call(self,op,data):
        if self.block and op=='ask': self.block[0].set(); self.block[1].wait(5)
        if op=='overview': return self.initial
        if op=='graph': return {'nodes':[],'edges':[],'truncated':False}
        if op=='ask': return {'question':data['question'],'mode':data['mode'],'status':'unresolved','answer':'Insufficient evidence','reason':'Fake worker contract fixture','evidence':[],'citations':[],'paths':[],'llm_calls':0,'tokens':0,'embedding_calls':0,'vector_queries':0,'graph_searches':0,'literal_scan_chunks':0,'elapsed_ms':1}
        if op=='tool': return {'status':'ok','output':{'value':42},'name':data['name'],'elapsed_ms':1,'error':''}
        raise AssertionError(op)


def app_for(root, factory=FakeWorker):
    return create_app(root, workspace_factory=lambda path:Workspace(path,worker_factory=factory), hosts=frozenset({'testserver'}), serve_frontend=False)


@pytest.fixture
def client(tmp_path):
    FakeWorker.fail=False; FakeWorker.block=None
    with TestClient(app_for(tmp_path)) as c:
        yield c
    FakeWorker.fail=False; FakeWorker.block=None


def upload(c,name='a.pdf',raw=PDF):
    return c.post('/api/v1/documents',files={'file':(name,raw,'application/pdf')},headers=HEAD)


def test_health_and_defaults(client):
    assert client.get('/api/v1/health').json()=={'status':'ok','local_only':True,'generation_default':False}
    assert client.get('/api/v1/documents').json()=={'revision':0,'documents':[]}
    assert client.get('/api/v1/settings').json()['semantic_cache'] is False
    assert client.get('/api/v1/overview').json()['chunk_count']==0


def test_host_origin_mutation_guard(client):
    assert client.get('/api/v1/health',headers={'Host':'evil.example'}).status_code==403
    assert client.post('/api/v1/ask',json={'question':'hello'}).status_code==403
    assert client.post('/api/v1/ask',json={'question':'hello'},headers=HEAD|{'Origin':'https://evil.example'}).status_code==403
    assert client.get('/api/v1/health',headers={'Sec-Fetch-Site':'cross-site'}).status_code==403
    assert client.options('/api/v1/ask').status_code==405


def test_invalid_inputs(client):
    assert client.post('/api/v1/ask',json={'question':'','mode':'wrong'},headers=HEAD).status_code==422
    assert client.post('/api/v1/ask',json={'question':'q','allow_generation':'true'},headers=HEAD).status_code==422
    assert client.post('/api/v1/ask',json={'question':'q','secret':'redact'},headers=HEAD).status_code==422
    assert 'redact' not in client.post('/api/v1/ask',json={'question':'q','secret':'redact'},headers=HEAD).text
    assert client.post('/api/v1/ask',content=b'x'*32769,headers=HEAD).status_code==413
    assert client.post('/api/v1/ask',content=b'{"question":"a","question":"b"}',headers=HEAD|{'Content-Type':'application/json'}).status_code==422
    assert client.post('/api/v1/tools/execute',content=b'{"name":"calculate","arguments":{"left":1e999}}',headers=HEAD|{'Content-Type':'application/json'}).status_code==422
    assert upload(client,'bad.pdf',b'not-pdf').status_code==422
    assert upload(client,'../bad.pdf').status_code==400


@pytest.mark.parametrize('name',['../a.pdf','C:\\a.pdf','a/evil.pdf','NUL.pdf','COM1.pdf','a..b.pdf','script.html','é.pdf'])
def test_filename_rejection(name):
    with pytest.raises(AppError):validate_filename(name)


def test_upload_source_replace_delete(client):
    r=upload(client);assert r.status_code==201,r.text
    d=r.json()['documents'][0];assert r.json()['revision']==1
    assert d['version']==1 and d['sha256']==sha256(PDF).hexdigest()
    source=f"/api/v1/sources/{d['engine_document_id']}/{d['sha256']}"
    assert client.get(source).content==PDF
    assert client.get(source).headers['content-type']=='application/pdf'
    assert upload(client,'copy.pdf').status_code==409
    r=client.put(f"/api/v1/documents/{d['id']}",files={'file':('a.pdf',PDF2,'application/pdf')},headers=HEAD)
    assert r.status_code==200,r.text
    new=r.json()['documents'][0];assert new['id']==d['id'] and new['version']==2
    assert client.get(source).status_code==404
    assert client.get(f"/api/v1/sources/{new['engine_document_id']}/{new['sha256']}").content==PDF2
    assert client.delete(f"/api/v1/documents/{d['id']}",headers=HEAD).json()=={'revision':3,'documents':[]}
    assert client.get('/api/v1/documents').json()['documents']==[]


def test_failed_candidate_preserves_old_revision(client):
    old=upload(client).json();d=old['documents'][0]
    FakeWorker.fail=True
    r=client.put(f"/api/v1/documents/{d['id']}",files={'file':('a.pdf',PDF2,'application/pdf')},headers=HEAD)
    assert r.status_code==422
    assert client.get('/api/v1/documents').json()==old
    assert client.get(f"/api/v1/sources/{d['engine_document_id']}/{d['sha256']}").content==PDF
    FakeWorker.fail=False
    assert client.get('/api/v1/overview').json()['chunk_count']==2
    ws=client.app.state.workspace
    assert len(list(ws.blobs.iterdir()))==1


def test_atomic_batch(client):
    r=client.post('/api/v1/documents/batch',files=[('files',('a.pdf',PDF,'application/pdf')),('files',('b.pdf',PDF,'application/pdf'))],headers=HEAD)
    assert r.status_code==409
    assert client.get('/api/v1/documents').json()['revision']==0
    r=client.post('/api/v1/documents/batch',files=[('files',('a.pdf',PDF,'application/pdf')),('files',('b.pdf',PDF2,'application/pdf'))],headers=HEAD)
    assert r.status_code==201,r.text
    assert len(r.json()['documents'])==2 and r.json()['revision']==1
    assert client.post('/api/v1/documents/rebuild',json={},headers=HEAD).json()['revision']==2


def test_persistence_and_exclusive_workspace(tmp_path):
    with TestClient(app_for(tmp_path)) as c:
        previous=upload(c).json()
        with pytest.raises(RuntimeError):Workspace(tmp_path,worker_factory=FakeWorker)
    with TestClient(app_for(tmp_path)) as c:
        assert c.get('/api/v1/documents').json()==previous
        assert c.get('/api/v1/overview').json()['chunk_count']==2


def test_source_tampering_rejected(client):
    d=upload(client).json()['documents'][0]
    client.app.state.workspace.blob_path(d).write_bytes(PDF2)
    assert client.get(f"/api/v1/sources/{d['engine_document_id']}/{d['sha256']}").status_code==409


def test_models_persist_without_ollama(client):
    model={'name':'qwen2.5-coder:1.5b','provider':'ollama','role':'fast','enabled':True,'priority':10}
    assert client.put('/api/v1/models',json=model,headers=HEAD).json()==[model]
    assert client.get('/api/v1/models').json()==[model]
    assert client.put('/api/v1/models',json=model|{'provider':'cloud'},headers=HEAD).status_code==422
    assert client.put('/api/v1/models',json=model|{'enabled':False},headers=HEAD).json()[0]['enabled'] is False
    assert client.delete('/api/v1/models',params={'name':model['name']},headers=HEAD).json()==[]


def test_history_opt_in_and_payload_free_telemetry(client):
    q='PRIVATE_QUESTION_321'
    result=client.post('/api/v1/ask',json={'question':q},headers=HEAD)
    assert result.status_code==200
    assert client.get('/api/v1/history').json()=={'messages':[]}
    result=client.post('/api/v1/ask',json={'question':q,'save_history':True},headers=HEAD)
    assert result.json()['history_saved'] is True
    assert client.get('/api/v1/history').json()['messages'][0]['question']==q
    events=client.get('/api/v1/observability');assert q not in events.text and len(events.json()['events'])==2
    assert client.delete('/api/v1/history',headers=HEAD).json()=={'cleared':True}
    assert client.get('/api/v1/history').json()=={'messages':[]}


def test_busy_response(client):
    started=Event();release=Event();FakeWorker.block=(started,release)
    with ThreadPoolExecutor(1) as pool:
        future=pool.submit(client.post,'/api/v1/ask',json={'question':'question'},headers=HEAD)
        try:
            assert started.wait(3)
            assert client.get('/api/v1/documents').status_code==409
        finally:release.set()
        assert future.result(timeout=5).status_code==200


def test_actual_spawn_empty_worker(tmp_path):
    # Actual process lifecycle/IPC, no embedding or model call needed.
    with TestClient(create_app(tmp_path,hosts=frozenset({'testserver'}),serve_frontend=False)) as c:
        assert c.get('/api/v1/graph').json()=={'nodes':[],'edges':[],'truncated':False}
        r=c.post('/api/v1/ask',json={'question':'Who owns this?'},headers=HEAD)
        assert r.status_code==200,r.text
        assert r.json()['status']=='unresolved' and r.json()['llm_calls']==0
        tool=c.post('/api/v1/tools/execute',json={'name':'calculate','arguments':{'operation':'multiply','left':6,'right':7}},headers=HEAD)
        assert tool.status_code==200,tool.text
        assert tool.json()['output']=={'value':42}
        raw=c.post('/api/v1/tools/execute-json',json={'call':'{"name":"calculate","arguments":{"operation":"add","left":1,"left":2,"right":3}}'},headers=HEAD)
        assert raw.status_code==422
        agent=c.post('/api/v1/agents/run',json={'task':'Multiply 6 by 7 then multiply previous result by 2'},headers=HEAD)
        assert agent.status_code==200,agent.text
        assert agent.json()['status']=='completed' and agent.json()['outputs']['step_2']=={'value':84}
    assert not list((tmp_path/'scratch').glob('worker-*'))
