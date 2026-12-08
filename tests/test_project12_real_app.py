"""Opt-in real cached MiniLM/Chroma/GraphRAG integration on the target machine."""
import os
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from apps.backend.main import create_app

pytestmark=pytest.mark.skipif(os.environ.get('RUN_LEANGRAPH_REAL_APP')!='1',reason='Set RUN_LEANGRAPH_REAL_APP=1 with cached local MiniLM and locked dependencies')
HEAD={'X-LeanGraphAI':'local'}
FIXTURES=Path(__file__).resolve().parents[1]/'datasets'/'project11'/'transfer_pdfs'


def test_real_iris_workspace_lifecycle(tmp_path):
    app=create_app(tmp_path,hosts=frozenset({'testserver'}),serve_frontend=False)
    paths=sorted(FIXTURES.glob('*.pdf'))
    assert len(paths)==3
    files=[('files',(p.name,p.read_bytes(),'application/pdf')) for p in paths]
    with TestClient(app) as c:
        result=c.post('/api/v1/documents/batch',files=files,headers=HEAD)
        assert result.status_code==201,result.text
        docs=result.json()['documents'];assert len(docs)==3
        stats=c.get('/api/v1/overview').json();assert stats['chunk_count']>0 and stats['node_count']>0
        result=c.post('/api/v1/ask',json={'question':'Who is the project owner?','mode':'auto'},headers=HEAD)
        assert result.status_code==200,result.text
        answer=result.json();assert answer['status']=='answered' and answer['answer'].casefold()=='nora hale',answer
        assert answer['llm_calls']==answer['tokens']==0 and answer['citations']
        for citation in answer['citations']:
            source=c.get(f"/api/v1/sources/{citation['document_id']}/{citation['content_hash']}")
            assert source.status_code==200 and source.content.startswith(b'%PDF-')
        inspector=c.get('/api/v1/inspector/overview').json()
        revision=inspector['workspace_revision']; assert inspector['collection']['embedding_dimensions']==384
        document=inspector['documents'][0]
        base=f"/api/v1/inspector/documents/{document['id']}"
        response=c.get(f"{base}/chunks?revision={revision}"); assert response.status_code==200,response.text
        chunk=response.json()['items'][0]
        response=c.get(f"{base}/pages/{chunk['page_number']}?revision={revision}&limit=32000"); assert response.status_code==200,response.text
        assert response.json()['text'][chunk['start_char']:chunk['end_char']]==chunk['text']
        response=c.get(f"/api/v1/inspector/chunks/{chunk['id']}/embedding?revision={revision}"); assert response.status_code==200,response.text
        vector=response.json(); assert len(vector['embedding'])==384 and vector['float32_bytes']==1536
        response=c.get(f"/api/v1/inspector/vectors?revision={revision}&limit=2"); assert response.status_code==200,response.text
        assert len(response.json()['items'])==2 and 'embedding' not in response.json()['items'][0]
        response=c.post('/api/v1/inspector/retrieve',json={'question':'Who is the project owner?','mode':'auto','revision':revision},headers=HEAD)
        assert response.status_code==200,response.text
        inspected=response.json(); assert inspected['answer']['answer'].casefold()=='nora hale'
        assert inspected['answer']['llm_calls']==0 and inspected['answer_retrieval']==[]
        response=c.post('/api/v1/inspector/retrieve',json={'question':'Who is the project owner?','mode':'vector','revision':revision},headers=HEAD)
        assert response.status_code==200,response.text
        assert response.json()['answer_retrieval'] and response.json()['answer']['llm_calls']==0
        assert any(e['stage']=='fact_extraction' for e in response.json()['pipeline_events'])
        graph=c.get('/api/v1/graph').json();assert graph['nodes']
        tool=c.post('/api/v1/tools/execute',json={'name':'calculate','arguments':{'operation':'multiply','left':6,'right':7}},headers=HEAD)
        assert tool.json()['output']=={'value':42}
        agent=c.post('/api/v1/agents/run',json={'task':'How many indexed documents? then multiply previous result by 7'},headers=HEAD)
        assert agent.status_code==200,agent.text
        assert agent.json()['status']=='completed' and agent.json()['outputs']['step_2']=={'value':21}
        result=c.post('/api/v1/compare',json={'question':'Who is the project owner?'},headers=HEAD)
        assert result.status_code==200,result.text
        assert {a['mode'] for a in result.json()['results']}=={'auto','vector','graph','hybrid'}
        owner=next(d for d in docs if d['filename']=='iris_system.pdf')
        assert c.delete(f"/api/v1/documents/{owner['id']}",headers=HEAD).status_code==200
        assert c.get(f"/api/v1/sources/{owner['engine_document_id']}/{owner['sha256']}").status_code==404
        assert c.get('/api/v1/documents').json()['revision']==2
    with TestClient(create_app(tmp_path,hosts=frozenset({'testserver'}),serve_frontend=False)) as c:
        assert len(c.get('/api/v1/documents').json()['documents'])==2
        assert c.get('/api/v1/overview').status_code==200
    assert not list((tmp_path/'scratch').glob('worker-*'))


def test_real_transfer_evaluation(tmp_path):
    with TestClient(create_app(tmp_path,hosts=frozenset({'testserver'}),serve_frontend=False)) as c:
        r=c.post('/api/v1/evaluation/run',json={'suite':'transfer'},headers=HEAD)
        assert r.status_code==200,r.text
        report=r.json();assert report['dataset_id']=='iris_transfer'
        assert set(report['summary'])=={'auto','vector','graph','hybrid'}
        assert all(s['outcomes'].get('execution_error',0)==0 for s in report['summary'].values())
        assert report['run_id'] in c.get('/api/v1/evaluation').json()['run_ids']
        assert c.get(f"/api/v1/evaluation/{report['run_id']}").status_code==200
    assert not list((tmp_path/'scratch').glob('worker-*'))
