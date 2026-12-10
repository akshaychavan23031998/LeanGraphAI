"""Inspector contract and provenance tests; no model needed for fake storage."""
from contextlib import ExitStack
from dataclasses import dataclass
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from apps.backend.main import create_app
from apps.backend.inspector import Inspector
from apps.backend.worker import Runtime
from test_project12_app import FakeWorker, app_for, upload, HEAD


@dataclass
class Chunk:
    id: str = 'chunk'
    document_id: str = 'doc'
    filename: str = 'test.pdf'
    page_number: int = 1
    start_char: int = 0
    end_char: int = 4
    text: str = 'Text'
    def metadata(self):
        return {'document_id': self.document_id, 'filename': self.filename, 'page_number': self.page_number}


@dataclass
class Info:
    embedding_model: str = 'fixture'
    embedding_dimensions: int = 2
    name: str = 'fixture'
    distance_metric: str = 'cosine'
    persist_directory: str = '/private/path'


@pytest.fixture
def runtime():
    chunk = Chunk()
    metadata = chunk.metadata() | {'index_batch_id':'batch','chunk_id':'chunk'}
    class Collection:
        def get(self, ids, include):
            assert ids == ['batch:chunk']
            return {'ids':ids,'documents':['Text'],'metadatas':[metadata], 'embeddings':[[.6,.8]]}
    store = NS(_collection=Collection(),embedding_revision='fixture', inspect_vector=lambda record_id, include_embedding: {
        'id': record_id, 'text': 'Text', 'metadata': metadata,
        **({'embedding': [.6, .8]} if include_embedding else {})
    })
    index = NS(vector_engine=NS(store=store, info=Info), snapshot=lambda:NS(documents=[NS(document_id='doc',index_batch_id='batch',chunk_ids=['batch:chunk'])]))
    return NS(documents=[{'id':'appdoc','engine_document_id':'doc'}], chunks={'chunk':chunk},
              engine=NS(_check=lambda:None), search=NS(index_engine=index), stats={}, warnings=[])


def test_stored_vector(runtime):
    view = Inspector(runtime)
    row = view.dispatch('embedding',{'id':'chunk'})
    assert row['embedding']==[.6,.8] and row['float32_bytes']==8
    assert row['l2_norm']==pytest.approx(1)
    assert 'persist_directory' not in view.dispatch('overview',{})['collection']
    assert 'embedding' not in view.dispatch('vectors',{'offset':0,'limit':1})['items'][0]


def test_inactive_and_tampered_vector(runtime):
    runtime.chunks['chunk'].text='wrong'
    with pytest.raises(ValueError,match='source mismatch'):
        Inspector(runtime).dispatch('embedding',{'id':'chunk'})


def test_chunk_pagination(runtime):
    view=Inspector(runtime)
    assert view.dispatch('chunks',{'id':'appdoc','offset':0,'limit':1})['total']==1
    assert view.dispatch('chunks',{'id':'appdoc','offset':1,'limit':1})['items']==[]
    assert view.dispatch('chunk',{'id':'missing'}) is None
    assert view.dispatch('chunks',{'id':'unknown','offset':0,'limit':1}) is None


def test_empty_runtime():
    with ExitStack() as stack:
        runtime=Runtime('.',[],stack)
        assert runtime.dispatch('inspector_overview',{})['collection'] is None
        assert runtime.dispatch('inspector_vectors',{'offset':0,'limit':10})['total']==0
        result=runtime.dispatch('inspector_retrieve',{'question':'Who?','mode':'auto','top_k':8,'min_similarity':.25})
        assert result['answer']['llm_calls']==0 and result['answer_retrieval']==[]


class InspectionWorker(FakeWorker):
    def call(self,op,data):
        if op=='inspector_overview':return {'documents':self.initial['documents'],'stats':{},'collection':None,'warnings':[]}
        if op=='inspector_chunks':return {'items':[],'total':0,'next_offset':None,'offset':data['offset']}
        if op=='inspector_chunk':return None
        if op=='inspector_retrieve':return {'answer':{'llm_calls':0},'retrieval':None,'answer_retrieval':[],'diagnostics':[]}
        return super().call(op,data)


def test_revision_and_request_guards(tmp_path):
    with TestClient(app_for(tmp_path,InspectionWorker)) as c:
        prefix='/api/v1/inspector'
        assert c.get(prefix+'/overview').json()['workspace_revision']==0
        assert c.get(prefix+'/chunks/unknown?revision=0').status_code==404
        assert c.get(prefix+'/documents/unknown/chunks?revision=0&limit=21').status_code==422
        assert c.get(prefix+'/chunks/unknown?revision=99').status_code==409
        assert c.get(prefix+'/overview',headers={'Host':'evil.example'}).status_code==403
        assert c.post(prefix+'/retrieve',json={'question':'q','revision':0}).status_code==403
        assert c.post(prefix+'/retrieve',json={'question':'q','revision':0,'allow_generation':True},headers=HEAD).status_code==422
        assert c.post(prefix+'/retrieve',json={'question':'q','revision':0},headers=HEAD).json()['answer']['llm_calls']==0
        assert upload(c).status_code==201
        assert c.get(prefix+'/chunks/unknown?revision=0').status_code==409
        assert c.get(prefix+'/overview').json()['workspace_revision']==1


def test_empty_spawned_inspector(tmp_path):
    with TestClient(create_app(tmp_path,hosts=frozenset({'testserver'}),serve_frontend=False)) as c:
        prefix='/api/v1/inspector'
        overview=c.get(prefix+'/overview')
        assert overview.status_code==200,overview.text
        assert overview.json()['documents']==[]
        assert c.get(prefix+'/vectors?revision=0').json()['total']==0
        assert c.get(prefix+'/graph?revision=0').json()['nodes']==[]
        result=c.post(prefix+'/retrieve',json={'question':'Who?','revision':0},headers=HEAD)
        assert result.status_code==200,result.text
        assert result.json()['answer']['llm_calls']==0
        assert result.json()['pipeline_events']==[]


def test_page_provenance(runtime):
    runtime.documents[0].update(pages=2,sha256='fixture')
    runtime.inspector_entries={'appdoc':{'path':'not-opened-by-fake-loader'}}
    runtime.inspector_loader=NS(load=lambda _path:NS(content_hash='fixture',page_count=2,pages=[NS(page_number=1,text='Text remainder')]))
    view=Inspector(runtime)
    result=view.dispatch('pages',{'id':'appdoc','page':1,'offset':0,'limit':4})
    assert result['text']=='Text' and result['next_offset']==4 and result['characters']==14
    assert view.dispatch('pages',{'id':'appdoc','page':2,'offset':0,'limit':4})['empty']
    assert view.dispatch('pages',{'id':'appdoc','page':3,'offset':0,'limit':4}) is None
    runtime.chunks['chunk'].text='Other'
    with pytest.raises(ValueError,match='Page text differs'):
        view.dispatch('pages',{'id':'appdoc','page':1,'offset':0,'limit':4})
