"""Public SDK contract regression tests. Fake workers are not AI-quality tests.

The real PDF + HTTP parity tests are opt-in via RUN_LEANGRAPH_REAL_APP=1,
matching the existing Project 12 regression script.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event

import pytest
from fastapi.testclient import TestClient

import leangraph_ai as package
from leangraph_ai import LeanGraphAI, SDKConfig, DocumentInput, ModelSpec, SDKError
from leangraph_ai.sdk import (
    AnswerResult, Citation, DocumentResult, SDKValidationError, SDKWorkspaceInUseError,
    SDKClosedError, SDKConflictError, SDKRevisionConflictError, SDKNotFoundError,
    SDKResourceLimitError, SDKModelUnavailableError, SDKTimeoutError,
    SDKWorkerUnavailableError, SDKEvaluationUnavailableError, SDKOperationError,
)
from leangraph_ai.sdk import client as sdk_client
from leangraph_ai.runtime import resources
from leangraph_ai.runtime.session import RuntimeSession
from leangraph_ai.runtime.workspace import Workspace, MAX_FILE, MAX_DOCS, AppError
from leangraph_ai.runtime.worker import _empty_answer
from apps.backend.main import create_app
from test_project12_app import FakeWorker, PDF, PDF2, HEAD, app_for


def use_worker(monkeypatch, factory):
    monkeypatch.setattr(sdk_client, 'RuntimeSession', lambda root: RuntimeSession(root, workspace_factory=lambda path: Workspace(path, worker_factory=factory)))


@pytest.fixture
def engine(tmp_path, monkeypatch):
    use_worker(monkeypatch, FakeWorker)
    FakeWorker.fail = False
    FakeWorker.block = None
    with LeanGraphAI(tmp_path / 'workspace') as sdk:
        yield sdk
    FakeWorker.fail = False
    FakeWorker.block = None


def test_public_imports_lazy_no_server_or_models(tmp_path):
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = f'''import sys
sys.path.insert(0, {src!r})
import leangraph_ai as lg
assert 'leangraph_ai.sdk' not in sys.modules
assert 'leangraph_ai.runtime.worker' not in sys.modules
assert 'LeanGraphAI' in dir(lg)
from leangraph_ai import LeanGraphAI, SDKConfig, SDKError, ModelSpec, DocumentInput
from leangraph_ai.sdk import LeanGraphAI as Public
assert LeanGraphAI is Public
assert not any(n.startswith('apps.backend') for n in sys.modules)
assert all(n not in sys.modules for n in ('fastapi','torch','chromadb','sentence_transformers'))
assert not __import__('pathlib').Path('data').exists()
lg.main()
'''
    run = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    assert run.stdout.splitlines() == [f'LeanGraphAI v{package.__version__}', 'Less compute. Connected knowledge.']
    assert not list(tmp_path.iterdir())


def test_constructor_and_status_do_not_start_worker(engine):
    status = engine.status()
    assert status.to_dict() == {'workspace_revision':0,'document_count':0,'model_count':0,'worker_running':False,
                                'local_only':True,'generation_default':False,'history_default':False}
    assert engine.list_documents() == []
    assert engine.document_snapshot().to_dict() == {'revision':0,'documents':[]}
    assert engine.graph_stats().node_count == 0
    assert engine.models() == [] and engine.chat_history() == []
    assert not engine.status().worker_running


@pytest.mark.parametrize('root', ['', ' ', None, 42, b'workspace'])
def test_invalid_workspace(root):
    with pytest.raises(SDKValidationError):
        LeanGraphAI(root)


def test_unknown_nonempty_root_not_adopted(tmp_path):
    existing = tmp_path / 'existing'
    existing.mkdir()
    original = existing / 'keep.txt'
    original.write_text('keep')
    with pytest.raises(SDKValidationError):
        LeanGraphAI(existing)
    assert list(existing.iterdir()) == [original] and original.read_text() == 'keep'


def test_invalid_configuration_and_signature(tmp_path):
    with pytest.raises(SDKValidationError):
        LeanGraphAI(tmp_path / 'w', config={'default_mode':'graph'})
    with pytest.raises(SDKValidationError):
        LeanGraphAI(tmp_path / 'w', config=SDKConfig.model_construct(search_top_k=0))
    with pytest.raises(SDKValidationError):
        LeanGraphAI()
    assert not (tmp_path / 'w').exists()


@pytest.mark.parametrize('kwargs', [
    {'question':''}, {'question':' '}, {'question':'x'*1025}, {'question':42},
    {'question':'q','mode':'bad'}, {'question':'q','allow_generation':'true'},
    {'question':'q','allow_generation':1}, {'question':'q','save_history':0},
    {'question':'q','models':[]}, {'question':'q','secret':'do-not-echo'},
])
def test_invalid_ask_never_starts_worker(engine, kwargs):
    with pytest.raises(SDKValidationError) as exc:
        engine.ask(**kwargs)
    assert exc.value.code == 'invalid_input' and 'do-not-echo' not in str(exc.value)
    assert not engine.status().worker_running


def test_config_and_registered_models_generation_opt_in(tmp_path, monkeypatch):
    calls = []
    class CaptureWorker(FakeWorker):
        def call(self, op, data):
            if op == 'ask':
                calls.append(data)
            return super().call(op,data)
    use_worker(monkeypatch, CaptureWorker)
    with LeanGraphAI(tmp_path/'w', config=SDKConfig(default_mode='graph')) as sdk:
        reg = sdk.register_model(ModelSpec(name='local:small', role='fast', enabled=True, priority=7))
        assert reg.name == 'local:small' and not sdk.status().worker_running
        answer = sdk.ask(' q ')
        assert isinstance(answer, AnswerResult) and answer.mode == 'graph' and answer.question == 'q'
        assert answer.workspace_revision == 0 and answer.history_saved is None
        assert calls[0] == {'question':'q','mode':'graph','allow_generation':False,'models':[reg.to_dict()]}
        sdk.ask('q',mode='auto',allow_generation=True)
        assert calls[1]['allow_generation'] is True and calls[1]['models'] == [reg.to_dict()]
        assert sdk.chat_history() == []


def test_history_is_opt_in_and_clearable(engine):
    engine.ask('no history')
    assert engine.chat_history() == []
    answer = engine.ask('save', save_history=True)
    assert answer.history_saved is True
    history = engine.chat_history()
    assert len(history) == 1 and history[0].question == 'save' and history[0].trace is None
    assert engine.clear_history() is True and engine.chat_history() == []


def test_fake_http_ask_parity(tmp_path, monkeypatch):
    root = tmp_path/'w'
    use_worker(monkeypatch, FakeWorker)
    with LeanGraphAI(root) as sdk:
        direct = sdk.ask('  q  ', mode='hybrid').to_dict()
    with TestClient(app_for(root)) as http:
        response = http.post('/api/v1/ask',json={'question':'  q  ','mode':'hybrid'},headers=HEAD)
        assert response.status_code == 200
        assert direct == response.json()


def test_typed_answer_preserves_exact_evidence_and_additive_diagnostics(tmp_path, monkeypatch):
    text = 'Synthetic cited span.'
    citation = {'citation_id':'S1','document_id':'a'*64,'filename':'test.pdf','page_number':1,'document_version':1,
                'content_hash':'b'*64,'chunk_id':'c'*64,'start_char':10,'end_char':10+len(text)}
    class RichWorker(FakeWorker):
        def call(self,op,data):
            if op != 'ask':
                return super().call(op,data)
            return _empty_answer(data) | {'status':'answered','answer':text,'reason':'fixture','selected_route':'literal',
                    'citations':[citation],'evidence':[{'text':text,'citation':citation,'channels':('literal',),
                    'similarity':None,'supports_answer':True}], 'trace':{'events':[]},
                    'inference_events':('bounded_proof_answer',),'inference_events_dropped':0,'extra_diagnostic':{'x':1}}
    use_worker(monkeypatch, RichWorker)
    with LeanGraphAI(tmp_path/'w') as sdk:
        answer = sdk.ask('q')
        assert isinstance(answer.citations[0], Citation) and answer.citations[0].to_dict() == citation
        assert answer.evidence[0].supports_answer and answer.evidence[0].text == text
        assert answer.inference_events == ['bounded_proof_answer']
        data = answer.to_dict()
        assert data['extra_diagnostic'] == {'x':1} and data['evidence'][0]['channels'] == ['literal']
        assert json.loads(answer.model_dump_json(exclude_unset=True)) == data


def test_document_lifecycle_and_source_integrity(engine, tmp_path):
    path = tmp_path/'first.pdf'; path.write_bytes(PDF)
    added = engine.ingest(path)
    assert isinstance(added, DocumentResult) and added.revision == 1
    doc = added.documents[0]
    assert doc.sha256 == sha256(PDF).hexdigest() and doc.filename == 'first.pdf'
    assert engine.list_documents()[0] == doc and engine.document_snapshot() == added
    assert engine.read_source(doc.engine_document_id, doc.sha256) == PDF
    with pytest.raises(SDKConflictError):
        engine.add_document(PDF,filename='duplicate.pdf')
    updated = engine.replace_document(doc.id, PDF2, filename='first.pdf')
    newer = updated.documents[0]
    assert updated.revision == 2 and newer.id == doc.id and newer.version == 2
    with pytest.raises(SDKNotFoundError):
        engine.read_source(doc.engine_document_id, doc.sha256)
    assert engine.read_source(newer.engine_document_id, newer.sha256) == PDF2
    assert engine.rebuild().revision == 3
    removed = engine.remove_document(doc.id)
    assert removed.revision == 4 and not removed.documents
    with pytest.raises(SDKNotFoundError):
        engine.read_source(newer.engine_document_id, newer.sha256)


def test_atomic_batch_and_candidate_failure(engine):
    initial = engine.ingest_many([DocumentInput(PDF,'a.pdf'), DocumentInput(PDF2,'b.pdf')])
    assert initial.revision == 1 and len(initial.documents) == 2
    with pytest.raises(SDKConflictError):
        engine.add_documents([DocumentInput(b'%PDF-new','new.pdf'),DocumentInput(PDF,'copy.pdf')])
    assert engine.document_snapshot() == initial
    FakeWorker.fail = True
    try:
        with pytest.raises(SDKError):
            engine.add_document(b'%PDF-new', filename='new.pdf')
    finally:
        FakeWorker.fail = False
    assert engine.document_snapshot() == initial
    assert engine.status().workspace_revision == 1
    assert engine.ask('q').status == 'unresolved'  # old revision lazily rebuilt


@pytest.mark.parametrize('source,filename', [
    (b'not pdf','a.pdf'),(PDF,None),(PDF,'../a.pdf'),(PDF,'NUL.pdf'),(PDF,'a..b.pdf'),
    (PDF,'a.txt'),(PDF,'é.pdf'),(bytearray(PDF),'a.pdf'),(None,'a.pdf'),
])
def test_invalid_document_inputs(engine, source, filename):
    with pytest.raises(SDKValidationError):
        engine.add_document(source,filename=filename)
    assert not engine.status().worker_running and engine.status().workspace_revision == 0


def test_bounded_file_reads_and_batch_limits(engine,tmp_path,monkeypatch):
    large = tmp_path/'oversize.pdf'
    with large.open('wb') as file:
        file.write(b'%PDF-'); file.truncate(MAX_FILE+1)
    with pytest.raises(SDKResourceLimitError):
        engine.ingest(large)
    with pytest.raises(SDKResourceLimitError):
        engine.add_documents([DocumentInput(PDF,'x.pdf')]*(MAX_DOCS+1))
    monkeypatch.setattr(sdk_client,'MAX_FILE',len(PDF)+len(PDF2)-1)
    with pytest.raises(SDKResourceLimitError):
        engine.add_documents([DocumentInput(PDF,'a.pdf'),DocumentInput(PDF2,'b.pdf')])
    assert engine.document_snapshot().revision == 0 and not engine.status().worker_running


def test_missing_file_and_invalid_document_id(engine,tmp_path):
    with pytest.raises(SDKNotFoundError):
        engine.ingest(tmp_path/'missing.pdf')
    with pytest.raises(SDKValidationError):
        engine.remove_document('../private')
    with pytest.raises(SDKNotFoundError):
        engine.remove_document('a'*32)
    assert engine.document_snapshot().revision == 0


def test_revision_conflicts_prevent_worker_calls(engine):
    with pytest.raises(SDKRevisionConflictError):
        engine.search('q',revision=7)
    with pytest.raises(SDKRevisionConflictError):
        engine.graph(revision=7)
    with pytest.raises(SDKValidationError):
        engine.graph(revision=True)
    assert not engine.status().worker_running


@pytest.mark.parametrize('method,args,kwargs', [
    ('search',('q',),{'top_k':21}),('search',('q',),{'top_k':True}),
    ('search',('q',),{'min_similarity':float('nan')}),('search',('q',),{'mode':'bad'}),
    ('search',('q',),{'allow_generation':True}),('traverse',('a','b'),{'max_hops':7}),
    ('traverse',('a','b'),{'max_hops':False}),('traverse',('a','b'),{'direction':'bad'}),
    ('inspect_page',('a'*32,0),{}),('inspect_page',('a'*32,1),{'limit':32001}),
    ('inspect_chunks',('a'*32,),{'limit':21}),('inspect_vectors',(),{'offset':10001}),
    ('inspect_chunk',('x'*129,),{}),('graph_item',('unknown','a'),{}),
    ('register_model',('x',),{'enabled':'false'}),('register_model',('x',),{'priority':True}),
    ('register_model',('x',),{'provider':'cloud'}),('register_model',('x',),{'name':'other'}),
    ('remove_model',('bad name',),{}),('run_agent',('',),{}),('evaluate',('unknown',),{}),
    ('evaluation_report',('../secret',),{}),
])
def test_shared_validation_and_inspector_bounds(engine,method,args,kwargs):
    with pytest.raises(SDKValidationError):
        getattr(engine,method)(*args,**kwargs)
    assert not engine.status().worker_running


def test_models_registry_is_typed_and_does_not_start_worker(engine):
    first = engine.register_model('local:tiny',role='fast',enabled=False,priority=1)
    assert first.enabled is False and first.provider == 'ollama'
    second = engine.register_model(ModelSpec(name='local:tiny',role='fast',enabled=True,priority=3))
    assert engine.models() == [second] and second.priority == 3
    with pytest.raises(SDKValidationError):
        engine.register_model(ModelSpec.model_construct(name='invalid name'))
    with pytest.raises(SDKValidationError):
        engine.register_model(ModelSpec(name='local:tiny'),enabled=False)
    assert engine.remove_model('local:tiny') == [] and not engine.status().worker_running


def test_registry_limit(engine):
    for n in range(16):
        engine.register_model(f'model:{n}')
    with pytest.raises(SDKResourceLimitError):
        engine.register_model('extra')
    assert len(engine.models()) == 16


@pytest.mark.parametrize('name,arguments', [
    ('shell',{}),('calculate',{'left':float('inf')}),('calculate',{'left':float('nan')}),
    ('calculate',{'left':object()}),('calculate',{1:2}),('calculate',{'left':[1]}),
    ('calculate',{'left':10**16}),('calculate',{'left':None}),
])
def test_invalid_tool_inputs_before_ipc(engine,name,arguments):
    with pytest.raises(SDKValidationError):
        engine.execute_tool(name,arguments)
    assert not engine.status().worker_running


@pytest.mark.parametrize('raw', [
    '{"name":"calculate","name":"shell","arguments":{}}',
    '{"name":"calculate","arguments":{"left":1,"left":2}}',
    '{"name":"calculate","arguments":{"left":1e999}}',
    '{"name":"calculate","arguments":{"left":NaN}}',
    '{"name":"calculate","arguments":{},"extra":1}', 'null','{broken',
])
def test_raw_tool_rejects_invalid_or_ambiguous_json(engine,raw):
    with pytest.raises(SDKValidationError):
        engine.execute_tool_json(raw)
    assert not engine.status().worker_running


def test_tool_budget(engine):
    with pytest.raises(SDKResourceLimitError):
        engine.execute_tool('calculate',{'operation':'x'*8193})
    assert not engine.status().worker_running


@pytest.mark.parametrize('message,status,error', [
    ('private/path (ModelNotFoundError)',422,SDKModelUnavailableError),
    ('private/path (EmbeddingError)',422,SDKModelUnavailableError),
    ('private/path (ResourceLimitError)',422,SDKResourceLimitError),
    ('private/path (EvaluationResourcesError)',422,SDKEvaluationUnavailableError),
    ('private/path',504,SDKTimeoutError),('private/path',503,SDKWorkerUnavailableError),
    ('private/path',404,SDKNotFoundError),('private/path',409,SDKConflictError),
    ('private/path',500,SDKOperationError),
])
def test_public_error_mapping_is_sanitized(tmp_path,monkeypatch,message,status,error):
    class ErrorWorker(FakeWorker):
        def call(self,op,data):
            raise AppError(message,status)
    use_worker(monkeypatch,ErrorWorker)
    with LeanGraphAI(tmp_path/'w') as sdk:
        with pytest.raises(error) as exc:
            sdk.ask('secret question')
        assert isinstance(exc.value,SDKError) and 'private/path' not in str(exc.value) and 'secret question' not in str(exc.value)


def test_malformed_worker_output_fails_closed(tmp_path,monkeypatch):
    class InvalidWorker(FakeWorker):
        def call(self,op,data):
            return {'answer':'private invalid data'}
    use_worker(monkeypatch,InvalidWorker)
    with LeanGraphAI(tmp_path/'w') as sdk:
        with pytest.raises(SDKOperationError) as exc:
            sdk.ask('q')
        assert 'private invalid data' not in str(exc.value)


def test_public_lock_and_close_against_http(tmp_path,monkeypatch):
    root = tmp_path/'w'
    use_worker(monkeypatch,FakeWorker)
    with TestClient(app_for(root)):
        with pytest.raises(SDKWorkspaceInUseError):
            LeanGraphAI(root)
    sdk = LeanGraphAI(root)
    try:
        with pytest.raises(SDKWorkspaceInUseError):
            LeanGraphAI(root)
        from leangraph_ai.runtime.errors import WorkspaceBusyError
        with pytest.raises(WorkspaceBusyError):
            with TestClient(app_for(root)):
                pass
    finally:
        sdk.close()
    sdk.close()
    with pytest.raises(SDKClosedError):
        sdk.status()
    with LeanGraphAI(root) as reopened:
        assert reopened.status().workspace_revision == 0


def test_close_on_user_exception(tmp_path,monkeypatch):
    use_worker(monkeypatch,FakeWorker)
    root = tmp_path/'w'
    with pytest.raises(ValueError,match='user exception'):
        with LeanGraphAI(root) as sdk:
            sdk.ask('q')
            raise ValueError('user exception')
    with LeanGraphAI(root):
        pass


def test_mixed_operations_are_serialized(tmp_path,monkeypatch):
    entered,release,mutation_entered = Event(),Event(),Event()
    class BlockingWorker(FakeWorker):
        def __init__(self,scratch,entries,**kwargs):
            if entries:
                mutation_entered.set()
            super().__init__(scratch,entries,**kwargs)
        def call(self,op,data):
            if op=='ask':
                entered.set()
                assert release.wait(10)
            return super().call(op,data)
    use_worker(monkeypatch,BlockingWorker)
    with LeanGraphAI(tmp_path/'w') as sdk, ThreadPoolExecutor(max_workers=2) as pool:
        ask = pool.submit(sdk.ask,'q')
        assert entered.wait(5)
        mutation = pool.submit(sdk.ingest,PDF,filename='a.pdf')
        try:
            assert not mutation_entered.wait(.2) and not mutation.done()
        finally:
            release.set()
        assert ask.result(timeout=5).workspace_revision == 0
        assert mutation.result(timeout=5).revision == 1


def test_failed_close_retains_owner(tmp_path,monkeypatch):
    class StopFailure(FakeWorker):
        fail_stop = True
        def close(self):
            if type(self).fail_stop:
                raise RuntimeError('private shutdown error')
            super().close()
    use_worker(monkeypatch,StopFailure)
    root = tmp_path/'w'; sdk = LeanGraphAI(root)
    sdk.ask('q')
    try:
        with pytest.raises(SDKOperationError):
            sdk.close()
        with pytest.raises(SDKClosedError):
            sdk.ask('q')
        with pytest.raises(SDKWorkspaceInUseError):
            LeanGraphAI(root)
    finally:
        StopFailure.fail_stop = False
        sdk.close()
    with LeanGraphAI(root):
        pass


def test_evaluation_missing_resources_no_worker(engine,monkeypatch,tmp_path):
    monkeypatch.setattr(resources,'PROJECT',tmp_path/'no-repo')
    with pytest.raises(SDKEvaluationUnavailableError):
        engine.evaluate('transfer')
    assert engine.evaluation_runs() == [] and not engine.status().worker_running
    with pytest.raises(SDKNotFoundError):
        engine.evaluation_report('a'*32)


def test_failed_evaluator_cleanup_retains_handle_and_owner(tmp_path,monkeypatch):
    """A dedicated evaluator can never be reused as a corpus worker."""
    class EvalStopFailure(FakeWorker):
        fail_stop = True
        def __init__(self,scratch,entries,**kwargs):
            self.evaluation = kwargs.get('evaluation') is not None
            super().__init__(scratch,entries,**kwargs)
        def close(self):
            if self.evaluation and type(self).fail_stop:
                raise RuntimeError('private evaluator shutdown')
            super().close()
        def call(self,op,data):
            assert not self.evaluation
            return super().call(op,data)
    use_worker(monkeypatch,EvalStopFailure)
    monkeypatch.setattr(resources,'require_evaluation_root',lambda root:root)
    root = tmp_path/'w'; sdk = LeanGraphAI(root)
    try:
        with pytest.raises(SDKOperationError):
            sdk.evaluate()
        assert sdk._session._workspace._evaluation_worker is not None
        with pytest.raises(SDKOperationError):
            sdk.ask('q')
        with pytest.raises(SDKOperationError):
            sdk.close()
        with pytest.raises(SDKWorkspaceInUseError):
            LeanGraphAI(root)
    finally:
        EvalStopFailure.fail_stop = False
        sdk.close()
    with LeanGraphAI(root) as reopened:
        assert reopened.ask('q').status == 'unresolved'


def test_real_spawn_empty_workspace_tools_agents_and_inspector(tmp_path):
    """Real child, no models or vector indexing in empty workspace."""
    root = tmp_path/'w'
    with LeanGraphAI(root) as sdk:
        assert not sdk.status().worker_running
        answer = sdk.ask('q')
        assert answer.status == 'unresolved' and answer.llm_calls == 0 and answer.workspace_revision == 0
        assert sdk.status().worker_running
        search = sdk.search('q',mode='vector')
        assert search.retrieval is None and search.answer.mode == 'vector' and search.workspace_revision == 0
        assert sdk.graph().nodes == [] and sdk.graph().edges == []
        assert sdk.traverse('a','b').complete is True
        assert sdk.inspect_overview().collection is None
        assert sdk.inspect_vectors(limit=1).total == 0
        with pytest.raises(SDKNotFoundError):
            sdk.inspect_chunk('missing')
        assert [t.function.name for t in sdk.tools()] == ['calculate']
        tool = sdk.execute_tool('calculate',{'operation':'multiply','left':6,'right':7})
        assert tool.status == 'ok' and tool.output == {'value':42}
        raw = sdk.execute_tool_json('{"name":"calculate","arguments":{"operation":"add","left":2,"right":3}}')
        assert raw.output == {'value':5}
        agent = sdk.run_agent('Multiply 6 by 7 then multiply previous result by 2')
        assert agent.status == 'completed' and list(agent.outputs.values())[-1]['value'] == 84
        assert agent.planning_calls == agent.planning_tokens == 0
        assert sdk.run_agent('Delete files').status == 'unsupported'
        assert sdk.chat_history() == []
    assert not list((root/'scratch').glob('worker-*'))


def test_sdk_package_only_spawn_outside_checkout(tmp_path):
    isolated = tmp_path/'site'
    source = Path(__file__).resolve().parents[1]/'src'/'leangraph_ai'
    shutil.copytree(source,isolated/'leangraph_ai',ignore=shutil.ignore_patterns('__pycache__'))
    script = tmp_path/'probe.py'
    script.write_text(f'''import sys
sys.path.insert(0,{str(isolated)!r})
from pathlib import Path
from leangraph_ai import LeanGraphAI
from leangraph_ai.sdk import SDKEvaluationUnavailableError
if __name__ == '__main__':
    import leangraph_ai
    assert Path(leangraph_ai.__file__).is_relative_to(Path({str(isolated)!r}))
    with LeanGraphAI({str(tmp_path/'workspace')!r}) as sdk:
        assert sdk.ask('q').status == 'unresolved'
        assert sdk.search('q').retrieval is None
        assert sdk.execute_tool('calculate',{{'operation':'add','left':1,'right':2}}).output == {{'value':3}}
        try:
            sdk.evaluate()
        except SDKEvaluationUnavailableError:
            pass
        else:
            raise AssertionError('Unexpected evaluation access')
    assert not any(n.startswith('apps.backend') for n in sys.modules)
    print('SDK package-only spawn passed')
''',encoding='utf-8')
    run = subprocess.run([sys.executable,'-I',str(script)],cwd=tmp_path,capture_output=True,text=True,timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == 'SDK package-only spawn passed'


def test_graph_projection_and_details_use_actual_graph_serialization(tmp_path,monkeypatch):
    # Actual SQLite graph, synthetic source spans, no vector/model work.
    from contextlib import ExitStack
    from dataclasses import asdict
    from runpy import run_path
    from leangraph_ai.graph import SQLiteGraphStore
    from leangraph_ai.runtime.worker import Runtime
    demo = run_path(str(Path(__file__).resolve().parents[1]/'examples'/'28_graph_traversal.py'))
    with ExitStack() as stack:
        graph = stack.enter_context(SQLiteGraphStore(tmp_path/'graph.sqlite3'))
        demo['build_demo'](graph)
        runtime = Runtime(tmp_path,[],stack)
        runtime.graph = graph
        runtime.stats = asdict(graph.stats()) | {'chunk_count':1}
        class GraphWorker(FakeWorker):
            def call(self,op,data):
                if op in ('graph','graph_item','traverse'):
                    return runtime.dispatch(op,data)
                return super().call(op,data)
        use_worker(monkeypatch,GraphWorker)
        with LeanGraphAI(tmp_path/'w') as sdk:
            projected = sdk.graph()
            assert len(projected.nodes)==5 and len(projected.edges)==4
            assert all(n.evidence is None for n in projected.nodes)
            assert all(e.evidence is None for e in projected.edges)
            assert projected.to_dict() == runtime.graph_data() | {'workspace_revision':0}
            node = sdk.graph_item('node',projected.nodes[0].entity_id)
            edge = sdk.graph_item('edge',projected.edges[0].edge_id)
            assert node.evidence and edge.evidence
            assert node.to_dict()['workspace_revision']==0


def test_installed_models_typed_without_registry_mutation(tmp_path,monkeypatch):
    row = {'name':'local:small','provider':'ollama','size_bytes':1024,'digest':'digest',
           'parameter_size':'1B','quantization_level':'Q4','family':'fixture'}
    class InventoryWorker(FakeWorker):
        def call(self,op,data):
            if op=='models_installed':
                return [row]
            return super().call(op,data)
    use_worker(monkeypatch,InventoryWorker)
    with LeanGraphAI(tmp_path/'w') as sdk:
        found = sdk.installed_models()
        assert found[0].size_bytes==1024 and found[0].to_dict()==row
        assert sdk.models()==[]


def test_evaluation_result_and_normal_worker_restart(tmp_path,monkeypatch):
    report = {'schema_version':1,'run_id':'a'*32,'dataset_id':'fixture','dataset_fingerprint':'fixture',
              'profile':'deterministic','split':'test','rounds':1,'k':5,'summary':{},'comparison':None,'rows':[]}
    calls=[]
    class EvaluationWorker(FakeWorker):
        def __init__(self,scratch,entries,**kwargs):
            self.evaluation=kwargs.get('evaluation') is not None
            super().__init__(scratch,entries,**kwargs)
            if self.evaluation:
                self.initial=report
            calls.append('eval_start' if self.evaluation else 'normal_start')
        def close(self):
            calls.append('eval_close' if self.evaluation else 'normal_close')
            super().close()
    use_worker(monkeypatch,EvaluationWorker)
    monkeypatch.setattr(resources,'require_evaluation_root',lambda root:root)
    with LeanGraphAI(tmp_path/'w') as sdk:
        sdk.ask('q')
        assert sdk.evaluate().to_dict()==report
        assert not sdk.status().worker_running
        assert sdk.ask('q').status=='unresolved'
        assert calls==['normal_start','normal_close','eval_start','eval_close','normal_start']


REAL = pytest.mark.skipif(os.environ.get('RUN_LEANGRAPH_REAL_APP')!='1',reason='Opt-in real cached MiniLM and current SQLite integration')
FIXTURES = Path(__file__).resolve().parents[1]/'datasets'/'project11'/'transfer_pdfs'


@REAL
def test_real_sdk_iris_lifecycle_and_http_parity(tmp_path):
    """Real source fixtures; only run on a machine with cached pinned models."""
    root = tmp_path/'w'
    paths = sorted(FIXTURES.glob('*.pdf'))
    assert len(paths)==3
    question = 'Who is the project owner?'
    with LeanGraphAI(root) as sdk:
        indexed = sdk.ingest_many(paths)
        assert indexed.revision==1 and len(indexed.documents)==3
        answer = sdk.ask(question)
        assert answer.status=='answered' and answer.answer.casefold()=='nora hale'
        assert answer.llm_calls==answer.tokens==0 and answer.citations
        for cite in answer.citations:
            assert sdk.read_source(cite.document_id,cite.content_hash)==(FIXTURES/cite.filename).read_bytes()
        graph = sdk.graph(revision=1)
        assert graph.nodes and sdk.graph_stats().node_count>0
        node = sdk.graph_item('node',graph.nodes[0].entity_id,revision=1)
        assert node.entity_id==graph.nodes[0].entity_id
        overview = sdk.inspect_overview(revision=1)
        assert overview.collection['embedding_dimensions']==384
        doc = overview.documents[0]
        chunk = sdk.inspect_chunks(doc.id,revision=1,limit=1).items[0]
        detail = sdk.inspect_chunk(chunk['id'],revision=1)
        page = sdk.inspect_page(doc.id,detail.page_number,revision=1,limit=32000)
        assert page.text[detail.start_char:detail.end_char]==detail.text
        vector = sdk.inspect_embedding(chunk['id'],revision=1)
        assert len(vector.embedding)==384 and vector.float32_bytes==1536
        assert 'embedding' not in sdk.inspect_vectors(revision=1,limit=1).items[0]
        inspected = sdk.search(question,mode='vector',revision=1)
        assert inspected.retrieval is not None and inspected.answer.llm_calls==0
        assert inspected.retrieval.evidence and inspected.answer_retrieval
        agent = sdk.run_agent('How many indexed documents? then multiply previous result by 7')
        assert agent.status=='completed' and agent.outputs['step_2']=={'value':21}
        assert sdk.chat_history()==[]
    # Sequential owners of the exact same manifest, not two concurrent engines.
    with TestClient(create_app(root,hosts=frozenset({'testserver'}),serve_frontend=False)) as http:
        response = http.post('/api/v1/ask',json={'question':question,'mode':'auto'},headers=HEAD)
        assert response.status_code==200,response.text
        actual = response.json()
        direct = answer.to_dict()
        for key in ('question','mode','status','answer','reason','citations','evidence','paths','workspace_revision','llm_calls','tokens','selected_route'):
            assert actual[key]==direct[key],key
        assert http.get('/api/v1/documents').json()==indexed.to_dict()
    with LeanGraphAI(root) as sdk:
        removed = sdk.remove_document(indexed.documents[0].id)
        assert removed.revision==2 and len(removed.documents)==2
        with pytest.raises(SDKRevisionConflictError):
            sdk.search(question,revision=1)
        old = indexed.documents[0]
        with pytest.raises(SDKNotFoundError):
            sdk.read_source(old.engine_document_id,old.sha256)
    assert not list((root/'scratch').glob('worker-*'))


@REAL
def test_real_sdk_transfer_evaluation(tmp_path):
    root = tmp_path/'w'
    with LeanGraphAI(root) as sdk:
        result = sdk.evaluate('transfer')
        assert result.dataset_id=='iris_transfer'
        assert set(result.summary)=={'auto','vector','graph','hybrid'}
        assert all(row['outcomes'].get('execution_error',0)==0 for row in result.summary.values())
        assert result.run_id in sdk.evaluation_runs()
        assert sdk.evaluation_report(result.run_id).run_id==result.run_id
        assert sdk.ask('empty').status=='unresolved'
    assert not list((root/'scratch').glob('worker-*'))
