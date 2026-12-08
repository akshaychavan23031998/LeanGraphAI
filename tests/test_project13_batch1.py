"""Project 13 foundation: real local locking/IPC, fake AI where noted."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys
from threading import Event

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apps.backend import main, workspace as legacy_workspace, worker as legacy_worker
from apps.backend import inspector as legacy_inspector, inspector_benchmark as legacy_benchmark
from leangraph_ai.runtime import contracts, worker, workspace, inspector, inspector_benchmark
from leangraph_ai.runtime.errors import AppError, SessionClosedError, WorkspaceBusyError, EvaluationResourcesError
from leangraph_ai.runtime.resources import PROJECT, require_evaluation_root
from leangraph_ai.runtime.session import RuntimeSession
from test_project12_app import FakeWorker, PDF, PDF2, HEAD, app_for


def fake_session(root, factory=FakeWorker):
    return RuntimeSession(root, workspace_factory=lambda path: workspace.Workspace(path, worker_factory=factory))


def test_alias_module_identity(monkeypatch):
    assert legacy_workspace is workspace
    assert legacy_worker is worker
    assert legacy_inspector is inspector
    assert legacy_benchmark is inspector_benchmark
    assert legacy_workspace.AppError is AppError
    monkeypatch.setattr(legacy_worker, 'NAMESPACE', 'alias-test')
    assert worker.NAMESPACE == 'alias-test'
    assert worker.worker_main.__module__ == 'leangraph_ai.runtime.worker'
    assert workspace.worker_main is worker.worker_main


def test_shared_http_contract_identity():
    for name in ('Input', 'Question', 'Compare', 'InspectQuery', 'ToolInput', 'RawToolInput',
                 'AgentInput', 'ModelInput', 'Traverse', 'EvalInput'):
        assert getattr(main, name) is getattr(contracts, name)


@pytest.mark.parametrize('payload', [None, {}, {'question': ''}, {'question': ' '},
    {'question': 'x'*1025}, {'question': 'q', 'mode': 'bad'},
    {'question': 'q', 'allow_generation': 'true'}, {'question': 'q', 'allow_generation': 1},
    {'question': 'q', 'save_history': 0}, {'question': 'q', 'models': []},
    {'question': 'q', 'secret': 'do-not-echo'}, {'question': ['q']}])
def test_invalid_session_request(tmp_path, payload):
    with fake_session(tmp_path) as session:
        with pytest.raises(AppError) as err:
            session.ask(payload)
        assert err.value.status == 422 and str(err.value) == 'Invalid request.'
        assert session._workspace.worker is None


def test_model_construct_cannot_bypass_validation(tmp_path):
    with fake_session(tmp_path) as session:
        with pytest.raises(AppError, match='Invalid request'):
            session.ask(contracts.Question.model_construct(question='', allow_generation=True))
        assert session._workspace.worker is None


@pytest.mark.parametrize('contract, payload', [
    (contracts.ModelInput, {'name':'x', 'enabled':'true'}),
    (contracts.ModelInput, {'name':'x', 'priority':True}),
    (contracts.ModelInput, {'name':'x', 'provider':'cloud'}),
    (contracts.InspectQuery, {'question':'q','revision':True}),
    (contracts.InspectQuery, {'question':'q','revision':0,'min_similarity':float('nan')}),
    (contracts.Traverse, {'start_id':'a','target_id':'b','max_hops':7}),
    (contracts.ToolInput, {'name':'shell'}),
    (contracts.EvalInput, {'suite':'unknown'}),
])
def test_shared_contract_limits(contract, payload):
    with pytest.raises(ValidationError):
        contract.model_validate(payload)


def test_default_contracts():
    assert contracts.Question(question=' q ').model_dump() == {
        'question':'q','mode':'auto','allow_generation':False,'save_history':False}


def test_lightweight_import_and_cli(tmp_path):
    # Fresh interpreter launched outside the repository working directory.
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = f'''import sys
sys.path.insert(0, {src!r})
import leangraph_ai
assert 'leangraph_ai.runtime.worker' not in sys.modules
import leangraph_ai.runtime.session
assert 'apps.backend.main' not in sys.modules
assert 'fastapi' not in sys.modules
assert 'chromadb' not in sys.modules
assert 'torch' not in sys.modules
assert 'sentence_transformers' not in sys.modules
leangraph_ai.main()
'''
    run = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stderr
    import leangraph_ai
    assert run.stdout.splitlines() == [f'LeanGraphAI v{leangraph_ai.__version__}', 'Less compute. Connected knowledge.']


def test_workspace_path_required():
    with pytest.raises(AppError):
        RuntimeSession('')
    with pytest.raises(AppError):
        RuntimeSession(None)


def test_exclusive_lock_and_idempotent_close(tmp_path):
    session = fake_session(tmp_path)
    with pytest.raises(WorkspaceBusyError):
        fake_session(tmp_path)
    assert session.state() == (0, [], [])
    session.close()
    session.close()
    with pytest.raises(SessionClosedError):
        session.state()
    with fake_session(tmp_path) as reopened:
        assert reopened.state() == (0, [], [])


def test_http_and_session_exclusive_ownership(tmp_path):
    with TestClient(app_for(tmp_path)) as client:
        assert client.get('/api/v1/health').status_code == 200
        with pytest.raises(WorkspaceBusyError):
            fake_session(tmp_path)
    with fake_session(tmp_path):
        with pytest.raises(WorkspaceBusyError):
            with TestClient(app_for(tmp_path)):
                pass


def test_workspace_constructor_failure_releases_lock(tmp_path):
    (tmp_path / 'uploads').write_text('blocked')
    with pytest.raises(OSError):
        fake_session(tmp_path)
    (tmp_path / 'uploads').unlink()
    with fake_session(tmp_path) as session:
        assert session.state() == (0, [], [])


def test_context_manager_closes_on_exception(tmp_path):
    with pytest.raises(ValueError, match='synthetic'):
        with fake_session(tmp_path):
            raise ValueError('synthetic')
    with fake_session(tmp_path):
        pass


def test_reentrant_operation_and_close_are_rejected(tmp_path):
    with fake_session(tmp_path) as session:
        with session.operation():
            with pytest.raises(AppError, match='Reentrant'):
                session.state()
            with pytest.raises(AppError, match='active operation'):
                session.close()
        assert session.state() == (0, [], [])


def test_close_failure_keeps_workspace_owned(tmp_path):
    class StopFailure(FakeWorker):
        fail_stop = True
        def close(self):
            if self.fail_stop:
                raise RuntimeError('synthetic stop failure')
            super().close()
    session = fake_session(tmp_path, StopFailure)
    session.ask({'question':'q'})
    try:
        with pytest.raises(RuntimeError, match='synthetic stop'):
            session.close()
        with pytest.raises(SessionClosedError):
            session.state()
        with pytest.raises(WorkspaceBusyError):
            fake_session(tmp_path)
    finally:
        session._workspace.worker.fail_stop = False
        session.close()
    with fake_session(tmp_path):
        pass


def test_concurrent_queries_serialized(tmp_path):
    entered, release, second_started, second_entered = Event(), Event(), Event(), Event()
    class BlockingWorker(FakeWorker):
        def call(self, op, data):
            if op == 'ask' and data['question'] == 'first':
                entered.set()
                assert release.wait(5)
            if op == 'ask' and data['question'] == 'second':
                second_entered.set()
            return super().call(op, data)
    with fake_session(tmp_path, BlockingWorker) as session, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(session.ask, {'question':'first'})
        assert entered.wait(5)
        def second():
            second_started.set()
            return session.ask({'question':'second'})
        other = pool.submit(second)
        try:
            assert second_started.wait(5)
            assert not second_entered.wait(.15)
        finally:
            release.set()
        assert first.result(timeout=5)['question'] == 'first'
        assert other.result(timeout=5)['question'] == 'second'
        assert second_entered.is_set()


def test_close_waits_for_active_operation(tmp_path):
    entered, release, closing, closed = Event(), Event(), Event(), Event()
    session = fake_session(tmp_path)
    def hold():
        with session.operation():
            entered.set()
            assert release.wait(5)
    def close():
        closing.set()
        session.close()
        closed.set()
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(hold)
        assert entered.wait(5)
        other = pool.submit(close)
        try:
            assert closing.wait(5)
            assert not closed.wait(.15)
        finally:
            release.set()
        first.result(timeout=5)
        other.result(timeout=5)
    assert closed.is_set()
    with pytest.raises(SessionClosedError):
        session.state()


def test_shared_ask_http_result_parity_and_history(tmp_path):
    root = tmp_path / 'workspace'
    question = {'question':'  q  ', 'mode':'graph'}
    with fake_session(root) as session:
        direct = session.ask(question)
        assert direct['mode'] == 'graph' and direct['workspace_revision'] == 0
        assert direct['status'] == 'unresolved' and direct['llm_calls'] == 0
        assert session._workspace.chat_history() == []
    with TestClient(app_for(root)) as client:
        response = client.post('/api/v1/ask', json=question, headers=HEAD)
        assert response.status_code == 200
        assert response.json() == direct
        assert client.get('/api/v1/history').json() == {'messages': []}
        assert len(client.get('/api/v1/observability').json()['events']) == 1
    with fake_session(root) as session:
        saved = session.ask(question | {'save_history':True})
        assert saved['history_saved'] is True
        assert len(session._workspace.chat_history()) == 1


def test_generation_flag_and_registered_models_forwarded(tmp_path):
    calls = []
    class RecordingWorker(FakeWorker):
        def call(self, op, data):
            calls.append((op, data))
            return super().call(op, data)
    with fake_session(tmp_path, RecordingWorker) as session:
        row = contracts.ModelInput(name='qwen2.5-coder:1.5b').model_dump()
        with session.operation() as ws:
            ws.models(row=row)
        session.ask({'question':'q'})
        session.ask({'question':'q','allow_generation':True})
        assert calls == [('ask',{'question':'q','mode':'auto','allow_generation':False,'models':[row]}),
                         ('ask',{'question':'q','mode':'auto','allow_generation':True,'models':[row]})]


def test_failed_candidate_preserves_revision_under_session(tmp_path):
    class CandidateWorker(FakeWorker):
        fail = False
    with fake_session(tmp_path, CandidateWorker) as session:
        with session.operation() as ws:
            published = ws.upload('a.pdf', PDF)
        CandidateWorker.fail = True
        with session.operation() as ws:
            with pytest.raises(AppError):
                ws.upload('a.pdf', PDF2, published['documents'][0]['id'])
        assert session.state()[:2] == (published['revision'], published['documents'])
        CandidateWorker.fail = False
        assert session.ask({'question':'q'})['workspace_revision'] == 1


def test_real_spawn_empty_workspace(tmp_path):
    # Real OS process, pipe and lock, no PDFs or models, works under Windows spawn.
    with RuntimeSession(tmp_path) as session:
        response = session.ask({'question':'Who owns the project?'})
        assert response['status'] == 'unresolved'
        assert response['llm_calls'] == 0
        assert response['workspace_revision'] == 0
        assert session._workspace.worker.alive
        assert session._workspace.worker.process.pid is not None
        assert session._workspace.call('inspector_overview')['documents'] == []
    assert not list((tmp_path/'scratch').glob('worker-*'))
    with RuntimeSession(tmp_path) as reopened:
        assert reopened.state() == (0, [], [])


def test_evaluation_path_is_repository_root_and_missing_is_explicit(tmp_path):
    assert PROJECT == Path(__file__).resolve().parents[1]
    assert worker.PROJECT == PROJECT
    assert inspector_benchmark.DATASETS == PROJECT / 'datasets' / 'project11'
    with pytest.raises(EvaluationResourcesError, match='unavailable'):
        require_evaluation_root(tmp_path)
    (tmp_path/'pyproject.toml').touch()
    (tmp_path/'examples').mkdir()
    (tmp_path/'examples'/'35_evaluation.py').touch()
    (tmp_path/'datasets'/'project11').mkdir(parents=True)
    assert require_evaluation_root(tmp_path) == tmp_path


def test_worker_start_failure_cleans_scratch(tmp_path):
    # Invalid entry deliberately fails before any heavy provider is initialized.
    with pytest.raises(AppError) as failure:
        workspace.Worker(tmp_path, [{}], timeout=30)
    assert failure.value.status == 422
    assert not list(tmp_path.glob('worker-*'))


def test_dead_worker_recovers_with_real_spawn(tmp_path):
    with RuntimeSession(tmp_path) as session:
        assert session.ask({'question':'q'})['llm_calls'] == 0
        old = session._workspace.worker
        old.process.terminate()
        old.process.join(10)
        assert not old.alive
        assert session.ask({'question':'q'})['workspace_revision'] == 0
        assert session._workspace.worker is not old
        assert session._workspace.worker.alive
        assert not old.scratch.exists()
    assert not list((tmp_path/'scratch').glob('worker-*'))


def test_cross_process_workspace_lock(tmp_path):
    src = str(Path(__file__).resolve().parents[1] / 'src')
    code = f'''import sys
sys.path.insert(0, {src!r})
from leangraph_ai.runtime.session import RuntimeSession
from leangraph_ai.runtime.errors import WorkspaceBusyError
try:
    with RuntimeSession({str(tmp_path)!r}):
        pass
except WorkspaceBusyError:
    sys.exit(9)
'''
    with RuntimeSession(tmp_path):
        blocked = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
                                 capture_output=True, text=True, timeout=30)
        assert blocked.returncode == 9, blocked.stderr
    opened = subprocess.run([sys.executable, '-I', '-c', code], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert opened.returncode == 0, opened.stderr


def test_package_only_spawn_outside_checkout(tmp_path):
    # A source-only package copy, not a wheel build. No apps/ or examples/ needed.
    import shutil
    package = Path(__file__).resolve().parents[1] / 'src' / 'leangraph_ai'
    isolated = tmp_path / 'site'
    shutil.copytree(package, isolated/'leangraph_ai', ignore=shutil.ignore_patterns('__pycache__'))
    script = tmp_path/'probe.py'
    script.write_text(f'''import sys
sys.path.insert(0, {str(isolated)!r})
from pathlib import Path
from leangraph_ai.runtime.session import RuntimeSession
from leangraph_ai.runtime.errors import EvaluationResourcesError
from leangraph_ai.runtime.resources import require_evaluation_root
if __name__ == '__main__':
    import leangraph_ai
    assert Path(leangraph_ai.__file__).is_relative_to(Path({str(isolated)!r}))
    assert not any(n.startswith('apps.backend') for n in sys.modules)
    with RuntimeSession({str(tmp_path/'workspace')!r}) as session:
        assert session.ask({{'question':'q'}})['status'] == 'unresolved'
        assert session._workspace.call('inspector_overview')['documents'] == []
    try:
        require_evaluation_root()
    except EvaluationResourcesError:
        pass
    else:
        raise AssertionError('Unexpected repository resource access')
    print('package-only spawn passed')
''', encoding='utf-8')
    run = subprocess.run([sys.executable, '-I', str(script)], cwd=tmp_path,
                         capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    assert run.stdout.strip() == 'package-only spawn passed'
