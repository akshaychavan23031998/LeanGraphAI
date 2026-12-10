"""CLI transport/contract tests plus spawned runtime and opt-in real PDF parity.

Fake SDK dispatch tests prove argument mapping, not intelligence quality.
Subprocesses exercise the real SDK with the installed Python environment.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from leangraph_ai import LeanGraphAI, __version__
from leangraph_ai.cli import commands as cli
from leangraph_ai.cli.output import human, json_line, plain, safe
from leangraph_ai.sdk import (
    SDKValidationError, SDKWorkspaceInUseError, SDKClosedError, SDKConflictError,
    SDKRevisionConflictError, SDKNotFoundError, SDKResourceLimitError,
    SDKModelUnavailableError, SDKTimeoutError, SDKWorkerUnavailableError,
    SDKEvaluationUnavailableError, SDKOperationError,
)

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / 'datasets' / 'project11' / 'transfer_pdfs'
REAL = pytest.mark.skipif(os.environ.get('RUN_LEANGRAPH_REAL_APP') != '1',
                         reason='Opt-in real cached MiniLM and current SQLite integration')


def environment():
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'src') + os.pathsep + env.get('PYTHONPATH','')
    return env


def invoke(*args, cwd=None, timeout=120, console=False):
    # On the target Windows checkout, exercise the actual generated entry point.
    exe = Path(sys.executable).parent / ('leangraph-ai.exe' if os.name=='nt' else 'leangraph-ai')
    if console and exe.is_file():
        command = [str(exe)]
    else:
        command = [sys.executable,'-m','leangraph_ai.cli']
    return subprocess.run([*command,*map(str,args)],cwd=cwd,env=environment(),
                          capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)


def result(run, code=0):
    assert run.returncode == code, (run.stdout,run.stderr)
    assert len(run.stdout.splitlines()) == 1, run.stdout
    data = json.loads(run.stdout)
    assert data['ok'] is (code==0)
    return data['result']


def failure(run, code, error):
    assert run.returncode==code,(run.stdout,run.stderr)
    assert run.stdout==''
    body = json.loads(run.stderr.splitlines()[-1])
    assert body['ok'] is False and body['error']['code']==error
    return body


# Exact public SDK methods, not private worker or HTTP calls.
@pytest.mark.parametrize(('args','method','pos','kw'), [
    (['init'],'status',(),{}), (['status'],'status',(),{}),
    (['ingest','one.pdf','two.pdf'],'ingest_many',([Path('one.pdf'),Path('two.pdf')],),{}),
    (['add','one.pdf'],'ingest_many',([Path('one.pdf')],),{}),
    (['rebuild','--yes'],'rebuild',(),{}),
    (['documents','list'],'list_documents',(),{}),
    (['documents','snapshot'],'document_snapshot',(),{}),
    (['documents','replace','abc','new.pdf','--yes'],'replace_document',('abc',Path('new.pdf')),{}),
    (['documents','remove','abc','--yes'],'remove_document',('abc',),{}),
    (['ask','my question'],'ask',('my question',),{'mode':'auto','allow_generation':False,'save_history':False}),
    (['ask','my question','--mode','graph','--allow-generation','--save-history'],'ask',('my question',),{'mode':'graph','allow_generation':True,'save_history':True}),
    (['search','q'],'search',('q',),{'mode':'auto','revision':None,'top_k':None,'min_similarity':None}),
    (['search','q','--mode','vector','--revision','2','--top-k','4','--min-similarity','0.3'],'search',('q',),{'mode':'vector','revision':2,'top_k':4,'min_similarity':0.3}),
    (['graph'],'graph',(),{'revision':None}),
    (['graph','show','--revision','2'],'graph',(),{'revision':2}),
    (['graph','stats'],'graph_stats',(),{}),
    (['graph','item','edge','abc','--revision','2'],'graph_item',('edge','abc'),{'revision':2}),
    (['graph','traverse','a','b','--direction','both','--max-hops','5','--revision','3'],'traverse',('a','b'),{'direction':'both','max_hops':5,'revision':3}),
    (['inspector'],'inspect_overview',(),{'revision':None}),
    (['inspector','overview','--revision','1'],'inspect_overview',(),{'revision':1}),
    (['inspector','page','abc','2','--offset','100','--limit','500','--revision','3'],'inspect_page',('abc',2),{'offset':100,'limit':500,'revision':3}),
    (['inspector','chunks','abc'],'inspect_chunks',('abc',),{'offset':0,'limit':10,'revision':None}),
    (['inspector','chunk','abc','--revision','2'],'inspect_chunk',('abc',),{'revision':2}),
    (['inspector','embedding','abc'],'inspect_embedding',('abc',),{'revision':None}),
    (['inspector','vectors','--offset','3','--limit','5'],'inspect_vectors',(),{'offset':3,'limit':5,'revision':None}),
    (['models'],'models',(),{}),
    (['models','list'],'models',(),{}),
    (['models','installed'],'installed_models',(),{}),
    (['models','register','qwen:1.5b','--role','reasoning','--priority','50','--disabled'],'register_model',('qwen:1.5b',),{'role':'reasoning','priority':50,'enabled':False}),
    (['models','remove','qwen:1.5b','--yes'],'remove_model',('qwen:1.5b',),{}),
    (['tools'],'tools',(),{}),
    (['tools','list'],'tools',(),{}),
    (['tools','execute','list_documents'],'execute_tool',('list_documents',{}),{}),
    (['tools','execute','calculate','--arguments-json','{"operation":"add","left":1,"right":2}'],'execute_tool',('calculate',{'operation':'add','left':1,'right':2}),{}),
    (['tools','execute-json','--arguments-json','{"name":"list_documents","arguments":{}}'],'execute_tool_json',('{"name":"list_documents","arguments":{}}',),{}),
    (['tools','calculate','multiply','6','-7'],'execute_tool',('calculate',{'operation':'multiply','left':6,'right':-7}),{}),
    (['agents','run','task'],'run_agent',('task',),{}),
    (['agent','run','task'],'run_agent',('task',),{}),
    (['evaluate'],'evaluate',('transfer',),{}),
    (['evaluate','--suite','tools'],'evaluate',('tools',),{}),
    (['evaluation','runs'],'evaluation_runs',(),{}),
    (['evaluation','report','abc'],'evaluation_report',('abc',),{}),
    (['history','list'],'chat_history',(),{}),
    (['history','clear','--yes'],'clear_history',(),{}),
])
def test_sdk_dispatch(args,method,pos,kw):
    parsed = cli.build_parser().parse_args(args)
    sdk = Mock(spec=LeanGraphAI)
    response = object()
    getattr(sdk,method).return_value = response
    assert cli.dispatch(sdk,parsed) is response
    getattr(sdk,method).assert_called_once_with(*pos,**kw)
    assert len(sdk.method_calls)==1


@pytest.mark.parametrize('args', [
    ['--workspace','w','--json','documents','list'],
    ['documents','--workspace','w','--json','list'],
    ['documents','list','--workspace','w','--json'],
    ['--json','documents','--workspace','w','list'],
])
def test_common_options_at_each_level(args):
    p = cli.build_parser().parse_args(args)
    assert p.workspace=='w' and p.json and p.action=='documents list'


def test_later_workspace_overrides():
    p = cli.build_parser().parse_args(['--workspace','a','documents','--workspace','b','list','--workspace','c'])
    assert p.workspace=='c'


@pytest.mark.parametrize('args', [
    ['bogus'],['documents'],['agents'],['ask'],['ask','q','--mode','bad'],
    ['ask','q','--allow-generation','false'],['ask','q','--save-history','true'],
    ['--work','w','status'],['tools','calculate','add','nan','2'],
    ['tools','calculate','add','true','2'],['tools','calculate','add','1e1000','2'],
    ['tools','execute-json'],['tools','execute','calculate','--arguments-json','{}','--arguments-file','x'],
    ['graph','item','path','a'],['evaluate','--suite','private'],
])
def test_invalid_parser_does_not_open_workspace(args, monkeypatch, capsys):
    monkeypatch.setattr(cli,'run',Mock(side_effect=AssertionError('SDK must not be opened')))
    assert cli.main(['--json',*args])==2
    captured=capsys.readouterr()
    assert not captured.out and json.loads(captured.err)['error']['code']=='invalid_input'
    cli.run.assert_not_called()


@pytest.mark.parametrize('args', [
    ['rebuild'],['documents','replace','abc','file.pdf'],['documents','remove','abc'],
    ['models','remove','m'],['history','clear'],
])
def test_mutations_require_confirmation(args, tmp_path):
    path=tmp_path/'absent'
    with pytest.raises(cli.CLIError) as caught:
        cli.run(cli.build_parser().parse_args([*args,'--workspace',str(path)]))
    assert caught.value.exit_code==2 and '--yes' in str(caught.value)
    assert not path.exists()


def test_missing_workspace_not_created(tmp_path):
    path=tmp_path/'typo'
    with pytest.raises(cli.CLIError) as caught:
        cli.run(cli.build_parser().parse_args(['status','--workspace',str(path)]))
    assert caught.value.exit_code==4 and not path.exists()


@pytest.mark.parametrize('value',['',' ','\t'])
def test_workspace_required_nonblank(value):
    with pytest.raises(cli.CLIError) as caught:
        cli.workspace_path(SimpleNamespace(action='init',workspace=value))
    assert caught.value.exit_code==2


def test_explicit_init_accepts_new_path(tmp_path):
    path=tmp_path/'new'
    args=cli.build_parser().parse_args(['init','--workspace',str(path)])
    assert cli.workspace_path(args)==path and not path.exists()


def test_source_digest_verification():
    from hashlib import sha256
    raw=b'%PDF-fixture'; digest=sha256(raw).hexdigest()
    sdk=Mock(spec=LeanGraphAI); sdk.read_source.return_value=raw
    args=cli.build_parser().parse_args(['documents','verify-source','id',digest])
    assert cli.dispatch(sdk,args)=={'verified':True,'content_hash':digest,'size':len(raw)}
    sdk.read_source.assert_called_once_with('id',digest)
    sdk.read_source.return_value=b'different'
    with pytest.raises(cli.CLIError) as caught:
        cli.dispatch(sdk,args)
    assert caught.value.exit_code==7


@pytest.mark.parametrize('payload',['[]','null','{"x":1,"x":2}','{"private":"secret"','true'])
def test_invalid_tool_argument_json(payload):
    args=SimpleNamespace(arguments_json=payload,arguments_file=None)
    with pytest.raises(cli.CLIError) as caught:
        cli._arguments(args)
    assert caught.value.exit_code==2 and 'secret' not in str(caught.value)


def test_tool_json_file_utf8_bom(tmp_path):
    p=tmp_path/'args.json';p.write_bytes(b'\xef\xbb\xbf{"operation":"multiply","left":6,"right":7}')
    args=cli.build_parser().parse_args(['tools','execute','calculate','--arguments-file',str(p)])
    sdk=Mock(spec=LeanGraphAI)
    cli.dispatch(sdk,args)
    sdk.execute_tool.assert_called_once_with('calculate',{'operation':'multiply','left':6,'right':7})


@pytest.mark.parametrize('kind,expected', [('large',5),('invalid_utf8',2),('missing',4),('directory',4)])
def test_tool_file_bounds(tmp_path,kind,expected):
    p=tmp_path/'input'
    if kind=='large':p.write_bytes(b'x'*8193)
    if kind=='invalid_utf8':p.write_bytes(b'\xff')
    if kind=='directory':p.mkdir()
    with pytest.raises(cli.CLIError) as caught:
        cli._raw_json(SimpleNamespace(arguments_file=p,arguments_json=None))
    assert caught.value.exit_code==expected


def test_inline_json_byte_budget():
    with pytest.raises(cli.CLIError) as caught:
        cli._raw_json(SimpleNamespace(arguments_file=None,arguments_json='\u2603'*3000))
    assert caught.value.exit_code==5


@pytest.mark.parametrize('error,expected', [
    (SDKValidationError,2),(SDKWorkspaceInUseError,3),(SDKClosedError,3),(SDKConflictError,3),
    (SDKRevisionConflictError,3),(SDKNotFoundError,4),(SDKResourceLimitError,5),
    (SDKModelUnavailableError,5),(SDKTimeoutError,5),(SDKWorkerUnavailableError,5),
    (SDKEvaluationUnavailableError,5),(SDKOperationError,6),
])
def test_sanitized_sdk_errors(error,expected,monkeypatch,tmp_path,capsys):
    import leangraph_ai
    sdk=Mock(spec=LeanGraphAI,side_effect=error())
    monkeypatch.setattr(leangraph_ai,'LeanGraphAI',sdk)
    assert cli.main(['init','--workspace',str(tmp_path/'private-path'),'--json'])==expected
    captured=capsys.readouterr()
    assert captured.out==''
    data=json.loads(captured.err)
    assert data=={'ok':False,'error':{'code':error.code,'message':error.message}}
    assert 'private-path' not in captured.err


def test_unexpected_error_sanitized(monkeypatch,capsys):
    monkeypatch.setattr(cli,'run',Mock(side_effect=ValueError('PRIVATE PATH /secret')))
    assert cli.main(['doctor','--json'])==6
    captured=capsys.readouterr()
    assert captured.out=='' and 'PRIVATE' not in captured.err and 'Traceback' not in captured.err
    assert json.loads(captured.err)['error']['code']=='operation_failed'


def test_interrupted_exit_code(monkeypatch,capsys):
    monkeypatch.setattr(cli,'run',Mock(side_effect=KeyboardInterrupt))
    assert cli.main(['doctor','--json'])==130
    assert json.loads(capsys.readouterr().err)['error']['code']=='interrupted'


def test_no_success_before_close(monkeypatch,tmp_path,capsys):
    import leangraph_ai
    class BadClose:
        def __init__(self,root):pass
        def __enter__(self):return self
        def __exit__(self,*args):raise SDKOperationError()
        def status(self):return {'workspace_revision':1}
    monkeypatch.setattr(leangraph_ai,'LeanGraphAI',BadClose)
    assert cli.main(['init','--workspace',str(tmp_path/'w'),'--json'])==6
    captured=capsys.readouterr()
    assert captured.out=='' and json.loads(captured.err)['ok'] is False


@pytest.mark.parametrize('args,data', [
    (['tools','calculate','divide','1','0'],{'status':'rejected'}),
    (['agents','run','unknown'],{'status':'failed'}),
])
def test_structured_rejections_preserved(monkeypatch,args,data,capsys):
    monkeypatch.setattr(cli,'run',Mock(return_value=data))
    assert cli.main([*args,'--json'])==6
    captured=capsys.readouterr()
    assert json.loads(captured.out)['ok'] is False and json.loads(captured.out)['result']==data
    assert captured.err==''


def test_human_answer_private_evidence_opt_in():
    data={'status':'answered','answer':'42','reason':'Verified','selected_route':'literal','llm_calls':0,'tokens':0,'workspace_revision':1,
          'citations':[{'citation_id':'S1','filename':'file.pdf','page_number':1,'start_char':0,'end_char':2}],
          'evidence':[{'text':'PRIVATE\x1b[31m evidence'}]}
    rendered=human('ask',data)
    assert 'Answer: 42' in rendered and 'file.pdf, page 1' in rendered and 'PRIVATE' not in rendered
    explicit=human('ask',data,True)
    assert 'PRIVATE' in explicit and '\x1b' not in explicit and '\\x1b' in explicit


def test_generic_human_omits_private_nested_evidence():
    data={'output':{'answer':'a','evidence':[{'text':'secret'}]},'output_json':'secret','trace':{'text':'secret'}}
    rendered=human('tools execute',data)
    assert 'secret' not in rendered and '"answer": "a"' in rendered


def test_explicit_inspector_page_contains_text():
    assert 'private text' in human('inspector page',{'text':'private text'})


def test_plain_and_json_finite():
    class Typed:
        def to_dict(self):return {'value':1}
    assert plain([Typed(),True])==[{'value':1},True]
    with pytest.raises(ValueError):plain(object())
    with pytest.raises(ValueError):json_line({'x':float('nan')})


def test_help_and_version_lightweight(tmp_path):
    code=f'''import sys
sys.path.insert(0, {str(ROOT/'src')!r})
import leangraph_ai as lg
for argv in ([], ['--version'], ['--help'], ['documents','--help'], ['doctor','--json']):
    try:
        assert lg.main(argv)==0
    except SystemExit as exc:
        assert exc.code==0
assert 'leangraph_ai.sdk' not in sys.modules
assert 'leangraph_ai.runtime.worker' not in sys.modules
assert all(n not in sys.modules for n in ('torch','chromadb','sentence_transformers','fastapi'))
'''
    run=subprocess.run([sys.executable,'-I','-c',code],cwd=tmp_path,capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    assert 'LeanGraphAI v'+__version__ in run.stdout and 'Less compute. Connected knowledge.' in run.stdout
    assert not list(tmp_path.iterdir())


def test_stdout_reservation_python_native_and_spawn(tmp_path):
    script=tmp_path/'probe.py'
    script.write_text('''import os
import multiprocessing as mp
import sys
from leangraph_ai.cli import commands as cli

def noisy():
    # Windows spawn may not inherit a redirected std handle. In that case
    # diagnostics can be unavailable, but must never enter result stdout.
    try:
        if sys.stdout is not None:
            print('spawned-python-log',flush=True)
        os.write(1,b'spawned-native-log\\n')
    except OSError:
        if os.name != 'nt':
            raise

def run(args):
    print('parent-python-log',flush=True)
    os.write(1,b'parent-native-log\\n')
    p=mp.get_context('spawn').Process(target=noisy)
    p.start();p.join(30)
    assert p.exitcode==0
    p.close()
    return {'done':True}

if __name__=='__main__':
    mp.freeze_support()
    cli.run=run
    raise SystemExit(cli.main(['doctor','--json']))
''',encoding='utf-8')
    run=subprocess.run([sys.executable,str(script)],cwd=tmp_path,env=environment(),capture_output=True,text=True,timeout=60)
    assert result(run)=={'done':True}
    expected = ['parent-python-log','parent-native-log']
    if os.name != 'nt':
        expected += ['spawned-python-log','spawned-native-log']
    for text in expected:
        assert text in run.stderr,(text,run.stderr)


def test_process_empty_workspace_lifecycle_and_parity(tmp_path):
    root=tmp_path/'CLI workspace'
    opts=['--workspace',str(root),'--json']
    first=result(invoke('init',*opts,console=True))
    assert first['document_count']==0 and not first['worker_running']
    assert first['local_only'] and not first['generation_default'] and not first['history_default']
    assert result(invoke('documents','list',*opts))==[]
    answer=result(invoke('ask','Who owns the project?',*opts,console=True))
    assert answer['status']=='unresolved' and answer['llm_calls']==answer['tokens']==0 and not answer['citations']
    assert result(invoke('tools','calculate','multiply','6','7',*opts,console=True))['output']=={'value':42}
    agent=result(invoke('agents','run','Multiply 6 by 7 then multiply previous result by 2',*opts,console=True))
    assert agent['outputs']['step_2']=={'value':84} and agent['status']=='completed'
    assert result(invoke('history','list',*opts))==[]
    with LeanGraphAI(root) as sdk:
        direct=sdk.ask('Who owns the project?').to_dict()
        for key in ('status','answer','reason','mode','workspace_revision','citations','llm_calls','tokens','selected_route'):
            assert direct[key]==answer[key]
        # A different process cannot open the same workspace.
        failure(invoke('status',*opts),3,'workspace_in_use')
    assert not list((root/'scratch').glob('worker-*'))
    assert result(invoke('status',*opts))['document_count']==0


def test_process_missing_and_invalid_input(tmp_path):
    absent=tmp_path/'typo'
    failure(invoke('status','--workspace',absent,'--json'),4,'not_found')
    failure(invoke('init','--json'),2,'invalid_input')
    failure(invoke('ask','--json','private-unknown-argument','--bogus-private-value'),2,'invalid_input')
    assert not absent.exists()


def test_process_tool_rejection_and_json_file(tmp_path):
    root=tmp_path/'w';opts=['--workspace',str(root),'--json']
    result(invoke('init',*opts))
    p=tmp_path/'tool.json';p.write_text('{"operation":"multiply","left":6,"right":7}',encoding='utf-8-sig')
    assert result(invoke('tools','execute','calculate','--arguments-file',p,*opts))['output']=={'value':42}
    rejected=result(invoke('tools','calculate','divide','1','0',*opts),6)
    assert rejected['status']!='ok'
    assert not list((root/'scratch').glob('worker-*'))


def test_process_model_registration_no_download(tmp_path):
    root=tmp_path/'w';opts=['--workspace',str(root),'--json']
    result(invoke('init',*opts))
    reg=result(invoke('models','register','local-placeholder:1b','--disabled',*opts))
    assert reg['name']=='local-placeholder:1b' and reg['enabled'] is False
    assert result(invoke('models','list',*opts))==[reg]
    failure(invoke('models','remove',reg['name'],*opts),2,'invalid_input')
    assert result(invoke('models','remove',reg['name'],'--yes',*opts))==[]
    assert not result(invoke('status',*opts))['worker_running']


@REAL
def test_real_cli_iris_and_sdk_parity(tmp_path):
    root=tmp_path/'real CLI workspace';opts=['--workspace',str(root),'--json']
    paths=sorted(FIXTURES.glob('*.pdf'))
    assert len(paths)==3
    result(invoke('init',*opts,console=True))
    indexed=result(invoke('ingest',*paths,*opts,timeout=330,console=True))
    assert indexed['revision']==1 and len(indexed['documents'])==3
    question='Who is the project owner?'
    answer=result(invoke('ask',question,*opts,timeout=330,console=True))
    assert answer['status']=='answered' and answer['answer'].casefold()=='nora hale'
    assert answer['llm_calls']==answer['tokens']==0 and answer['citations']
    for cite in answer['citations']:
        verified=result(invoke('documents','verify-source',cite['document_id'],cite['content_hash'],*opts))
        assert verified['verified'] and verified['content_hash']==cite['content_hash']
    search=result(invoke('search',question,'--mode','vector','--revision','1',*opts,timeout=330))
    assert search['retrieval']['evidence'] and search['answer']['llm_calls']==0
    graph=result(invoke('graph','stats',*opts,timeout=330))
    assert graph['node_count']>0 and graph['chunk_count']>0 and graph['workspace_revision']==1
    with LeanGraphAI(root) as sdk:
        direct=sdk.ask(question).to_dict()
        for key in ('question','mode','status','answer','reason','citations','evidence','paths','workspace_revision','llm_calls','tokens','selected_route'):
            assert answer[key]==direct[key],key
        assert sdk.document_snapshot().to_dict()==indexed
        assert sdk.graph_stats().to_dict()==graph
        assert sdk.chat_history()==[]
    assert not list((root/'scratch').glob('worker-*'))


def test_actual_entrypoint_banner_help_version(tmp_path):
    banner=invoke(cwd=tmp_path,console=True)
    assert banner.returncode==0
    assert banner.stdout.splitlines()==[f'LeanGraphAI v{__version__}','Less compute. Connected knowledge.']
    version=invoke('--version',cwd=tmp_path,console=True)
    assert version.returncode==0 and version.stdout.strip()==f'LeanGraphAI v{__version__}'
    help_result=invoke('documents','--help',cwd=tmp_path,console=True)
    assert help_result.returncode==0 and 'verify-source' in help_result.stdout
    assert not list(tmp_path.iterdir())


def test_package_only_cli_and_missing_evaluation_resources(tmp_path):
    src=tmp_path/'package-only'
    shutil.copytree(ROOT/'src'/'leangraph_ai',src/'leangraph_ai',ignore=shutil.ignore_patterns('__pycache__'))
    cwd=tmp_path/'outside';cwd.mkdir();root=tmp_path/'new workspace'
    env=environment();env['PYTHONPATH']=str(src)+os.pathsep+os.environ.get('PYTHONPATH','')
    def run(*args):
        return subprocess.run([sys.executable,'-m','leangraph_ai.cli',*map(str,args)],cwd=cwd,env=env,
                              capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=90)
    opts=['--workspace',str(root),'--json']
    assert result(run('init',*opts))['document_count']==0
    assert result(run('tools','calculate','add','20','22',*opts))['output']=={'value':42}
    failure(run('evaluate','--suite','transfer',*opts),5,'evaluation_unavailable')
    assert result(run('evaluation','runs',*opts))==[]
    assert not list((root/'scratch').glob('worker-*'))
    assert not list(cwd.iterdir())


@REAL
def test_real_cli_evaluation_report_roundtrip(tmp_path):
    root=tmp_path/'CLI evaluation';opts=['--workspace',str(root),'--json']
    result(invoke('init',*opts,console=True))
    report=result(invoke('evaluate','--suite','transfer',*opts,timeout=330,console=True))
    assert report['dataset_id']=='iris_transfer'
    assert set(report['summary'])=={'auto','vector','graph','hybrid'}
    assert all(row['outcomes'].get('execution_error',0)==0 for row in report['summary'].values())
    assert report['run_id'] in result(invoke('evaluation','runs',*opts))
    saved=result(invoke('evaluation','report',report['run_id'],*opts))
    assert saved['run_id']==report['run_id'] and saved['summary']==report['summary']
    assert not list((root/'scratch').glob('worker-*'))
