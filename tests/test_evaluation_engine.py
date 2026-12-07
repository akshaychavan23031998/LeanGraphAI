"""Evaluation semantics, dataset validation, regression and local history."""
from dataclasses import asdict, replace
import json
from pathlib import Path
from uuid import uuid4
import pytest
from leangraph_ai.evaluation import (Case, CorpusFile, Dataset, Page, Prediction, Evaluator,
    score, retrieval_metrics, load_dataset, EvaluationHistory, compare_runs, markdown, write_reports)
from leangraph_ai.evaluation.dataset import canonical
from leangraph_ai.evaluation.engine import equal_answer

P=Page('x.pdf',1); Q=Page('x.pdf',2); Z=Page('x.pdf',3)
MANIFEST=(CorpusFile('x.pdf','a'*64,3),)


def answer(**kwargs):
    return Case('case','rag','answer','Who owns the private project?',('Ada Roy',),pages=(P,),require_citations=True,**kwargs)


def supported(**kwargs):
    fields=dict(status='answered',value='Ada Roy',retrieved_pages=(P,),citation_pages=(P,),citations_total=1,citations_valid=1,counters={'llm_calls':0,'tokens':0})
    fields.update(kwargs); return Prediction(**fields)


@pytest.mark.parametrize('actual,expected,ok',[(' Ada  ROY. ','Ada Roy',True),('Ada Roy and Bob','Ada Roy',False),('42',42,False),(42,42.0,True),(True,1,False),(False,False,True),(0,False,False)])
def test_exact_answer(actual,expected,ok): assert equal_answer(actual,expected)==ok


@pytest.mark.parametrize('changes,outcome',[
    ({},'correct_answer'),({'status':'unresolved','value':None},'missed_answer'),
    ({'value':'Not Ada Roy'},'wrong_answer'),({'status':'error'},'execution_error'),
    ({'status':'busy'},'execution_error'),({'citation_pages':(),'citations_valid':0},'invalid_provenance'),
    ({'citation_pages':(),'citations_valid':0,'citations_total':0},'missing_support'),
    ({'citation_pages':(Q,)},'missing_support'),({'invalid_evidence':1},'invalid_provenance')])
def test_answer_scores(changes,outcome): assert score(answer(),supported(**changes))[0]==outcome


@pytest.mark.parametrize('status,expected',[('unresolved','correct_abstention'),('unsupported','correct_abstention'),
    ('answered','unsupported_answer'),('conflict','wrong_status'),('incomplete','wrong_status'),('error','execution_error'),('busy','execution_error')])
def test_abstention(status,expected):
    c=Case('negative','rag','status','No known owner?',statuses=('unresolved','unsupported'))
    assert score(c,Prediction(status))[0]==expected


def test_explicit_conflict_status():
    c=Case('negative','rag','status','Conflict?',statuses=('conflict',))
    assert score(c,Prediction('conflict'))[0]=='correct_abstention'


def test_source_hits_not_answers():
    c=Case('sources','rag','retrieval','Find pages',pages=(P,Q))
    out,metrics=score(c,Prediction('unresolved',retrieved_pages=(Z,P,P,Q)),k=3)
    assert out=='source_hit'
    assert metrics=={'precision_at_k':2/3,'recall_at_k':1,'mrr_at_k':.5,'hit_at_k':1}
    assert score(c,Prediction('error',retrieved_pages=(P,)))[0]=='execution_error'


def test_retrieval_cutoff_and_empty():
    assert retrieval_metrics((Z,P,P,Q),(P,Q),2)=={'precision_at_k':.5,'recall_at_k':.5,'mrr_at_k':.5,'hit_at_k':1}
    assert retrieval_metrics((),(P,),5)=={'precision_at_k':0,'recall_at_k':0,'mrr_at_k':0,'hit_at_k':0}
    assert retrieval_metrics((P,),(),5) is None


def test_tool_budget_and_selection():
    c=Case('tool','tool','answer','task',(42,),expected_tool='calculate',max_tool_calls=1)
    assert score(c,Prediction('ok',42,tool='wrong',counters={'tool_calls':1}))[0]=='wrong_tool'
    assert score(c,Prediction('ok',42,tool='calculate',counters={'tool_calls':2}))[0]=='call_budget_failure'
    assert score(c,Prediction('ok',42,tool='calculate'))[0]=='call_budget_failure'
    assert score(c,Prediction('ok',42,tool='calculate',counters={'tool_calls':1}))[0]=='correct_answer'


@pytest.mark.parametrize('kwargs',[{'case_id':'../escape'},{'kind':'answer','expected':()}, {'expected':(float('nan'),)},
    {'expected':(float('inf'),)},{'expected':[42]},{'expected':({},)},{'statuses':('error',)},
    {'pages':(P,P)},{'max_tool_calls':True},{'task':''},{'target':'shell'},{'require_citations':1}])
def test_case_validation(kwargs):
    data=dict(case_id='id',target='rag',kind='answer',task='question',expected=('Ada Roy',)); data.update(kwargs)
    with pytest.raises(ValueError): Case(**data)


@pytest.mark.parametrize('name,page',[('../x.pdf',1),('sub/x.pdf',1),('x.pdf',0),('x.pdf',True)])
def test_page_validation(name,page):
    with pytest.raises(ValueError): Page(name,page)


def test_dataset_identity():
    d=Dataset('demo','development',MANIFEST,(answer(),))
    assert d.fingerprint==replace(d).fingerprint
    assert d.fingerprint!=replace(d,cases=(replace(answer(),task='different'),)).fingerprint
    assert d.corpus_fingerprint==replace(d,cases=(replace(answer(),task='different'),)).corpus_fingerprint
    with pytest.raises(ValueError): replace(d,cases=(answer(),answer()))
    with pytest.raises(ValueError): replace(d,corpus=())
    with pytest.raises(ValueError): replace(d,corpus=(CorpusFile('x.pdf','a'*64,1),),cases=(replace(answer(),pages=(Q,)),))


def test_dataset_loader(tmp_path):
    d=Dataset('demo','development',MANIFEST,(answer(),))
    path=tmp_path/'dataset.json'; path.write_text(canonical(asdict(d)))
    assert load_dataset(path)==d
    raw=canonical(asdict(d)).replace('"schema_version":1','"schema_version":1,"schema_version":1')
    path.write_text(raw)
    with pytest.raises(ValueError): load_dataset(path)
    path.write_bytes(b'x'*(2*1024*1024+1))
    with pytest.raises(ValueError): load_dataset(path)


def test_manifest_checks(tmp_path):
    from hashlib import sha256
    from pypdf import PdfWriter
    writer=PdfWriter(); writer.add_blank_page(width=100,height=100)
    path=tmp_path/'x.pdf'; writer.write(path)
    d=Dataset('demo','held_out',(CorpusFile('x.pdf',sha256(path.read_bytes()).hexdigest(),1),),(answer(),))
    d.verify_files(tmp_path)
    path.write_bytes(b'different')
    with pytest.raises(ValueError,match='hash'): d.verify_files(tmp_path)


def test_real_fixture_manifests():
    root=Path(__file__).resolve().parents[1]/'datasets'/'project11'
    names={'cedar_development':23,'cedar_new_questions':12,'iris_transfer':13,'cedar_tools_agents':14,'optional_models':7}
    for name,count in names.items(): assert len(load_dataset(root/f'{name}.json').cases)==count
    d=load_dataset(root/'iris_transfer.json'); d.verify_files(root/'transfer_pdfs')
    assert d.split=='synthetic_transfer'
    assert not {f.sha256 for f in d.corpus}&{f.sha256 for f in load_dataset(root/'cedar_development.json').corpus}


def run(*,bad=False,rounds=2,profile='deterministic'):
    ds=Dataset('demo','development',MANIFEST,(answer(),Case('no','rag','status','Sensitive missing question?',statuses=('unresolved',))))
    def adapter(c,r):
        if c.case_id=='no': return Prediction('unresolved',counters={'llm_calls':0,'tokens':0})
        if bad and r=='auto': raise RuntimeError('secret exception data')
        return supported()
    return Evaluator().run(ds,{'auto':adapter,'graph':adapter},rounds=rounds,sample_memory=False,profile=profile)


def test_runner_all_rounds_and_privacy():
    report=run(bad=True)
    assert len(report['rows'])==8 and len(report['trace']['events'])==9
    assert report['summary']['auto']['pass_rate']==.5
    assert report['summary']['auto']['answer_accuracy']==0
    assert report['summary']['auto']['abstention_accuracy']==1
    assert report['summary']['auto']['outcomes']=={'execution_error':2,'correct_abstention':2}
    assert report['summary']['graph']['citation_validity']==1
    assert report['summary']['auto']['counters']['llm_calls']=={'known_sum':0,'unknown_requests':2}
    text=canonical(report)
    assert all(x not in text for x in ('Ada Roy','Sensitive','secret exception','x.pdf','private project'))
    assert report['sampled_rss_bytes'] is None


def test_reject_bad_adapter_and_bounds():
    ds=Dataset('demo','development',MANIFEST,(answer(),))
    for routes in ({'bad':lambda *a:None},{'agent':lambda *a:None},{}):
        with pytest.raises(ValueError): Evaluator().run(ds,routes)
    for n in (0,21,True):
        with pytest.raises(ValueError): Evaluator().run(ds,{'auto':lambda *a:None},rounds=n)
    result=Evaluator().run(ds,{'auto':lambda *a:'wrong'},sample_memory=False)
    assert result['summary']['auto']['outcomes']=={'execution_error':1}


def test_history_and_reports(tmp_path):
    a,b,c=run(),run(bad=True),run()
    store=EvaluationHistory(tmp_path/'runs.sqlite3',max_runs=2)
    assert store.save(a)==a['run_id']; store.save(a)
    assert store.get(a['run_id'])==json.loads(canonical(a))
    collision=dict(a,created_at='changed')
    with pytest.raises(ValueError,match='collision'): store.save(collision)
    store.save(b); store.save(c)
    assert store.get(a['run_id']) is None
    assert store.list()==(c['run_id'],b['run_id'])
    assert EvaluationHistory(tmp_path/'runs.sqlite3').get(c['run_id'])==json.loads(canonical(c))
    j,m=write_reports(b,tmp_path/'reports'); assert json.loads(j.read_text())==json.loads(canonical(b))
    text=m.read_text(); assert 'execution_error' in text and 'Ada Roy' not in text and 'N/A' in text
    assert 'trace' in json.loads(j.read_text())


def test_history_byte_limit(tmp_path):
    with pytest.raises(ValueError,match='size'):
        EvaluationHistory(tmp_path/'tiny.sqlite3',max_bytes=1024).save(run())


def test_comparison():
    a,b=run(),run(bad=True)
    result=compare_runs(a,b)
    assert result['regression'] and len(result['newly_failed'])==2 and not result['newly_passed']
    assert not compare_runs(a,a)['regression']
    assert len(compare_runs(b,a)['newly_passed'])==2
    with pytest.raises(ValueError): compare_runs(a,run(rounds=1))
    with pytest.raises(ValueError): compare_runs(a,run(profile='other'))
    with pytest.raises(ValueError): compare_runs(a,dict(b,rows=b['rows'][:-1]))


def test_comparison_report(tmp_path):
    from leangraph_ai.evaluation import write_comparison
    c=compare_runs(run(),run(bad=True))
    path=write_comparison(c,tmp_path)
    assert json.loads(path.read_text())==c and path.name.endswith('_comparison.json')


def test_reported_generation_throughput():
    ds=Dataset('model','synthetic_transfer',(),(Case('a','generation','answer','task',('yes',)),))
    p=Prediction('answered','yes',counters={'llm_calls':1,'tokens':12,'output_tokens':4,'generation_time_us':200000})
    report=Evaluator().run(ds,{'generation':lambda *a:p},sample_memory=False)
    assert report['summary']['generation']['generation_tokens_per_second']==20
    p.counters['generation_time_us']=None
    report=Evaluator().run(ds,{'generation':lambda *a:p},sample_memory=False)
    assert report['summary']['generation']['generation_tokens_per_second'] is None


def test_mutated_adapter_counter_rejected():
    ds=Dataset('demo','development',MANIFEST,(answer(),))
    p=supported(); p.counters['secret']='do not persist'
    report=Evaluator().run(ds,{'auto':lambda *a:p},sample_memory=False)
    assert report['summary']['auto']['outcomes']=={'execution_error':1}
    assert 'do not persist' not in canonical(report)
