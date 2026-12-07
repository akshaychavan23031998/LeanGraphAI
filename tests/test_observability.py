"""Privacy-safe bounded traces and process metric semantics."""
import json
import pytest
from leangraph_ai.observability import TraceRecorder, clean_counters


def test_parent_and_counter():
    r=TraceRecorder(sample_memory=False)
    with r.span('evaluation') as outer:
        with r.span('rag',parent=outer.span_id) as inner:
            inner.record({'llm_calls':0,'tokens':None,'embedding_calls':1})
    s=r.snapshot(); a,b=s['events']
    assert a['span_id']==b['parent_id'] and a['parent_id'] is None
    assert a['elapsed_ms']>=0 and b['cpu_ms']>=0 and a['rss_start'] is None
    assert dict(b['counters'])=={'llm_calls':0,'tokens':None,'embedding_calls':1}


def test_trace_bounded():
    r=TraceRecorder(max_events=2,sample_memory=False)
    for i in range(3):
        with r.span('tool'): pass
    assert len(r.snapshot()['events'])==2 and r.snapshot()['dropped_events']==1


def test_exception_privacy():
    r=TraceRecorder(sample_memory=False)
    with pytest.raises(RuntimeError):
        with r.span('agent'): raise RuntimeError('secret file content')
    s=r.snapshot(); assert s['events'][0]['status']=='error' and 'secret' not in json.dumps(s)


@pytest.mark.parametrize('c',[{'prompt':'private'},{'tokens':-1},{'tokens':True},{'tokens':1.0},{'tokens':float('nan')},{'tokens':'10'},[]])
def test_counters_reject_unsafe(c):
    with pytest.raises(ValueError): clean_counters(c)


def test_revalidate_mutation():
    r=TraceRecorder(sample_memory=False)
    with r.span('agent') as s: s.counters={'secret':'payload'}
    assert r.snapshot()['events'][0]['counters']==() and r.snapshot()['events'][0]['status']=='error'


def test_bad_operation_parent():
    r=TraceRecorder(sample_memory=False)
    with pytest.raises(ValueError):
        with r.span('user text'): pass
    with pytest.raises(ValueError):
        with r.span('case',parent=99): pass
