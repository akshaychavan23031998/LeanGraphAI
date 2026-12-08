"""Captured diagnostics are opt-in, bounded, context-local and score-preserving."""
from concurrent.futures import ThreadPoolExecutor
import pytest
from leangraph_ai.retrieval.diagnostics import active, capture_diagnostics, record
from leangraph_ai.retrieval.semantic_search import SemanticSearch
from leangraph_ai.retrieval.schemas import SearchRequest
from leangraph_ai.vector_store import SearchResult


def test_capture_scope_and_limit():
    assert not active()
    record('not_captured')
    with capture_diagnostics() as capture:
        assert active()
        with pytest.raises(RuntimeError):
            with capture_diagnostics():
                pass
        for i in range(70):
            record('event',value=i)
        assert len(capture.events)==64 and capture.dropped==6
    record('not_captured')
    assert len(capture.events)==64 and not active()


def test_capture_cleared_on_error():
    with pytest.raises(ValueError):
        with capture_diagnostics():
            raise ValueError('fixture')
    assert not active()


def test_thread_isolation():
    with capture_diagnostics() as capture:
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert not pool.submit(active).result()
            pool.submit(record,'foreign').result()
        assert capture.events==[]


def test_candidate_disposition_matches_filter():
    candidates=[SearchResult(id, 'fixture', 1-score, score) for id,score in
                [('below',.1),('winner',.9),('outside',.5),('nonfinite',float('nan'))]]
    request=SearchRequest('fixture',top_k=1,min_similarity=.25)
    baseline=SemanticSearch.filter_results(candidates,request)
    with capture_diagnostics() as capture:
        actual=SemanticSearch.filter_results(candidates,request)
    assert [x.id for x in actual]==[x.id for x in baseline]==['winner']
    event=capture.events[0]
    assert event['returned_count']==1
    assert {x['record_id']:x['disposition'] for x in event['candidates']}=={
        'below':'below_similarity_threshold','winner':'returned','outside':'outside_top_k','nonfinite':'nonfinite_score'}
    assert event['candidates'][-1]['similarity'] is None
