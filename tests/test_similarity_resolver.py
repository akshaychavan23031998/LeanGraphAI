import pytest
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.resolution import SimilarityEntityResolver, ResolutionConfig, lexical_similarity
from test_resolution_schemas import request, node


def test_symmetry():
    a, b = 'Atlas Search', 'Atlas Searches'
    assert lexical_similarity(a,b) == lexical_similarity(b,a)
    assert 0 < lexical_similarity(a,b) < 1
    assert lexical_similarity(a,a) == 1


@pytest.mark.parametrize('threshold', [-1, 2, float('nan'), True])
def test_invalid_threshold(threshold):
    with pytest.raises(GraphStoreError):
        SimilarityEntityResolver(threshold)


def test_suggestion_not_selection():
    candidates = (node('Atlas Searches'), node('Unrelated'))
    out = SimilarityEntityResolver().resolve(request(candidates, ResolutionConfig(allow_similarity=True)))
    assert out.status == 'unresolved' and out.selected_node is None
    assert out.matches[0].method == 'similarity' and out.matches[0].entity_id == candidates[0].entity_id
    assert out.metrics.total_tokens == 0


def test_disabled():
    assert not SimilarityEntityResolver().resolve(request((node('Atlas Searches'),))).matches


def test_exact_precedes_similarity():
    n = node()
    out = SimilarityEntityResolver().resolve(request((n,node('Atlas Searches')), ResolutionConfig(allow_similarity=True)))
    assert out.selected_node == n


def test_collision_precedes_similarity():
    candidates = (node(identity_key='1'), node(identity_key='2'))
    out = SimilarityEntityResolver().resolve(request(candidates, ResolutionConfig(allow_similarity=True)))
    assert out.status == 'ambiguous' and out.selected_node is None


def test_deterministic_ranking():
    a,b = node('Atlas Searches',identity_key='1'),node('Atlas Searches',identity_key='2')
    cfg = ResolutionConfig(allow_similarity=True)
    resolver = SimilarityEntityResolver()
    assert resolver.resolve(request((a,b),cfg)).matches == resolver.resolve(request((b,a),cfg)).matches
