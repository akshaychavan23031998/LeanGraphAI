from dataclasses import replace
import pytest
from leangraph_ai.resolution import ExactEntityResolver, ResolutionConfig
from test_resolution_schemas import request, node


@pytest.mark.parametrize('name', ['Atlas Search', 'ATLAS SEARCH', 'atlas\nsearch'])
def test_normalization(name):
    n = node(name)
    out = ExactEntityResolver().resolve(request((n,)))
    assert out.status == 'matched' and out.selected_node == n
    assert out.matches[0].method == 'exact'
    assert out.metrics.total_tokens == 0


def test_alias():
    n = node('Atlas', aliases=('ATLAS SEARCH',))
    out = ExactEntityResolver().resolve(request((n,)))
    assert out.selected_node == n and out.matches[0].method == 'alias'


def test_disabled_alias():
    out = ExactEntityResolver().resolve(request((node('Atlas', aliases=('Atlas Search',)),), ResolutionConfig(allow_aliases=False)))
    assert out.status == 'unresolved' and not out.matches


@pytest.mark.parametrize('other', ['Atlas Search', 'Atlas'])
def test_collision(other):
    a = node(identity_key='one')
    b = node(other, identity_key='two', aliases=('Atlas Search',))
    for candidates in ((a,b),(b,a)):
        out = ExactEntityResolver().resolve(request(candidates))
        assert out.status == 'ambiguous' and out.selected_node is None and len(out.matches) == 2


@pytest.mark.parametrize('candidates', [(), (node('Unrelated'),)])
def test_no_match(candidates):
    assert ExactEntityResolver().resolve(request(candidates)).status == 'unresolved'


def test_alias_budget():
    from leangraph_ai.exceptions import GraphStoreError
    with pytest.raises(GraphStoreError,match='alias limit'):
        request((node(aliases=tuple(f'alias-{i}' for i in range(65))),))


def test_name_character_budget():
    from leangraph_ai.exceptions import GraphStoreError
    aliases = tuple(str(i).ljust(1024,'x') for i in range(64))
    candidates = tuple(node(str(i),identity_key=str(i),aliases=aliases) for i in range(5))
    with pytest.raises(GraphStoreError,match='character budget'):
        request(candidates)
