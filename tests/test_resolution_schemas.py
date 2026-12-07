"""Tests for source, scope, decision and provider validation."""
from dataclasses import replace
import pytest
from leangraph_ai.documents.schemas import DocumentChunk
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.extraction.schemas import (
    ExtractionRequest, EntityMention, SourceSpan, ExtractionMetrics,
)
from leangraph_ai.graph.schemas import GraphNode
from leangraph_ai.resolution import (
    BaseResolutionProvider, ResolutionConfig, ResolutionRequest,
    ResolutionCandidate, ResolutionResult,
)


def request(nodes=(), config=None):
    text = "Atlas Search"
    source = ExtractionRequest(DocumentChunk(
        id="chunk", document_id="doc", document_version=1,
        content_hash="fixture", filename="sample.pdf", page_number=1,
        chunk_index=0, start_char=100, end_char=100+len(text),
        token_count=2, text=text,
    ), namespace="test")
    mention = EntityMention.create(source, SourceSpan(0, len(text)), "project")
    return ResolutionRequest(source, mention, nodes, config or ResolutionConfig())


def node(name="Atlas Search", **kwargs):
    return GraphNode.create(name, kwargs.pop("entity_type", "project"),
                            namespace=kwargs.pop("namespace", "test"), **kwargs)


def result(req, matches=(), selected=None, status="unresolved", **kwargs):
    return ResolutionResult(req, "fixture", status, "test decision", matches,
                            selected, **kwargs)


@pytest.mark.parametrize("settings", [
    {"max_candidates": 0}, {"max_candidates": 513}, {"max_candidates": True},
    {"allow_aliases": 1}, {"allow_similarity": "yes"}, {"allow_context": None},
])
def test_invalid_config(settings):
    with pytest.raises(GraphStoreError):
        ResolutionConfig(**settings)


def test_evidence():
    req = request()
    assert req.evidence.text == req.mention.text
    assert req.evidence.citation.start_char == 100
    assert req.evidence.citation.chunk_id == "chunk"


@pytest.mark.parametrize("changes", [{"text": "Other Search"}, {"mention_id": "fake"}])
def test_tampered_mention(changes):
    req = request()
    with pytest.raises(GraphStoreError):
        replace(req, mention=replace(req.mention, **changes))


@pytest.mark.parametrize("kind", ["namespace", "type", "duplicate", "list", "limit"])
def test_invalid_candidates(kind):
    n = node()
    cases = {"namespace": (node(namespace="other"),),
             "type": (node(entity_type="person"),), "duplicate": (n,n),
             "list": [n], "limit": (n,node("Other"))}
    with pytest.raises(GraphStoreError):
        request(cases[kind], ResolutionConfig(max_candidates=1))


def test_exact_match():
    n = node("ATLAS  SEARCH")
    req = request((n,))
    out = result(req, (ResolutionCandidate(n.entity_id, "exact", 1),),
                 n.entity_id, "matched")
    assert out.selected_node == n


def test_alias_match():
    n = node("Atlas", aliases=("Atlas Search",))
    out = result(request((n,)), (ResolutionCandidate(n.entity_id, "alias", 1),),
                 n.entity_id, "matched")
    assert out.selected_node == n


def test_alias_disabled():
    n = node("Atlas", aliases=("Atlas Search",))
    with pytest.raises(GraphStoreError):
        result(request((n,), ResolutionConfig(allow_aliases=False)),
               (ResolutionCandidate(n.entity_id, "alias", 1),))


@pytest.mark.parametrize("second", ["exact", "alias"])
def test_collision_even_when_omitted(second):
    n = node(identity_key="one")
    other = (node(identity_key="two") if second == "exact" else
             node("Atlas", aliases=("Atlas Search",)))
    req = request((n,other))
    m = ResolutionCandidate(n.entity_id, "exact", 1)
    with pytest.raises(GraphStoreError):
        result(req, (m,), n.entity_id, "matched")
    out = result(req, (m, ResolutionCandidate(other.entity_id, second, 1)),
                 status="ambiguous")
    assert out.selected_node is None


@pytest.mark.parametrize("method,score", [("bad",1),("exact",-1),("exact",True),
                                            ("alias",float("nan")),("exact",1.1)])
def test_bad_match(method, score):
    with pytest.raises(GraphStoreError):
        ResolutionCandidate("id", method, score)


@pytest.mark.parametrize("method", ["similarity", "context"])
def test_soft_matches_never_select(method):
    n = node("Different")
    m = ResolutionCandidate(n.entity_id, method, .99)
    with pytest.raises(GraphStoreError):
        result(request((n,)), (m,))
    req = request((n,), ResolutionConfig(allow_similarity=True, allow_context=True))
    assert result(req, (m,)).selected_node is None
    with pytest.raises(GraphStoreError):
        result(req, (m,), n.entity_id, "matched")


def test_false_exact():
    n = node("Different")
    with pytest.raises(GraphStoreError):
        result(request((n,)), (ResolutionCandidate(n.entity_id,"exact",1),))


def test_unknown_match():
    with pytest.raises(GraphStoreError):
        result(request(), (ResolutionCandidate("unknown","exact",1),))


def test_duplicate_match():
    n = node()
    m = ResolutionCandidate(n.entity_id,"exact",1)
    with pytest.raises(GraphStoreError):
        result(request((n,)), (m,m))


def test_abstention_cannot_select():
    n = node()
    with pytest.raises(GraphStoreError):
        result(request((n,)), selected=n.entity_id)


def test_missing_selected_match():
    n = node()
    with pytest.raises(GraphStoreError):
        result(request((n,)), selected=n.entity_id, status="matched")


def test_ambiguous_requires_two():
    with pytest.raises(GraphStoreError):
        result(request(), status="ambiguous")


@pytest.mark.parametrize("metrics", [ExtractionMetrics(embedding_calls=1),
    ExtractionMetrics(vector_store_queries=1), ExtractionMetrics(generative_llm_calls=1)])
def test_model_metrics_rejected(metrics):
    with pytest.raises(GraphStoreError):
        result(request(), metrics=metrics)


class FixtureProvider(BaseResolutionProvider):
    name = "fixture"
    def _resolve(self, req):
        return result(req)


def test_provider():
    with FixtureProvider() as provider:
        assert provider.resolve(request()).status == "unresolved"
        with pytest.raises(GraphStoreError):
            provider.resolve(None)


@pytest.mark.parametrize("failure", ["type", "request", "provider"])
def test_provider_validation(failure):
    class Bad(FixtureProvider):
        def _resolve(self, req):
            if failure == "type":
                return None
            if failure == "request":
                return result(request((node(),)))
            return replace(result(req), provider="different")
    with pytest.raises(GraphStoreError):
        Bad().resolve(request())
