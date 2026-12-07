"""Verify the evaluation contract without requiring local PDFs or model weights."""
from pathlib import Path
from runpy import run_path
import pytest
from leangraph_ai.graph import NetworkXGraphStore, SQLiteGraphStore
from leangraph_ai.traversal import GraphTraversalEngine, TraversalRequest, TraversalStep

EXAMPLES=Path(__file__).resolve().parents[1]/'examples'
EVAL=run_path(str(EXAMPLES/'29_pdf_traversal_evaluation.py'))
DEMO=run_path(str(EXAMPLES/'28_graph_traversal.py'))


def test_case_inventory():
    cases=EVAL['CASES']
    assert len(cases)==15 and len({c.name for c in cases})==15
    assert sum(bool(c.expected) for c in cases)==10
    assert sum(not c.expected for c in cases)==5
    assert max(c.hops or 0 for c in cases)==4


def test_missing_corpus(tmp_path):
    with pytest.raises(FileNotFoundError): EVAL['evaluate'](tmp_path)


@pytest.mark.parametrize('rounds',[0,101,True])
def test_invalid_rounds(tmp_path,rounds):
    with pytest.raises(ValueError): EVAL['evaluate'](tmp_path,rounds=rounds)


def test_demo_backend_parity(tmp_path):
    def run(graph):
        source=DEMO['build_demo'](graph)
        engine=GraphTraversalEngine(graph)
        start=engine.resolve_node('Atlas Search',namespace='demo')
        steps=tuple(TraversalStep(p) for p in ('contains','uses','uses','maintained_by'))
        result=engine.search(TraversalRequest(start.entity_id,namespace='demo',steps=steps))
        assert result.complete and len(result.paths)==1 and result.paths[0].nodes[-1].name=='Alice Brown'
        for proof in result.evidence:
            EVAL['BASE']['validate_evidence'](proof,{source.chunk.id:source.chunk})
        return result.paths
    with NetworkXGraphStore() as nx, SQLiteGraphStore(tmp_path/'graph.sqlite3') as sql:
        assert run(nx)==run(sql)
