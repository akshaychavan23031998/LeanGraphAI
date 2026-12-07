from pathlib import Path
from runpy import run_path
import pytest
from leangraph_ai.hybrid import HybridResult

BENCH=run_path(str(Path(__file__).resolve().parents[1]/'benchmarks/benchmark_hybrid_graphrag.py'))


def test_cases():
    cases=BENCH['CASES']
    assert len(cases)==23 and len({c.question for c in cases})==23
    assert sum(c.expected is not None for c in cases)==17
    assert sum(c.kind=='retrieval' for c in cases)==2


@pytest.mark.parametrize('status,answer,expected',[('answered','Mira Rao','correct_answer'),('answered','Wrong','wrong_answer'),('unresolved','Insufficient','missed_answer')])
def test_score(status,answer,expected):
    case=BENCH['CASES'][0]
    assert BENCH['score'](case,HybridResult(case.question,'auto',status,answer))==expected


def test_missing_pdfs(tmp_path):
    with pytest.raises(FileNotFoundError):
        with BENCH['DEMO']['build_system'](tmp_path): pass
