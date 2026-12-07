"""The paired benchmark keeps the committed target annotations immutable."""
from pathlib import Path
from runpy import run_path
from dataclasses import replace
import pytest
from leangraph_ai.extraction import ExtractionRequest, SourceSpan
from leangraph_ai.graph import GraphEvidence
from test_graph_ingestion import processed

EVAL = run_path(str(Path(__file__).resolve().parents[1]/'examples'/'27_pdf_resolution_evaluation.py'))


def test_target_checklist():
    expected = EVAL['EXPECTED']
    assert len(expected) == 18
    summary = EVAL['summarize'](expected | EVAL['REVIEWED_EXTRA'])
    assert summary['recall'] == 1 and not summary['missed']
    assert summary['extra'] == EVAL['REVIEWED_EXTRA']


def test_provenance_validation():
    chunk = processed().chunks[0]
    evidence = ExtractionRequest(chunk).build_evidence(SourceSpan(0,8))
    EVAL['validate_evidence'](evidence,{chunk.id:chunk})
    for changed in (replace(evidence.citation,filename='other.pdf'),
                    replace(evidence.citation,start_char=evidence.citation.start_char+1,
                            end_char=evidence.citation.end_char+1)):
        with pytest.raises(AssertionError):
            EVAL['validate_evidence'](GraphEvidence(changed,evidence.text),{chunk.id:chunk})


def test_missing_corpus(tmp_path):
    with pytest.raises(FileNotFoundError):
        EVAL['evaluate'](tmp_path)
