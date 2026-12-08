"""Runnable local SDK example; use a NEW, isolated workspace.

Run a .py file through Python (not Python statements in PowerShell).
No generation, history persistence, model downloads or web server needed.
"""
import argparse
from hashlib import sha256
import json
from multiprocessing import freeze_support
from pathlib import Path
import sys

from leangraph_ai import LeanGraphAI, SDKError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True, help='New or empty demo workspace directory')
    parser.add_argument('--pdf', type=Path, nargs='+', default=[], help='Local PDFs to index atomically')
    parser.add_argument('--question', default='Who is the project owner?')
    parser.add_argument('--expect-answer', help='Optional expected factual value for a smoke test')
    args = parser.parse_args()
    if args.workspace.exists() and (not args.workspace.is_dir() or any(args.workspace.iterdir())):
        parser.error('Use a new or empty demo workspace, not your original application workspace.')
    try:
        with LeanGraphAI(args.workspace) as sdk:
            if args.pdf:
                sdk.ingest_many(args.pdf)
            answer = sdk.ask(args.question, mode='auto', allow_generation=False, save_history=False)
            search = sdk.search(args.question, mode='vector')
            graph = sdk.graph_stats()
            overview = sdk.inspect_overview()
            tool = sdk.execute_tool('calculate', {'operation':'multiply','left':6,'right':7})
            agent = sdk.run_agent('Multiply 6 by 7 then multiply previous result by 2')
            source_verified = all(sha256(sdk.read_source(c.document_id,c.content_hash)).hexdigest()==c.content_hash for c in answer.citations)
            # Print summaries and citation metadata, not retrieved PDF passages.
            summary = {
                'status':sdk.status().to_dict(),
                'documents':len(overview.documents),
                'answer':answer.answer,
                'answer_status':answer.status,
                'reason':answer.reason,
                'workspace_revision':answer.workspace_revision,
                'selected_route':answer.selected_route,
                'llm_calls':answer.llm_calls,
                'tokens':answer.tokens,
                'citations':[c.to_dict() for c in answer.citations],
                'cited_sources_verified':bool(answer.citations) and source_verified,
                'retrieval_evidence_count':len(search.retrieval.evidence) if search.retrieval is not None else 0,
                'graph':graph.to_dict(),
                'tool':tool.output,
                'agent':agent.outputs,
                'saved_history_count':len(sdk.chat_history()),
            }
            passed = (tool.status=='ok' and tool.output=={'value':42}
                      and agent.status=='completed' and agent.outputs.get('step_2')=={'value':84}
                      and answer.llm_calls==answer.tokens==0 and not sdk.chat_history())
            if args.expect_answer is not None:
                passed = (passed and answer.status=='answered'
                          and answer.answer.strip().casefold()==args.expect_answer.strip().casefold()
                          and bool(answer.citations) and source_verified
                          and search.retrieval is not None and bool(search.retrieval.evidence))
            summary['smoke_test_passed'] = passed
        # The workspace persists, but its worker and ownership lock are closed.
        print(json.dumps(summary, indent=2, ensure_ascii=True, allow_nan=False))
        return 0 if passed else 2
    except SDKError as exc:
        print(f'SDK error ({exc.code}): {exc}',file=sys.stderr)
        return 1


if __name__ == '__main__':
    freeze_support()
    raise SystemExit(main())
