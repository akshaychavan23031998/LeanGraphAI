"""Benchmark the actual app graph and vector runtime, with fallback off versus on.

Run from project root with locked local dependencies and cached MiniLM.
Never modifies the user's live application workspace.
"""
import argparse
import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

# Spawned worker inherits these; avoid external model downloads.
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['ANONYMIZED_TELEMETRY']='False'


def main():
    from apps.backend.inspector_benchmark import DATASETS, SUITES
    from apps.backend.workspace import Worker
    from leangraph_ai.evaluation import load_dataset, write_reports, write_comparison

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=(*SUITES,'all'),default='transfer')
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--output',type=Path,default=Path('data/evaluation/project12_app'))
    parser.add_argument('--rounds',type=int,default=1,choices=range(1,6))
    parser.add_argument('--fail-on-regression',action='store_true')
    args=parser.parse_args()
    suites=tuple(SUITES) if args.suite=='all' else (args.suite,)
    failed=False
    regression=False
    for suite in suites:
        dataset=load_dataset(DATASETS/f'{SUITES[suite]}.json')
        root=(DATASETS/'transfer_pdfs' if suite=='transfer' else args.root).resolve()
        dataset.verify_files(root)
        entries=[{'id':uuid4().hex,'filename':f.filename,'path':str(root/f.filename),'sha256':f.sha256} for f in dataset.corpus]
        with tempfile.TemporaryDirectory(prefix='leangraph-app-benchmark-') as scratch:
            worker=Worker(scratch,entries,timeout=900)
            try:
                result=worker.call('inspector_benchmark',{'suite':suite,'rounds':args.rounds})
            finally:
                worker.close()
        output=args.output/suite/result['reports']['fallback_on']['run_id']
        output.mkdir(parents=True,exist_ok=False)
        for arm,report in result['reports'].items():
            write_reports(report,output/arm)
            for route,summary in report['summary'].items():
                print(suite,arm,route,json.dumps(summary,sort_keys=True,allow_nan=False))
                failed |= bool(summary['outcomes'].get('execution_error',0) or summary['outcomes'].get('invalid_provenance',0))
                for key in ('llm_calls','tokens'):
                    counter=summary['counters'].get(key)
                    failed |= not counter or bool(counter['known_sum'] or counter['unknown_requests'])
        write_comparison(result['comparison'],output)
        (output/'comparison_bundle.json').write_text(json.dumps(result,indent=2,ensure_ascii=True,allow_nan=False),encoding='utf-8')
        regression |= result['comparison']['regression']
        print('Saved benchmark:',output)
        print('Comparison:',json.dumps(result['comparison'],allow_nan=False))
    if failed:
        raise SystemExit(1)
    if regression and args.fail_on_regression:
        raise SystemExit(2)


if __name__=='__main__':
    main()
