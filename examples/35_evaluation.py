"""Project 11 production evaluation. Local-only, cache disabled, no default LLM calls."""
if __name__=='__main__':
    from hybrid_cli_isolation import isolate_cli
    isolate_cli()

import argparse
import json
from pathlib import Path
from runpy import run_path

from leangraph_ai.evaluation import (Evaluator, load_dataset, RAGAdapter, ToolAdapter,
    AgentAdapter, ProposalAdapter, GenerationAdapter, EvaluationHistory, compare_runs, write_reports, write_comparison)
from leangraph_ai.tools import create_registry
from leangraph_ai.agents import AgentConfig, AgentEngine

PROJECT=Path(__file__).resolve().parents[1]
DATASETS=PROJECT/'datasets'/'project11'
SUITES={'development':'cedar_development','new_questions':'cedar_new_questions',
        'transfer':'iris_transfer','tools':'cedar_tools_agents','models':'optional_models'}
MODES=('vector','graph','hybrid','auto')
ALLOWED=('calculate','list_documents','ask_documents')


def adapters_for(engine,suite):
    if suite=='tools':
        registry=create_registry(engine)
        return {'tool':ToolAdapter(registry,allowed=ALLOWED,chunks=engine.chunks),
                'agent':AgentAdapter(AgentEngine(registry,allowed=ALLOWED),engine.chunks)}
    adapter=RAGAdapter(engine)
    return {m:adapter for m in MODES}


def run_suite(suite,root,*,rounds=1,k=5,model=None,model_registry=None,build=None,sample_memory=True):
    ds=load_dataset(DATASETS/f'{SUITES[suite]}.json')
    if suite=='models':
        if model_registry is None: raise ValueError('Explicit model registry required.')
        reg=create_registry()
        agent=AgentEngine(reg,allowed=('calculate',),config=AgentConfig(
            allow_model_planning=True,execute_model_proposals=True,max_elapsed_ms=180000),model_registry=model_registry)
        return Evaluator().run(ds,{'proposal':ProposalAdapter(model_registry),'generation':GenerationAdapter(model_registry),'agent':AgentAdapter(agent)},rounds=rounds,k=k,sample_memory=sample_memory,profile='local_'+model.replace(':','_').replace('.','_') if model else 'explicit_byom')
    if suite=='transfer': root=DATASETS/'transfer_pdfs'
    ds.verify_files(root)
    builder=build or run_path(str(PROJECT/'examples'/'30_hybrid_graphrag.py'))['build_system']
    # Novel corpus uses ONLY default extraction rules, not the Cedar vocabulary.
    custom={'files':tuple(f.filename for f in ds.corpus),'vocabulary':()} if suite=='transfer' else {}
    with builder(root,cache_enabled=False,**custom) as engine:
        # Verify that the index actually used the manifest content, after indexing.
        actual={(d.filename,d.content_hash) for d in engine.snapshot.documents}
        if actual!={(f.filename,f.sha256) for f in ds.corpus}:
            raise ValueError('Active corpus differs from evaluation manifest.')
        report=Evaluator().run(ds,adapters_for(engine,suite),rounds=rounds,k=k,sample_memory=sample_memory,
                               profile='diagnostic_custom_builder' if build is not None else 'deterministic')
    return report


def print_report(report):
    print('Evaluation:',report['dataset_id'],report['split'],'profile=',report['profile'])
    for route,s in report['summary'].items():
        print(route,json.dumps(s,sort_keys=True,allow_nan=False))
    print('Boundary-sampled process RSS bytes:',report['sampled_rss_bytes'])
    print('Trace events:',len(report['trace']['events']),'dropped:',report['trace']['dropped_events'])
    print('Every round scored. Source hits are not answers; exact-match errors are not general hallucination judgments.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=('all',*SUITES),default='all')
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    parser.add_argument('--output',type=Path,default=Path('data/evaluation'))
    parser.add_argument('--rounds',type=int,default=1)
    parser.add_argument('--k',type=int,default=5)
    parser.add_argument('--compare-latest',action='store_true')
    parser.add_argument('--fail-on-regression',action='store_true')
    parser.add_argument('--model',choices=('qwen2.5-coder:1.5b','qwen2.5-coder:3b'))
    parser.add_argument('--allow-local-model',action='store_true')
    args=parser.parse_args()
    if not 1<=args.rounds<=20 or not 1<=args.k<=100: parser.error('Invalid rounds or cutoff.')
    if args.fail_on_regression and not args.compare_latest: parser.error('Regression failure requires comparison.')
    models=None
    if args.suite=='models':
        if not args.allow_local_model or args.model is None: parser.error('Models suite requires explicit --allow-local-model and --model.')
        if args.rounds>3: parser.error('Model suite is limited to 3 rounds.')
        from leangraph_ai.models import ModelRegistry, ModelRegistration, OllamaProvider
        from leangraph_ai.config import GenerationConfig
        models=ModelRegistry()
        models.add_provider(OllamaProvider(GenerationConfig(allow_cloud=False,keep_alive=0,num_threads=2,
            context_length=4096,max_output_tokens=256)))
        models.register(ModelRegistration(name=args.model,role='fast'),verify_installed=True)
    elif args.model or args.allow_local_model: parser.error('Model flags are only valid with --suite models.')
    history=EvaluationHistory(args.output/'history.sqlite3')
    suites=('development','new_questions','transfer','tools') if args.suite=='all' else (args.suite,)
    regression=False
    execution_failure=False
    for suite in suites:
        report=run_suite(suite,args.root,rounds=args.rounds,k=args.k,model=args.model,model_registry=models)
        print_report(report)
        if args.compare_latest:
            previous=None
            for run_id in history.list(dataset_fingerprint=report['dataset_fingerprint']):
                old=history.get(run_id)
                if old and old['rounds']==report['rounds'] and old['k']==report['k'] and old['profile']==report['profile'] and set(old['summary'])==set(report['summary']):
                    previous=old; break
            if previous is None:
                print('No comparable previous run; establishing baseline.')
            else:
                comparison=compare_runs(previous,report); print('Regression comparison:',json.dumps(comparison))
                regression |= comparison['regression']
                print('Saved comparison:',write_comparison(comparison,args.output/'reports'))
        history.save(report)
        paths=write_reports(report,args.output/'reports')
        print('Saved local report:',paths[0]); print('Saved Markdown report:',paths[1])
        execution_failure |= any(s['outcomes'].get('execution_error',0)>0 for s in report['summary'].values())
        if suite!='models':
            # Count unknown model usage as a failed verification, not zero.
            for summary in report['summary'].values():
                for key in ('llm_calls','tokens'):
                    entry=summary['counters'].get(key)
                    if not entry or entry['known_sum'] or entry['unknown_requests']:
                        print('WARNING: zero model usage could not be established for every request.')
                        execution_failure=True
    if execution_failure: raise SystemExit(1)
    if regression and args.fail_on_regression: raise SystemExit(2)


if __name__=='__main__': main()
