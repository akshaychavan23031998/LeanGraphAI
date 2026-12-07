"""Portable aggregate reports, with per-case outcomes but no source text."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import json
import os


def markdown(report):
    def pct(x): return 'N/A' if x is None else f'{100*x:.2f}%'
    lines=['# LeanGraphAI evaluation report','',f"Dataset: `{report['dataset_id']}` ({report['split']})",f"Run: `{report['run_id']}`; profile: `{report['profile']}`",
           f"Dataset fingerprint: `{report['dataset_fingerprint']}`",f"Corpus fingerprint: `{report['corpus_fingerprint']}`",
           f"Rounds: {report['rounds']}; evidence-page cutoff: {report['k']}",'',
           '| Route | Requests | Pass rate | Answer accuracy | Abstention accuracy | Retrieval hit rate | Citation validity | Median ms | P95 ms |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for route,s in report['summary'].items():
        lines.append(f"| {route} | {s['requests']} | {pct(s['pass_rate'])} | {pct(s['answer_accuracy'])} | {pct(s['abstention_accuracy'])} | {pct(s['retrieval_hit_rate'])} | {pct(s['citation_validity'])} | {s['median_ms']:.4f} | {s['p95_ms']:.4f} |")
    lines+=['','## Quality and resource counters','']
    for route,s in report['summary'].items():
        lines += [f'### {route}', '', f"Outcomes: `{json.dumps(s['outcomes'],sort_keys=True)}`", f"Evidence-page metrics: `{json.dumps(s['retrieval'],sort_keys=True)}`",f"Counters (known sums / unknown requests): `{json.dumps(s['counters'],sort_keys=True)}`", f"Provider-reported generation tokens/second: {s['generation_tokens_per_second'] if s['generation_tokens_per_second'] is not None else 'N/A'}",'']
    lines += ['## Individual outcomes','','| Case | Route | Round | Outcome | Elapsed ms |','|---|---|---:|---|---:|']
    for r in report['rows']:
        lines.append(f"| {r['case_id']} | {r['route']} | {r['round']+1} | {r['outcome']} | {r['elapsed_ms']:.4f} |")
    rss=report['sampled_rss_bytes']
    lines+=['',f"Maximum boundary-sampled process RSS: {'N/A' if rss is None else f'{rss/1048576:.2f} MiB'}.",'',
            '## Interpretation','', 'Exact-reference metrics are not general semantic correctness or hallucination judgments. Citation validity checks exact source provenance, not entailment. Evidence-page metrics use unique returned pages, not necessarily ranked vector results. Precision@k uses k as denominator. Source hits are not answers. Unknown counters are not zero. RSS excludes other processes (including Ollama) and can miss transient peaks. Synthetic transfer is not independent real-world held-out validation.']
    return '\n'.join(lines)+'\n'


def _atomic(path,text):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temp=None
    try:
        with NamedTemporaryFile(mode='w',encoding='utf-8',dir=path.parent,delete=False,newline='\n') as f:
            temp=Path(f.name); f.write(text)
        os.replace(temp,path)
    finally:
        if temp is not None: temp.unlink(missing_ok=True)


def write_reports(report,directory):
    directory=Path(directory); run=report['run_id']
    if len(run)!=32 or any(c not in '0123456789abcdef' for c in run): raise ValueError('Invalid run ID.')
    j,m=directory/f'{run}.json',directory/f'{run}.md'
    _atomic(j,json.dumps(report,indent=2,ensure_ascii=True,allow_nan=False)+'\n')
    _atomic(m,markdown(report))
    return j,m


def write_comparison(comparison,directory):
    run=comparison['current_run_id']
    if not isinstance(run,str) or len(run)!=32 or any(c not in '0123456789abcdef' for c in run):
        raise ValueError('Invalid comparison run ID.')
    path=Path(directory)/f'{run}_comparison.json'
    _atomic(path,json.dumps(comparison,indent=2,ensure_ascii=True,allow_nan=False)+'\n')
    return path
