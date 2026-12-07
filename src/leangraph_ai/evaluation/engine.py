"""Deterministic scoring and bounded evaluation runs; no LLM judge required."""
from dataclasses import asdict, dataclass, field
from math import ceil
from statistics import median
from time import perf_counter
from uuid import uuid4
from datetime import datetime, timezone
import unicodedata

from leangraph_ai.observability import TraceRecorder, clean_counters
from .dataset import ABSTENTIONS, Case, Dataset, Page, integer, identifier, scalar

ANSWERED = {'answered','completed','ok','proposed'}
EXECUTION_ERRORS = {'error','busy','invalid_result'}
ROUTES = {'vector','graph','hybrid','auto','tool','agent','proposal','generation'}


def normalize(value):
    return ' '.join(unicodedata.normalize('NFKC',value).casefold().split()).rstrip('.')


def equal_answer(actual, expected):
    if type(actual) is str and type(expected) is str:
        return normalize(actual)==normalize(expected)
    if type(actual) is bool or type(expected) is bool:
        return type(actual) is type(expected) and actual==expected
    return type(actual) in (int,float) and type(expected) in (int,float) and actual==expected


@dataclass(frozen=True, slots=True)
class Prediction:
    """Ephemeral adapter result. Raw value/pages are not persisted by the runner."""
    status: str
    value: object = None
    retrieved_pages: tuple[Page,...] = ()
    citation_pages: tuple[Page,...] = ()
    citations_total: int = 0
    citations_valid: int = 0
    invalid_evidence: int = 0
    tool: str | None = None
    counters: dict = field(default_factory=dict)

    def __post_init__(self):
        from .dataset import STATUSES
        if self.status not in STATUSES | EXECUTION_ERRORS:
            raise ValueError('Invalid prediction status.')
        if self.value is not None: scalar(self.value)
        for pages in (self.retrieved_pages,self.citation_pages):
            if type(pages) is not tuple or len(pages)>4096 or any(not isinstance(p,Page) for p in pages):
                raise ValueError('Invalid prediction pages.')
        integer(self.citations_total,0,4096); integer(self.citations_valid,0,self.citations_total)
        integer(self.invalid_evidence,0,4096)
        if len(self.citation_pages)!=self.citations_valid:
            raise ValueError('Each valid citation must have a page.')
        if self.tool is not None: identifier(self.tool)
        clean_counters(self.counters)


def retrieval_metrics(retrieved, relevant, k):
    """Unique ordered pages. Precision denominator is k, including unfilled slots.

    A fused-evidence order is not necessarily a similarity ranking; metrics
    describe returned evidence order. Annotation coverage is not exhaustive.
    """
    integer(k,1,100)
    gold=set(relevant)
    if not gold: return None
    ordered=list(dict.fromkeys(retrieved))[:k]
    hits=sum(p in gold for p in ordered)
    rr=next((1/i for i,p in enumerate(ordered,1) if p in gold),0.0)
    return {'precision_at_k':hits/k,'recall_at_k':hits/len(gold),'mrr_at_k':rr,'hit_at_k':int(hits>0)}


def score(case, prediction, *, k=5):
    p=prediction
    retrieval=retrieval_metrics(p.retrieved_pages,case.pages,k)
    valid_support=(p.citations_total>0 and p.citations_valid==p.citations_total
                   and p.invalid_evidence==0 and (not case.pages or bool(set(case.pages)&set(p.citation_pages))))
    if p.status in EXECUTION_ERRORS or (p.status=='tool_error' and p.status not in case.statuses):
        outcome='execution_error'
    elif p.invalid_evidence or p.citations_valid!=p.citations_total:
        outcome='invalid_provenance'
    elif case.expected_tool is not None and p.tool!=case.expected_tool:
        outcome='wrong_tool'
    elif case.max_tool_calls is not None and (p.counters.get('tool_calls') is None or p.counters['tool_calls']>case.max_tool_calls):
        outcome='call_budget_failure'
    elif case.kind=='retrieval':
        outcome='source_hit' if retrieval['hit_at_k'] else 'source_miss'
    elif case.kind=='status':
        if p.status in case.statuses:
            outcome='correct_abstention' if set(case.statuses)<=ABSTENTIONS else 'correct_status'
        elif p.status in ANSWERED and set(case.statuses)<=ABSTENTIONS:
            outcome='unsupported_answer'
        else: outcome='wrong_status'
    elif p.status not in ANSWERED:
        outcome='missed_answer'
    elif case.statuses and p.status not in case.statuses:
        outcome='wrong_status'
    elif not any(equal_answer(p.value,v) for v in case.expected):
        outcome='wrong_answer'
    elif case.require_citations and not valid_support:
        outcome='missing_support'
    else: outcome='correct_answer'
    return outcome,retrieval


PASS_OUTCOMES={'correct_answer','correct_abstention','correct_status','source_hit'}


def summarize(rows):
    from collections import Counter
    counts=dict(Counter(r['outcome'] for r in rows))
    n=len(rows)
    elapsed=sorted(r['elapsed_ms'] for r in rows)
    result={'requests':n,'outcomes':counts,'pass_rate':sum(counts.get(x,0) for x in PASS_OUTCOMES)/n,
            'median_ms':median(elapsed),'p95_ms':elapsed[ceil(.95*n)-1], 'max_ms':elapsed[-1]}
    for kind,name,outcome in [('answer','answer_accuracy','correct_answer'),('retrieval','retrieval_hit_rate','source_hit')]:
        subset=[r for r in rows if r['kind']==kind]
        result[name]=sum(r['outcome']==outcome for r in subset)/len(subset) if subset else None
    subset=[r for r in rows if r['abstention_case']]
    result['abstention_accuracy']=sum(r['outcome']=='correct_abstention' for r in subset)/len(subset) if subset else None
    total=sum(r['citations_total'] for r in rows); valid=sum(r['citations_valid'] for r in rows)
    result.update(citations_total=total,citations_valid=valid,citation_validity=valid/total if total else None)
    # Incorrect or unsupported answers are an exact-reference proxy, not general hallucination detection.
    result['wrong_or_unsupported_answers']=counts.get('wrong_answer',0)+counts.get('unsupported_answer',0)
    metrics=[r['retrieval'] for r in rows if r['retrieval'] is not None]
    result['retrieval']={key:sum(m[key] for m in metrics)/len(metrics) for key in metrics[0]} if metrics else None
    keys=sorted({key for r in rows for key in r['counters']})
    result['counters']={key:{'known_sum':sum(r['counters'].get(key) or 0 for r in rows),
                             'unknown_requests':sum(r['counters'].get(key) is None for r in rows)} for key in keys}
    timing=result['counters'].get('generation_time_us'); output=result['counters'].get('output_tokens')
    result['generation_tokens_per_second']=(output['known_sum']*1_000_000/timing['known_sum']
        if timing and output and not timing['unknown_requests'] and not output['unknown_requests'] and timing['known_sum']>0 else None)
    return result


class Evaluator:
    """Sequential runner. Every round is scored; failed adapters are not abstentions.

    Adapter is trusted callable (Case, route) -> Prediction. No raw data is
    persisted; case identifiers and dataset hash are included for comparison.
    """
    def run(self, dataset, adapters, *, rounds=1, k=5, sample_memory=True, profile='deterministic'):
        if not isinstance(dataset,Dataset): raise ValueError('Expected Dataset.')
        integer(rounds,1,20); integer(k,1,100); identifier(profile)
        if not isinstance(adapters,dict) or not adapters or set(adapters)-ROUTES or not all(callable(a) for a in adapters.values()):
            raise ValueError('Invalid route adapters.')
        targets={r:'rag' if r in ('vector','graph','hybrid','auto') else r for r in adapters}
        jobs=sum(c.target==t for t in targets.values() for c in dataset.cases)*rounds
        if not 1<=jobs<=10000 or any(not any(c.target==t for c in dataset.cases) for t in targets.values()):
            raise ValueError('Invalid evaluation work budget or empty route.')
        # A subset of targets may be intentionally evaluated (e.g. optional models).
        recorder=TraceRecorder(max_events=jobs+1,sample_memory=sample_memory)
        rows=[]
        with recorder.span('evaluation') as root:
            for r in range(rounds):
                for i,case in enumerate(dataset.cases):
                    routes=[route for route,t in targets.items() if t==case.target]
                    if routes:
                        offset=(r+i)%len(routes); routes=routes[offset:]+routes[:offset]
                    for route in routes:
                        with recorder.span(case.target,parent=root.span_id) as span:
                            start=perf_counter()
                            try:
                                p=adapters[route](case,route)
                                if not isinstance(p,Prediction): raise ValueError('Invalid adapter output.')
                                clean_counters(p.counters)
                                outcome,metrics=score(case,p,k=k)
                            except Exception:
                                # Unknown counters after failure; never retain exception text.
                                p=Prediction('error',counters={'llm_calls':None,'tokens':None})
                                outcome,metrics='execution_error',retrieval_metrics((),case.pages,k)
                            elapsed=(perf_counter()-start)*1000
                            span.record(p.counters,status='ok' if outcome in PASS_OUTCOMES else ('error' if outcome=='execution_error' else 'failed'))
                            rows.append({'case_id':case.case_id,'route':route,'round':r,'kind':case.kind,
                                         'abstention_case':case.kind=='status' and set(case.statuses)<=ABSTENTIONS,
                                         'status':p.status,'outcome':outcome,'elapsed_ms':elapsed,'retrieval':metrics,
                                         'citations_total':p.citations_total,'citations_valid':p.citations_valid,
                                         'invalid_evidence':p.invalid_evidence,'counters':dict(p.counters)})
        trace=recorder.snapshot()
        rss=[e[key] for e in trace['events'] for key in ('rss_start','rss_end') if e[key] is not None]
        return {'schema_version':1,'run_id':uuid4().hex,'created_at':datetime.now(timezone.utc).isoformat(),
                'profile':profile,'dataset_id':dataset.dataset_id,'dataset_fingerprint':dataset.fingerprint,'split':dataset.split,
                'corpus_fingerprint':dataset.corpus_fingerprint,'rounds':rounds,'k':k,'rows':rows,
                'summary':{route:summarize([x for x in rows if x['route']==route]) for route in adapters},
                'trace':trace,'sampled_rss_bytes':max(rss) if rss else None}
