"""Adapters to existing Project 8–10 APIs. No automatic model execution."""
from math import isfinite
from .dataset import Page
from .engine import Prediction
from leangraph_ai.observability import clean_counters

DOCUMENT_COUNTERS=('embedding_calls','vector_queries','graph_searches','literal_scan_chunks')

def document_counters(value):
    return dict.fromkeys(DOCUMENT_COUNTERS,value)


def source_identity(c):
    # Display labels are not source identity. Match exact provenance fields.
    keys=('document_id','filename','page_number','document_version','content_hash','chunk_id','start_char','end_char')
    values=tuple(c[key] for key in keys)
    if any(type(values[i]) is not int for i in (2,3,6,7)) or any(type(values[i]) is not str for i in (0,1,4,5)):
        raise ValueError('Invalid citation identity types.')
    return values


def check_sources(evidence, citations, chunks):
    """Independent exact text + source identity check, not semantic entailment."""
    valid={}; pages=[]; invalid=0
    for item in evidence:
        try:
            c=item['citation']; chunk=chunks[c['chunk_id']]
            identity=source_identity(c)
            if identity[:5] != (chunk.document_id,chunk.filename,chunk.page_number,chunk.document_version,chunk.content_hash):
                raise ValueError('Wrong source.')
            start,end=c['start_char'],c['end_char']
            if type(start) is not int or type(end) is not int:
                raise ValueError('Invalid offsets.')
            a,b=start-chunk.start_char,end-chunk.start_char
            if not 0<=a<b<=len(chunk.text) or chunk.text[a:b]!=item['text']:
                raise ValueError('Wrong source text.')
            p=Page(c['filename'],c['page_number'])
            pages.append(p); valid[identity]=p
        except (KeyError,TypeError,ValueError,AttributeError): invalid+=1
    support=[]
    for c in citations:
        try: support.append(valid[source_identity(c)])
        except (KeyError,TypeError,ValueError): pass
    return tuple(pages),tuple(support),len(citations),len(support),invalid


def _document_prediction(data,chunks,*,tool=None,counters=None):
    pages,support,total,nvalid,invalid=check_sources(data['evidence'],data['citations'],chunks)
    return Prediction(data['status'],data['answer'] if data['status']=='answered' else None,
                      pages,support,total,nvalid,invalid,tool,counters or data['metrics'])


class RAGAdapter:
    def __init__(self,engine): self.engine=engine
    def __call__(self,case,route):
        from dataclasses import asdict
        result=self.engine.ask(case.task,mode=route,allow_generation=False)
        self.engine._check()
        counters={key:getattr(result,key) for key in ('embedding_calls','vector_queries','graph_searches',
                    'graph_expansions','graph_edges_examined','literal_scan_chunks','llm_calls','tokens')}
        return _document_prediction({'status':result.status,'answer':result.answer,
                                     'evidence':[asdict(e) for e in result.evidence],
                                     'citations':[asdict(c) for c in result.citations],'metrics':counters},self.engine.chunks)


class ToolAdapter:
    def __init__(self,registry,*,allowed=('calculate',),chunks=None):
        self.registry=registry; self.allowed=allowed; self.chunks=chunks or {}
    def __call__(self,case,route):
        from leangraph_ai.tools import ToolSession, ToolError
        session=ToolSession(self.registry,allowed=self.allowed)
        try: r=session.execute_json(case.task)
        except ToolError: return Prediction('rejected',counters={**document_counters(0),'tool_calls':session.calls,'llm_calls':0,'tokens':0})
        counts={**document_counters(0),'tool_calls':session.calls,'llm_calls':0,'tokens':0}
        if r.status!='ok':
            if r.name=='ask_documents': counts.update(document_counters(None))
            return Prediction('tool_error',tool=r.name,counters=counts)
        data=r.output
        if r.name=='ask_documents':
            return _document_prediction(data,self.chunks,tool=r.name,counters={**counts,**data['metrics']})
        value=len(data['documents']) if r.name=='list_documents' else data['value']
        return Prediction('ok',value,tool=r.name,counters=counts)


class AgentAdapter:
    def __init__(self,engine,chunks=None): self.engine=engine; self.chunks=chunks or {}
    def __call__(self,case,route):
        r=self.engine.run(case.task)
        counts={**document_counters(0),**r.document_metrics,'tool_calls':r.tool_calls,'replans':r.replans,
                'planning_calls':r.planning_calls,'planning_tokens':r.planning_tokens if r.planning_usage_known else None}
        counts['llm_calls']=counts.get('llm_calls',0)+r.planning_calls if r.planning_usage_known else None
        counts['tokens']=counts.get('tokens',0)+r.planning_tokens if r.planning_usage_known else None
        clean_counters(counts)
        pages=[]; support=[]; total=valid=invalid=0
        for observation in r.observations:
            data=observation.output
            if observation.tool=='ask_documents' and (not isinstance(data,dict) or not isinstance(data.get('metrics'),dict)):
                counts.update(document_counters(None))
            if observation.tool=='ask_documents' and isinstance(data,dict) and 'evidence' in data:
                p,s,t,v,i=check_sources(data['evidence'],data['citations'],self.chunks)
                pages.extend(p); support.extend(s); total+=t; valid+=v; invalid+=i
        final=r.observations[-1] if r.observations else None
        value=None
        if r.status=='completed' and final is not None:
            data=final.output
            value=(data['answer'] if final.tool=='ask_documents' else len(data['documents']) if final.tool=='list_documents' else data['value'])
        return Prediction(r.status,value,tuple(pages),tuple(support),total,valid,invalid,
                          final.tool if final else None,counts)


class ProposalAdapter:
    """Opt-in model proposal evaluation: validate tool and arithmetic result.

    Only a local calculator session is allowed. No document contents enter the
    prompt. The proposed operation is executed only after strict validation.
    """
    def __init__(self,models): self.models=models
    def __call__(self,case,route):
        from leangraph_ai.tools import create_registry, ToolSession, propose_call
        session=ToolSession(create_registry(),allowed=('calculate',))
        p=propose_call(case.task,session,self.models,enabled=True)
        counts={'llm_calls':p.llm_calls,'tokens':p.tokens,'tool_calls':0}
        if p.status!='proposed': return Prediction(p.status,counters=counts)
        r=session.execute_json(p.raw); counts['tool_calls']=session.calls
        if r.status!='ok': return Prediction('tool_error',tool=r.name,counters=counts)
        return Prediction('proposed',r.output['value'],tool=r.name,counters=counts)


class GenerationAdapter:
    """Optional BYOM exact short-answer generation on public synthetic tasks."""
    def __init__(self,models): self.models=models
    def __call__(self,case,route):
        from leangraph_ai.models import ChatMessage, GenerationRequest
        from leangraph_ai.models.resources import ResourceGuard
        ResourceGuard().check()
        registration=self.models.select(role='fast')
        provider=self.models.get_provider(registration.provider)
        r=provider.generate(GenerationRequest([ChatMessage('system','Return only the requested short answer, no explanation.'),
                                               ChatMessage('user',case.task)],model=registration.name,
                                               temperature=0.0,context_length=4096,max_output_tokens=32))
        m=r.metrics
        counters={'llm_calls':m.generative_llm_calls,'tokens':m.total_tokens,
                  'prompt_tokens':m.prompt_tokens,'output_tokens':m.output_tokens}
        for source,key in (('generation_time_ms','generation_time_us'),('prompt_time_ms','prompt_time_us'),
                           ('load_time_ms','model_load_time_us'),('execution_time_ms','model_execution_time_us')):
            v=getattr(m,source,None)
            counters[key]=round(v*1000) if type(v) in (int,float) and isfinite(v) and 0<v<=10**9 else None
        return Prediction('answered',r.text,counters=counters)
