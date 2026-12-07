"""Bounded, read-only task orchestration over the Project 9 tool registry.

Registered handlers are trusted Python code. Limits are cooperative, not a sandbox.
"""
from dataclasses import dataclass
import json
import re
from threading import Lock
from time import perf_counter

from leangraph_ai.tools import ToolRegistry, ToolSession, ToolError, propose_call


class AgentError(ToolError):
    """Invalid task or execution configuration."""


def _integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise AgentError(f'Invalid {name}.')


def _json(value):
    try:
        return json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                          separators=(',', ':'))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise AgentError('Invalid JSON value.') from exc


@dataclass(frozen=True, slots=True)
class AgentConfig:
    max_steps: int = 8
    max_tool_calls: int = 8
    max_replans: int = 2
    max_elapsed_ms: int = 30000
    max_trace_bytes: int = 262144
    max_tool_output_bytes: int = 65536
    allow_model_planning: bool = False
    execute_model_proposals: bool = False
    max_planning_tokens: int = 4096

    def __post_init__(self):
        for name, low, high in [('max_steps',1,32), ('max_tool_calls',1,32),
                                ('max_replans',0,8), ('max_elapsed_ms',1,600000),
                                ('max_trace_bytes',1024,1048576),
                                ('max_tool_output_bytes',128,1048576),
                                ('max_planning_tokens',1,8192)]:
            _integer(getattr(self,name),name,low,high)
        for name in ('allow_model_planning','execute_model_proposals'):
            if type(getattr(self,name)) is not bool:
                raise AgentError(f'Invalid {name}.')
        if self.execute_model_proposals and not self.allow_model_planning:
            raise AgentError('Model execution requires model planning opt-in.')


@dataclass(frozen=True, slots=True)
class OutputRef:
    """Reference an earlier successful step's top-level output field."""
    step_id: str
    field: str
    count: bool = False

    def __post_init__(self):
        for value in (self.step_id,self.field):
            if not isinstance(value,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',value):
                raise AgentError('Invalid output reference.')
        if type(self.count) is not bool:
            raise AgentError('Invalid count flag.')


@dataclass(frozen=True, slots=True)
class Action:
    name: str
    arguments: tuple[tuple[str, object], ...] = ()

    def __post_init__(self):
        if not isinstance(self.name,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',self.name):
            raise AgentError('Invalid action name.')
        if not isinstance(self.arguments,tuple) or len(self.arguments)>16:
            raise AgentError('Expected immutable bounded arguments.')
        seen=set()
        for pair in self.arguments:
            if not isinstance(pair,tuple) or len(pair)!=2:
                raise AgentError('Invalid argument pair.')
            key,value=pair
            if not isinstance(key,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',key) or key in seen:
                raise AgentError('Invalid or duplicate argument key.')
            seen.add(key)
            if isinstance(value,OutputRef):
                continue
            if type(value) not in (str,int,float,bool) or (isinstance(value,str) and len(value)>8192):
                raise AgentError('Only bounded scalar arguments or references are supported.')
            if len(_json(value))>65536:
                raise AgentError('Argument size exceeded.')

    @classmethod
    def create(cls,name,**arguments):
        return cls(name,tuple(sorted(arguments.items())))


@dataclass(frozen=True, slots=True)
class Step:
    step_id: str
    action: Action
    fallback: Action | None = None

    def __post_init__(self):
        if not isinstance(self.step_id,str) or not re.fullmatch(r'[a-z][a-z0-9_]{0,63}',self.step_id):
            raise AgentError('Invalid step identifier.')
        if not isinstance(self.action,Action) or (self.fallback is not None and not isinstance(self.fallback,Action)):
            raise AgentError('Invalid step action.')


@dataclass(frozen=True, slots=True)
class Plan:
    steps: tuple[Step,...]

    def __post_init__(self):
        if not isinstance(self.steps,tuple) or not 1<=len(self.steps)<=32:
            raise AgentError('Expected 1–32 immutable steps.')
        seen=set()
        for step in self.steps:
            if not isinstance(step,Step) or step.step_id in seen:
                raise AgentError('Duplicate or invalid step.')
            for action in (step.action,step.fallback):
                if action is not None:
                    for _,value in action.arguments:
                        if isinstance(value,OutputRef) and value.step_id not in seen:
                            raise AgentError('Reference must point to an earlier step.')
            seen.add(step.step_id)


@dataclass(frozen=True, slots=True)
class Observation:
    step_id: str
    tool: str
    status: str
    output_json: str | None
    elapsed_ms: float
    fallback: bool = False

    @property
    def output(self):
        return json.loads(self.output_json) if self.output_json is not None else None


@dataclass(frozen=True, slots=True)
class AgentResult:
    status: str
    reason: str
    observations: tuple[Observation,...] = ()
    tool_calls: int = 0
    replans: int = 0
    planning_calls: int = 0
    planning_tokens: int = 0
    elapsed_ms: float = 0.0
    proposal: str | None = None
    planning_usage_known: bool = True

    @property
    def outputs(self):
        return {o.step_id:o.output for o in self.observations if o.status=='ok'}

    @property
    def document_metrics(self):
        totals={}
        for obs in self.observations:
            if obs.tool!='ask_documents':
                continue
            data=obs.output
            if isinstance(data,dict) and isinstance(data.get('metrics'),dict):
                for key,value in data['metrics'].items():
                    if type(value) is int and value>=0:
                        totals[key]=totals.get(key,0)+value
        return totals


_NUMBER=r'-?(?:\d{1,15})(?:\.\d{1,12})?'


def deterministic_plan(task):
    """Recognize explicit commands; split only the documented ' then ' syntax.

    All clauses must be supported. Never partially execute an unknown task.
    """
    if not isinstance(task,str) or not task.strip() or len(task)>1024:
        raise AgentError('Invalid task.')
    clauses=re.split(r'\s+then\s+',task.strip(),flags=re.I)
    if len(clauses)>32:
        raise AgentError('Too many clauses.')
    steps=[]
    for i,clause in enumerate(clauses,1):
        text=clause.strip(); command=text.rstrip('.').strip()
        if re.fullmatch(r'(?:list|show) (?:indexed )?documents',command,re.I):
            action=Action.create('list_documents')
        elif re.fullmatch(r'how many (?:indexed )?documents\??',command,re.I):
            action=Action.create('list_documents')
        else:
            m=re.fullmatch(rf'(add|subtract|multiply|divide) ({_NUMBER}) (and|from|by) ({_NUMBER})',command,re.I)
            if m:
                op,a,join,b=m.groups(); op=op.lower(); join=join.lower()
                if join!={'add':'and','subtract':'from','multiply':'by','divide':'by'}[op]:
                    return None
                left,right=(float(v) if '.' in v else int(v) for v in (a,b))
                if op=='subtract': left,right=right,left
                action=Action.create('calculate',operation=op,left=left,right=right)
            elif steps and (m:=re.fullmatch(rf'multiply (?:the )?(?:previous )?result by ({_NUMBER})',command,re.I)):
                v=m.group(1); previous=steps[-1]
                if previous.action.name=='list_documents':
                    ref=OutputRef(previous.step_id,'documents',count=True)
                elif previous.action.name=='calculate':
                    ref=OutputRef(previous.step_id,'value')
                else:
                    return None
                action=Action.create('calculate',operation='multiply',left=ref,right=float(v) if '.' in v else int(v))
            elif text.endswith('?') and re.match(r'^(who|what|which|when|where|how)\s',text,re.I):
                action=Action.create('ask_documents',question=text,mode='auto')
            else:
                return None
        steps.append(Step(f'step_{i}',action))
    return Plan(tuple(steps))


class AgentEngine:
    """One active task per engine; fresh session and history per invocation."""
    def __init__(self, registry: ToolRegistry, *, allowed: tuple[str,...],
                 config: AgentConfig | None=None, model_registry=None, resource_guard=None):
        self.config=config or AgentConfig()
        if not isinstance(self.config,AgentConfig):
            raise AgentError('Invalid agent configuration.')
        # Validate allowlist against the existing registry before accepting tasks.
        session=ToolSession(registry,allowed=allowed,max_calls=self.config.max_tool_calls,
                            max_output_bytes=self.config.max_tool_output_bytes)
        self.registry=registry; self.allowed=session.allowed
        self.model_registry=model_registry; self.resource_guard=resource_guard
        self._lock=Lock()

    def run(self, task: str | Plan):
        if not self._lock.acquire(blocking=False):
            return AgentResult('busy','An agent task is already active.')
        try:
            return self._run(task)
        finally:
            self._lock.release()

    def _run(self,task):
        start=perf_counter(); cfg=self.config
        session=ToolSession(self.registry,allowed=self.allowed,max_calls=cfg.max_tool_calls,
                            max_output_bytes=cfg.max_tool_output_bytes)
        trace=[]; memory={}; trace_bytes=0; replans=0; planning_calls=0; tokens=0; known=True
        executed=set()
        def elapsed(): return (perf_counter()-start)*1000
        def result(status,reason,proposal=None):
            return AgentResult(status,reason,tuple(trace),session.calls,replans,
                               planning_calls,tokens,elapsed(),proposal,known)
        plan=task if isinstance(task,Plan) else deterministic_plan(task)
        if plan is None:
            if not cfg.allow_model_planning or self.model_registry is None:
                return result('unsupported','No deterministic plan; model planning unavailable or disabled.')
            # One proposal attempt, no observations or tool output sent to the model.
            planning_calls=1
            try:
                p=propose_call(task,session,self.model_registry,enabled=True,resource_guard=self.resource_guard)
            except Exception:
                known=False
                return result('error','Model proposal failed; actual usage may be unknown.')
            tokens=p.tokens
            if type(tokens) is not int or tokens<0 or p.llm_calls!=1:
                known=False; tokens=0
                return result('error','Invalid model usage report.')
            if elapsed()>=cfg.max_elapsed_ms or tokens>cfg.max_planning_tokens:
                return result('budget','Planning time or reported token budget exceeded.')
            if p.status!='proposed' or p.raw is None:
                return result('unsupported','No valid model proposal.')
            if not cfg.execute_model_proposals:
                return result('approval_required','Validated proposal requires explicit execution opt-in.',p.raw)
            call=session.preview_json(p.raw)
            plan=Plan((Step('step_1',Action.create(call['name'],**call['arguments'])),))
        if len(plan.steps)>cfg.max_steps or len(plan.steps)>cfg.max_tool_calls:
            return result('budget','Plan exceeds step or minimum call budget.')
        # Validate every static argument and every tool before any dispatch.
        try:
            for step in plan.steps:
                for action in (step.action,step.fallback):
                    if action is None: continue
                    if action.name not in self.allowed: raise AgentError('Tool not allowed.')
                    spec=self.registry.get(action.name)
                    args=dict(action.arguments); params={p.name:p for p in spec.parameters}
                    if set(args)-set(params) or any(p.required and p.name not in args for p in spec.parameters):
                        raise AgentError('Invalid action arguments.')
                    for key,value in args.items():
                        if not isinstance(value,OutputRef): params[key].validate(value)
        except ToolError:
            return result('rejected','Plan failed tool or argument validation.')
        for step in plan.steps:
            for is_fallback,action in enumerate((step.action,step.fallback)):
                if action is None:
                    return result('unresolved','Step did not produce a usable result.')
                if elapsed()>=cfg.max_elapsed_ms or session.calls>=cfg.max_tool_calls:
                    return result('budget','Execution budget exhausted.')
                if is_fallback:
                    if replans>=cfg.max_replans: return result('budget','Replanning budget exhausted.')
                    replans+=1
                try:
                    args={}
                    for key,value in action.arguments:
                        if isinstance(value,OutputRef):
                            prior=memory[value.step_id]
                            value_data=prior[value.field]
                            if value.count:
                                if type(value_data) is not list: raise AgentError('Count requires list output.')
                                value_data=len(value_data)
                            value=value_data
                        args[key]=value
                    raw=_json({'name':action.name,'arguments':args})
                    session.preview_json(raw)
                except (ToolError,KeyError,TypeError):
                    return result('rejected','Invalid resolved arguments or unavailable output reference.')
                if raw in executed:
                    return result('loop','Repeated identical tool action blocked.')
                executed.add(raw)
                outcome=session.execute_json(raw)
                data=outcome.output
                status=outcome.status
                if status=='ok' and action.name=='ask_documents':
                    if not isinstance(data,dict): status='error'
                    elif data.get('status') in ('conflict','ambiguous','incomplete'): status=data['status']
                    elif data.get('status')!='answered': status='unresolved'
                    elif not data.get('citations'): status='error'
                obs=Observation(step.step_id,action.name,status,outcome.output_json,outcome.elapsed_ms,bool(is_fallback))
                size=len(_json({'step':obs.step_id,'tool':obs.tool,'status':obs.status,'output':obs.output_json,'elapsed':obs.elapsed_ms,'fallback':obs.fallback}))
                if trace_bytes+size>cfg.max_trace_bytes:
                    return result('budget','Trace budget exceeded; latest output discarded.')
                trace_bytes+=size; trace.append(obs)
                if elapsed()>=cfg.max_elapsed_ms:
                    return result('budget','Cooperative elapsed-time limit exceeded.')
                if status=='ok':
                    memory[step.step_id]=data
                    break
                # Conflicts never trigger fallback. Fallback is explicit and bounded.
                if status in ('conflict','ambiguous','incomplete'):
                    return result(status,'Conflicting, ambiguous or incomplete evidence; no fallback executed.')
                if action.name=='ask_documents':
                    # Never bypass a graph/auto abstention or a stale-source error.
                    alternate = dict(step.fallback.arguments) if step.fallback else {}
                    if (status!='unresolved' or args.get('mode')!='vector'
                            or step.fallback is None or step.fallback.name!='ask_documents'
                            or alternate.get('question')!=args.get('question')
                            or alternate.get('mode') not in ('graph','auto','hybrid')):
                        return result(status,'Document answer not supported; no unsafe fallback.')
                if is_fallback or step.fallback is None:
                    return result(status if status in ('error','unresolved') else 'error','Step failed or lacked support.')
        return result('completed','All planned steps produced usable results.')
