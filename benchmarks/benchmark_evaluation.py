"""Measure actual deterministic evaluation overhead (calculator + agent, no PDFs/models)."""
import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from leangraph_ai.evaluation import Case, Dataset, Evaluator, ToolAdapter, AgentAdapter
from leangraph_ai.tools import create_registry
from leangraph_ai.agents import AgentEngine


def benchmark(rounds):
    if type(rounds) is not int or not 1<=rounds<=1000: raise ValueError('Rounds must be in [1,1000].')
    reg=create_registry(); tool=ToolAdapter(reg); agent=AgentAdapter(AgentEngine(reg,allowed=('calculate',)))
    cases=tuple(Case(f't{i}','tool','answer','{"name":"calculate","arguments":{"operation":"multiply","left":6,"right":7}}',(42,),expected_tool='calculate',max_tool_calls=1) for i in range(rounds)) + tuple(Case(f'a{i}','agent','answer','Multiply 6 by 7 then multiply previous result by 2',(84,),expected_tool='calculate',max_tool_calls=2) for i in range(rounds))
    # Dataset has a deliberate 1000-case bound; benchmark batches of <=500 pairs.
    elapsed=[]; total=0; counts=0
    for start in range(0,rounds,500):
        batch=cases[start:min(start+500,rounds)]+cases[rounds+start:rounds+min(start+500,rounds)]
        ds=Dataset('arithmetic_bench','development',(),batch)
        t=perf_counter(); report=Evaluator().run(ds,{'tool':tool,'agent':agent},sample_memory=False)
        elapsed.append((perf_counter()-t)*1000)
        for route,s in report['summary'].items():
            assert s['pass_rate']==1 and s['counters']['llm_calls']=={'known_sum':0,'unknown_requests':0}
            assert s['counters']['tokens']=={'known_sum':0,'unknown_requests':0}
            total+=s['requests']; counts+=s['counters']['tool_calls']['known_sum']
            print(route,'requests=',s['requests'],'median_ms=',round(s['median_ms'],6),'p95_ms=',round(s['p95_ms'],6))
        assert report['trace']['dropped_events']==0
    assert total==rounds*2 and counts==rounds*3
    print(f'PASS: {total} scored requests, {counts} tool calls; no model usage; total evaluator wall ms={sum(elapsed):.3f}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--rounds',type=int,default=500); benchmark(p.parse_args().rounds)
