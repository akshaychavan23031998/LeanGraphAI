"""Compare direct tool sessions and agent orchestration for identical arithmetic."""
import argparse
from statistics import median
from time import perf_counter
from leangraph_ai.agents import AgentEngine
from leangraph_ai.tools import ToolSession, create_registry


def measure(rounds):
    if type(rounds) is not int or not 1<=rounds<=10000: raise ValueError('rounds must be 1–10000')
    registry=create_registry()
    agent=AgentEngine(registry,allowed=('calculate',))
    direct=[]; routed=[]
    for i in range(rounds):
        # Alternate order to reduce systematic warmup bias.
        for mode in (('direct','agent') if i%2==0 else ('agent','direct')):
            start=perf_counter()
            if mode=='direct':
                s=ToolSession(registry,allowed=('calculate',),max_calls=2)
                first=s.execute('calculate',{'operation':'multiply','left':6,'right':7})
                second=s.execute('calculate',{'operation':'multiply','left':first.output['value'],'right':2})
                assert first.status==second.status=='ok' and second.output=={'value':84} and s.calls==2
                direct.append((perf_counter()-start)*1000)
            else:
                r=agent.run('Multiply 6 by 7 then multiply previous result by 2')
                assert r.status=='completed' and r.outputs['step_2']=={'value':84} and r.tool_calls==2
                assert r.planning_calls==r.planning_tokens==0
                routed.append((perf_counter()-start)*1000)
    for name,values in [('Direct two-call session',direct),('Agent two-step orchestration',routed)]:
        values.sort(); print(f'{name}: requests={rounds}; median_ms={median(values):.6f}; p95_ms={values[(95*len(values)+99)//100-1]:.6f}')
    print(f'PASS: {2*rounds} verified requests; {4*rounds} tool calls; zero LLM calls and tokens.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,default=1000)
    measure(parser.parse_args().rounds)
