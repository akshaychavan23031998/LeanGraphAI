"""Measure validated dispatch overhead for 1000 deterministic tool requests."""
import argparse
from math import ceil
from statistics import median
from time import perf_counter
from leangraph_ai.tools import ToolSession, ToolError, create_registry


def benchmark(rounds=1000):
    if type(rounds) is not int or not 1<=rounds<=10000:
        raise ValueError('rounds must be in [1,10000]')
    registry=create_registry()
    samples=[]; direct=[]
    for n in range(rounds):
        args={'operation':'multiply','left':n,'right':2}
        handler=registry.get('calculate').handler
        start=perf_counter(); expected=handler(**args); direct.append((perf_counter()-start)*1000)
        # One session per request; budget counts actual attempts, not benchmark iterations.
        start=perf_counter()
        session=ToolSession(registry,allowed=('calculate',),max_calls=1)
        result=session.execute('calculate',args)
        samples.append((perf_counter()-start)*1000)
        assert result.status=='ok' and result.output==expected=={'value':n*2}
    rejected=0
    for raw in ('{}','null','{"name":"shell","arguments":{}}',
                '{"name":"calculate","arguments":{"operation":"add","left":true,"right":1}}'):
        try:
            ToolSession(registry,allowed=('calculate',)).execute_json(raw)
        except ToolError:
            rejected+=1
    assert rejected==4
    for label,values in [('Direct arithmetic',direct),('Validated session and dispatch',samples)]:
        ordered=sorted(values)
        print(f'{label}: requests={len(values)} median_ms={median(values):.6f} p95_ms={ordered[ceil(.95*len(values))-1]:.6f}')
    print(f'PASS: {rounds} verified outputs; {rejected}/4 invalid calls rejected; model calls=0; tokens=0')
    print('Includes session construction and dispatch; excludes PDF/model/index initialization.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rounds',type=int,default=1000)
    benchmark(parser.parse_args().rounds)
