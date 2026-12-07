"""Run multi-step agents against the existing six-PDF development corpus."""
if __name__=='__main__':
    from hybrid_cli_isolation import isolate_cli
    isolate_cli()

import argparse
from pathlib import Path
from runpy import run_path
from leangraph_ai.agents import Action, AgentEngine, Plan, Step
from leangraph_ai.tools import create_registry


def demonstrate(engine):
    agent=AgentEngine(create_registry(engine),allowed=('calculate','list_documents','ask_documents'))
    r=agent.run('How many indexed documents? then multiply previous result by 7')
    assert r.status=='completed' and len(r.outputs['step_1']['documents'])==6
    assert r.outputs['step_2']=={'value':42} and r.tool_calls==2
    print('Document count -> calculator:',len(r.outputs['step_1']['documents']),'->',r.outputs['step_2']['value'])
    r=agent.run('Who maintains the embedding model used by Cedar Search? then Who is the machine learning lead? then multiply 6 by 7')
    assert r.status=='completed' and r.tool_calls==3
    for step_id in ('step_1','step_2'):
        data=r.outputs[step_id]
        assert data['answer'].casefold()=='dev sen' and data['citations']
        print(step_id,data['answer'],'citations=',len(data['citations']),'paths=',len(data['paths']))
    assert r.outputs['step_3']=={'value':42}
    print('Combined metrics:',r.document_metrics)
    assert r.document_metrics['llm_calls']==r.document_metrics['tokens']==0
    assert r.planning_calls==r.planning_tokens==0
    r=agent.run('Who is the finance director? then multiply 6 by 7')
    assert r.status=='unresolved' and r.tool_calls==1
    print('Missing fact stops dependent task:',r.status,'calls=',r.tool_calls)
    question='Who maintains the embedding model used by Cedar Search?'
    p=Plan((Step('maintainer',Action.create('ask_documents',question=question,mode='vector'),
                  Action.create('ask_documents',question=question,mode='graph')),))
    r=agent.run(p)
    assert r.status=='completed' and r.outputs['maintainer']['answer'].casefold()=='dev sen'
    assert r.outputs['maintainer']['citations'] and r.replans in (0,1)
    print('Explicit vector-to-graph recovery:',r.outputs['maintainer']['answer'],'replans=',r.replans,'calls=',r.tool_calls)
    assert r.document_metrics['llm_calls']==r.document_metrics['tokens']==0
    print('PASS: four agent tasks; source citations retained; no generative calls.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    args=parser.parse_args()
    demo=run_path(str(Path(__file__).with_name('30_hybrid_graphrag.py')))
    with demo['build_system'](args.root,cache_enabled=False) as engine:
        demonstrate(engine)


if __name__=='__main__': main()
