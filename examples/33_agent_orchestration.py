"""Deterministic multi-step planning, explicit fallback and optional BYOM preview."""
import argparse
from leangraph_ai.agents import Action, AgentConfig, AgentEngine, Plan, Step
from leangraph_ai.tools import create_registry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-llm',action='store_true')
    parser.add_argument('--execute-proposal',action='store_true')
    parser.add_argument('--model',choices=('qwen2.5-coder:1.5b','qwen2.5-coder:3b'),default='qwen2.5-coder:1.5b')
    parser.add_argument('--question',default='Please work out the product of 17 and 4.')
    args=parser.parse_args()
    if args.execute_proposal and not args.with_llm:
        parser.error('--execute-proposal requires --with-llm')
    agent=AgentEngine(create_registry(),allowed=('calculate',))
    r=agent.run('Multiply 6 by 7 then multiply previous result by 2')
    assert r.status=='completed' and r.outputs['step_2']=={'value':84}
    print('Dependent arithmetic:',r.outputs,'calls=',r.tool_calls)
    plan=Plan((Step('recover',Action.create('calculate',operation='divide',left=1,right=0),
                    Action.create('calculate',operation='add',left=2,right=3)),))
    r=agent.run(plan)
    assert r.status=='completed' and r.replans==1 and r.outputs['recover']=={'value':5}
    print('Explicit fallback:',r.outputs,'replans=',r.replans)
    r=agent.run('Multiply 6 by 7 then multiply 6 by 7')
    assert r.status=='loop' and r.tool_calls==1
    print('Loop protection:',r.status,'calls=',r.tool_calls)
    print('PASS: deterministic planning, data dependency, recovery and loop guard; LLM calls=0; tokens=0')
    if args.with_llm:
        from leangraph_ai.config import GenerationConfig
        from leangraph_ai.models import ModelRegistry, ModelRegistration, OllamaProvider
        models=ModelRegistry()
        models.add_provider(OllamaProvider(GenerationConfig(default_model=args.model,allow_cloud=False)))
        models.register(ModelRegistration(name=args.model,role='fast'),verify_installed=False)
        agent=AgentEngine(create_registry(),allowed=('calculate',),model_registry=models,
            config=AgentConfig(allow_model_planning=True,execute_model_proposals=args.execute_proposal,
                               max_elapsed_ms=180000))
        r=agent.run(args.question)
        print('Optional model:',r.status,'proposal=',r.proposal,'outputs=',r.outputs,
              'proposal attempts=',r.planning_calls,'reported tokens=',r.planning_tokens,
              'usage known=',r.planning_usage_known)


if __name__=='__main__': main()
