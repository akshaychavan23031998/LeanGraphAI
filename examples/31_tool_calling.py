"""Explicit tool calls and optional one-shot local BYOM proposals."""
import argparse
from leangraph_ai.tools import ToolSession, create_registry, propose_call


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--with-llm', action='store_true')
    parser.add_argument('--execute-proposal', action='store_true')
    parser.add_argument('--question', default='Multiply 17 by 4.')
    parser.add_argument('--model', choices=('qwen2.5-coder:1.5b','qwen2.5-coder:3b'), default='qwen2.5-coder:1.5b')
    args = parser.parse_args()
    if args.execute_proposal and not args.with_llm:
        parser.error('--execute-proposal requires --with-llm')
    session = ToolSession(create_registry(), allowed=('calculate',))
    direct = session.execute('calculate', {'operation':'multiply','left':17,'right':4})
    assert direct.status == 'ok' and direct.output == {'value':68}
    print('Direct tool call:', direct.output, 'LLM calls=0; tokens=0')
    print('Available schema:', session.registry.schemas(session.allowed))
    if not args.with_llm:
        print('PASS: deterministic function calling; no model started.')
        return
    from leangraph_ai.config import GenerationConfig
    from leangraph_ai.models import ModelRegistry, ModelRegistration, OllamaProvider
    registry = ModelRegistry()
    registry.add_provider(OllamaProvider(GenerationConfig(default_model=args.model, allow_cloud=False)))
    registry.register(ModelRegistration(name=args.model, role='fast'), verify_installed=False)
    proposal = propose_call(args.question, session, registry, enabled=True)
    print('Proposal:', proposal.status, 'model=',proposal.model,'LLM calls=',proposal.llm_calls,'tokens=',proposal.tokens)
    if proposal.status == 'proposed':
        print('Validated proposal:',proposal.raw)
        if args.execute_proposal:
            print('Explicitly authorized dispatch:',session.execute_json(proposal.raw))
        else:
            print('Preview only; no proposal executed.')
    else:
        print('No valid tool proposal; no dispatch or retry.')


if __name__ == '__main__':
    main()
