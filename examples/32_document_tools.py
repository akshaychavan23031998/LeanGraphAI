"""Run calculator, indexed-document metadata and GraphRAG tools on six PDFs."""
if __name__ == '__main__':
    from hybrid_cli_isolation import isolate_cli
    isolate_cli()

import argparse
from pathlib import Path
from runpy import run_path
from leangraph_ai.tools import ToolSession, create_registry


def demonstrate(engine):
    session = ToolSession(create_registry(engine), allowed=('calculate','list_documents','ask_documents'), max_calls=6)
    meta=session.execute('list_documents',{})
    assert meta.status=='ok' and len(meta.output['documents'])==6
    print('Indexed documents:',len(meta.output['documents']))
    for question, expected in (
        ('Who maintains the embedding model used by Cedar Search?', 'dev sen'),
        ('Who is the machine learning lead?', 'dev sen'),
        ('Who is the fictional graph owner?', 'arjun mehta'),
        ('Who is the finance director?', None),
    ):
        result=session.execute('ask_documents',{'question':question})
        assert result.status=='ok',result.error
        data=result.output
        if expected is None:
            assert data['status']!='answered' and not data['citations']
        else:
            assert data['status']=='answered' and data['answer'].casefold()==expected and data['citations']
        assert data['metrics']['llm_calls']==data['metrics']['tokens']==0
        print(question,'=>',data['status'],data['answer'], 'paths=',len(data['paths']), 'citations=',len(data['citations']), 'metrics=',data['metrics'])
    result=session.execute('calculate',{'operation':'multiply','left':6,'right':7})
    assert result.status=='ok' and result.output=={'value':42}
    print('Calculator:',result.output)
    print('PASS: 6 tool calls; no generation; indexed corpus unchanged.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path('data/uploads'))
    args=parser.parse_args()
    demo=run_path(str(Path(__file__).with_name('30_hybrid_graphrag.py')))
    with demo['build_system'](args.root,cache_enabled=False) as engine:
        demonstrate(engine)


if __name__=='__main__':
    main()
