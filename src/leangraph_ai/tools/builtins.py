"""Read-only built-ins; no filesystem, shell, network or write tools."""
from dataclasses import asdict
from .engine import ToolRegistry, ToolSpec, Parameter, ToolError


def calculate(operation, left, right):
    if operation == 'add':
        value = left + right
    elif operation == 'subtract':
        value = left - right
    elif operation == 'multiply':
        value = left * right
    elif operation == 'divide':
        if right == 0:
            raise ToolError('Division by zero.')
        value = left / right
    else:
        raise ToolError('Unsupported operation.')
    return {'value': value}


def create_registry(hybrid_engine=None):
    registry = ToolRegistry()
    registry.register(ToolSpec('calculate', 'Perform one bounded arithmetic operation.', (
        Parameter('operation', 'string', choices=('add','subtract','multiply','divide')),
        Parameter('left','number'), Parameter('right','number')), calculate))
    if hybrid_engine is not None:
        def ask_documents(question, mode='auto'):
            result = hybrid_engine.ask(question, mode=mode, allow_generation=False)
            return {'status': result.status, 'answer': result.answer, 'reason': result.reason,
                    'citations': [asdict(c) for c in result.citations],
                    'evidence': [asdict(e) for e in result.evidence],
                    'paths': [{'nodes': [{'name':n.name,'entity_id':n.entity_id} for n in p.nodes],
                               'edges': [{'source_id':e.source_id,'target_id':e.target_id,
                                          'predicate':e.predicate,'confidence':e.confidence,'direction':d}
                                         for e,d in zip(p.edges,p.directions)],
                               'hops':p.hop_count} for p in result.paths],
                    'metrics': {'embedding_calls':result.embedding_calls,'vector_queries':result.vector_queries,
                                'graph_searches':result.graph_searches,'llm_calls':result.llm_calls,'tokens':result.tokens,
                                'literal_scan_chunks':result.literal_scan_chunks}}
        def list_documents():
            hybrid_engine._check()
            result = {'corpus_version': hybrid_engine.snapshot.corpus_version,
                      'documents': [{'document_id':d.document_id,'filename':d.filename,
                                     'version':d.document_version,'chunks':d.chunk_count}
                                    for d in hybrid_engine.snapshot.documents]}
            hybrid_engine._check()
            return result
        registry.register(ToolSpec('list_documents', 'List active indexed document metadata.', (), list_documents))
        registry.register(ToolSpec('ask_documents', 'Ask the active indexed document corpus; no generation.', (
            Parameter('question','string'), Parameter('mode','string', required=False,
                choices=('auto','vector','graph','hybrid'))), ask_documents))
    return registry
