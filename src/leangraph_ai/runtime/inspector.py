"""Bounded, read-only inspection of the active worker snapshot."""
from dataclasses import asdict
from math import isfinite, sqrt


class Inspector:
    def __init__(self, runtime):
        self.runtime = runtime
        self.docs = {d['id']: d for d in runtime.documents}

    def dispatch(self, op, data):
        r = self.runtime
        if r.engine is not None:
            r.engine._check()
        if op == 'overview':
            info = None
            if r.search is not None:
                engine = r.search.index_engine.vector_engine
                info = asdict(engine.info())
                info.pop('persist_directory', None)
                info['embedding_revision'] = engine.store.embedding_revision
            return {'documents': r.documents, 'stats': r.stats, 'collection': info,
                    'warnings': r.warnings[:100],
                    'processing': getattr(r,'inspector_processing',None)}
        if op == 'graph':
            return r.graph_data()
        if op in ('pages', 'chunks'):
            doc = self.docs.get(data['id'])
            if doc is None:
                return None
            chunks = sorted((c for c in r.chunks.values() if c.document_id == doc['engine_document_id']),
                            key=lambda c: (c.page_number, c.start_char, c.id))
            if op == 'pages':
                if not 1 <= data['page'] <= doc['pages']:
                    return None
                # Actual loader text, not reconstruction from overlapping chunks.
                entry = r.inspector_entries[doc['id']]
                loaded = r.inspector_loader.load(entry['path'])
                if loaded.content_hash != doc['sha256']:
                    raise ValueError('Source changed')
                number = data['page']
                if not 1 <= number <= loaded.page_count:
                    return None
                text = next((p.text for p in loaded.pages if p.page_number == number), '')
                for c in chunks:
                    if c.page_number == number and text[c.start_char:c.end_char] != c.text:
                        raise ValueError('Page text differs from indexed chunk')
                offset = data['offset']
                limit = data['limit']
                return {'page_number': number, 'characters': len(text), 'offset': offset,
                        'text': text[offset:offset+limit], 'next_offset': offset+limit if offset+limit < len(text) else None,
                        'empty': not text.strip()}
            page = self.page(chunks, data)
            previous = {c.id: chunks[i-1] if i else None for i,c in enumerate(chunks)}
            def describe(c):
                prev = previous[c.id]
                overlap = max(0, min(c.end_char, prev.end_char)-max(c.start_char,prev.start_char)) if prev and prev.page_number == c.page_number else 0
                return asdict(c) | {'overlap_characters': overlap}
            page['items'] = [describe(c) for c in page['items']]
            return page
        if op == 'vectors':
            if r.engine is None:
                return self.page([], data)
            records = sorted((c for c in r.chunks.values()), key=lambda c: c.id)
            offset, limit = data['offset'], data['limit']
            result = [self.vector(c, False) for c in records[offset:offset+limit]]
            return {'items': result, 'total': len(records), 'offset': offset,
                    'next_offset': offset+limit if offset+limit < len(records) else None}
        if op in ('chunk', 'embedding'):
            chunk = r.chunks.get(data['id'])
            if chunk is None:
                return None
            return asdict(chunk) if op == 'chunk' else self.vector(chunk, True)
        if op == 'benchmark':
            # This operation is intentionally not exposed as an HTTP endpoint.
            from .inspector_benchmark import evaluate_runtime
            return evaluate_runtime(r, data['suite'], data['rounds'])
        if op == 'retrieve':
            from .worker import _answer, _empty_answer
            question = data['question']
            if r.engine is None:
                return {'retrieval': None, 'answer': _empty_answer(data), 'diagnostics': [], 'answer_retrieval': [], 'pipeline_events': [], 'diagnostic_pipeline_events': [], 'dropped_events': 0}
            from leangraph_ai.retrieval.diagnostics import capture_diagnostics
            with r.search.capture_retrieval() as actual, capture_diagnostics() as pipeline:
                answer = r.engine.ask(question, mode=data['mode'], allow_generation=False)
            # Run separate diagnostic search AFTER answer execution so inspection
            # cannot warm the answer's cache on this request.
            with capture_diagnostics() as diagnostic_pipeline:
                search = r.search.search(question, top_k=data['top_k'], min_similarity=data['min_similarity'])
            for item in search.evidence:
                r.engine._validate(item)
            result = _answer(answer)
            diagnostics = []
            for item in answer.evidence:
                diagnostics.append({'citation': asdict(item.citation), 'channels': item.channels,
                    'disposition': 'answer_support' if answer.status == 'answered' and item.supports_answer else 'not_cited',
                    'reason': 'Included in final citations' if answer.status == 'answered' and item.supports_answer else
                              ('Answer not accepted: '+answer.reason if answer.status != 'answered' else 'Context only; not final answer support')})
            from leangraph_ai.retrieval.facts import DeterministicFactExtractor
            extractor = DeterministicFactExtractor()
            for response in actual:
                for item in response.evidence:
                    r.engine._validate(item)
                    c = item.citation
                    cited = any(p.chunk_id == c.chunk_id and c.start_char <= p.start_char
                                and p.end_char <= c.end_char for p in answer.citations)
                    fact = extractor.extract(question, [item], trusted_scope=r.engine.vector.config.trusted_scope)
                    diagnostics.append({'citation': asdict(c), 'channels': ['vector_candidate'],
                        'disposition': 'contains_cited_span' if cited else 'not_cited',
                        'reason': 'Independent per-passage fact analysis: '+fact.reason,
                        'fact_status': fact.status, 'fact_value': fact.value})
            r.engine._check()
            return {'retrieval': asdict(search), 'answer_retrieval': [asdict(x) for x in actual],
                    'answer': result, 'diagnostics': diagnostics, 'pipeline_events': pipeline.events,
                    'diagnostic_pipeline_events': diagnostic_pipeline.events,
                    'dropped_events': pipeline.dropped + diagnostic_pipeline.dropped}
        raise ValueError('Unknown inspector operation')

    @staticmethod
    def page(items, data):
        offset, limit = data['offset'], data['limit']
        return {'items': items[offset:offset+limit], 'total': len(items), 'offset': offset,
                'next_offset': offset+limit if offset+limit < len(items) else None}

    def vector(self, chunk, include_embedding):
        r = self.runtime
        snapshot = r.search.index_engine.snapshot()
        doc = next(d for d in snapshot.documents if d.document_id == chunk.document_id)
        record_id = f'{doc.index_batch_id}:{chunk.id}'
        if record_id not in doc.chunk_ids:
            raise ValueError('Inactive vector record')
        engine = r.search.index_engine.vector_engine
        store = engine.store
        # Chroma-specific inspector, intentionally isolated from provider-neutral SDK.
        fields = ['documents', 'metadatas'] + (['embeddings'] if include_embedding else [])
        raw = store._collection.get(ids=[record_id], include=fields)
        if raw['ids'] != [record_id] or raw['documents'][0] != chunk.text:
            raise ValueError('Vector record source mismatch')
        metadata = raw['metadatas'][0]
        if any(metadata.get(k) != v for k,v in chunk.metadata().items()) or metadata.get('index_batch_id') != doc.index_batch_id or metadata.get('chunk_id') != chunk.id:
            raise ValueError('Vector metadata mismatch')
        info = engine.info()
        result = {'record_id': record_id, 'chunk_id': chunk.id, 'metadata': metadata,
                  'model': info.embedding_model, 'dimensions': info.embedding_dimensions,
                  'collection': info.name, 'distance_metric': info.distance_metric}
        if include_embedding:
            values = [float(v) for v in raw['embeddings'][0]]
            if len(values) != info.embedding_dimensions or not all(isfinite(v) for v in values):
                raise ValueError('Invalid stored embedding')
            result.update(embedding=values, l2_norm=sqrt(sum(v*v for v in values)),
                          float32_bytes=4*len(values))
        return result
