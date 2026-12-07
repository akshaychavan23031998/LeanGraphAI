"""Read-only extraction diagnostics; full-page probes are never persisted."""
import argparse
import hashlib
import re
import runpy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from leangraph_ai.config import DocumentConfig
from leangraph_ai.documents.engine import DocumentEngine
from leangraph_ai.extraction import (
    DeterministicRelationshipExtractor, ExtractionRequest, SentenceSplitter,
)
from leangraph_ai.extraction.relationship_extractor import (
    _PREFIX, _SCOPE, _clauses, _strip_subject_modifier, _valid_suffix,
)
from leangraph_ai.extraction.relationship_rules import (
    default_relationship_rules, is_supported_statement,
)
from leangraph_ai.graph.schemas import normalize_name


def load_evaluation():
    return runpy.run_path(str(Path(__file__).with_name('22_pdf_graph_evaluation.py')))


def mentions_for(span, entities, body_start=None):
    start = span.start if body_start is None else body_start
    return sorted((e for e in entities if span.contains(e.span) and e.span.start >= start),
                  key=lambda e: e.span.start)


def triples(result):
    names = {e.mention_id: normalize_name(e.text) for e in result.entities}
    return {(names[r.subject_mention_id], r.predicate, names[r.object_mention_id])
            for r in result.relationships}


def contains_name(text, name):
    pattern = r'(?<![\w-])' + r'\s+'.join(re.escape(w) for w in name.split()) + r'(?![\w-])'
    return re.search(pattern, text, re.IGNORECASE) is not None


def clause_reason(clause, text, result):
    """Mirror current matching gates for diagnosis, not a second extractor."""
    if clause.length > result.request.config.max_evidence_characters:
        return 'evidence_limit'
    if any(rel.evidence_span == clause for rel in result.relationships):
        return 'emitted'
    scope = _SCOPE.match(clause.extract(text))
    body_start = clause.start + (scope.end() if scope else 0)
    mentions = mentions_for(clause, result.entities, body_start)
    if len(mentions) != 2:
        return f'endpoint_count={len(mentions)}'
    left, right = mentions
    if not _PREFIX.fullmatch(text[body_start:left.span.start]):
        return 'unsupported_prefix'
    if not _valid_suffix(text[right.span.end:clause.end], right.entity_type):
        return 'unsupported_suffix'
    bridge = _strip_subject_modifier(text[left.span.end:right.span.start], left.entity_type)
    for rule in default_relationship_rules():
        if rule.pattern.fullmatch(bridge):
            subject, object_ = (right, left) if rule.reverse else (left, right)
            if rule.predicate in ('owned_by', 'maintained_by') and object_.entity_type not in ('person', 'organization'):
                continue
            for rel in result.relationships:
                if (rel.subject_mention_id, rel.predicate, rel.object_mention_id, rel.evidence_span) == (subject.mention_id, rule.predicate, object_.mention_id, clause):
                    return 'emitted'
            return 'matched_but_not_emitted'
    return 'unsupported_bridge_or_endpoint_type'


def describe(result, target):
    text = result.request.chunk.text
    subject, _, object_ = target
    for sentence in SentenceSplitter().split(text):
        statement = sentence.extract(text)
        if not (contains_name(statement, subject) or contains_name(statement, object_)):
            continue
        mentions = mentions_for(sentence, result.entities)
        print('    SENTENCE:', repr(statement))
        print('    MENTIONS:', [(e.text, e.entity_type, e.span.start, e.span.end) for e in mentions])
        if not is_supported_statement(statement):
            print('    REJECT: sentence_guard (terminal punctuation or unsafe expression)')
            continue
        for clause in _clauses(sentence, text):
            print('    CLAUSE:', repr(clause.extract(text)), '=>', clause_reason(clause, text, result))


def classify(target, chunk_results, page_result):
    if any(target in triples(r) for r in chunk_results):
        return 'CHUNK_MATCH'
    if target in triples(page_result):
        return 'PAGE_ONLY_MATCH'
    names = {normalize_name(e.text) for e in page_result.entities}
    if target[0] not in names or target[2] not in names:
        return 'PAGE_ENDPOINT_MISSING'
    return 'PAGE_RELATIONSHIP_MISSING'


def page_probe(chunk, page_text):
    """Create an ephemeral diagnostic request, not an indexed chunk."""
    identity = hashlib.sha256(('diagnostic-page:' + chunk.id).encode()).hexdigest()
    return replace(chunk, id=identity, start_char=0, end_char=len(page_text),
                   token_count=0, text=page_text)


def diagnose(root):
    evaluation = load_evaluation()
    gold, vocab = evaluation['GOLD'], evaluation['VOCAB']
    counts = {}
    with TemporaryDirectory(prefix='leangraph-diagnostics-') as folder:
        config = DocumentConfig(registry_path=Path(folder)/'documents.sqlite3', local_files_only=True)
        with DocumentEngine(config=config) as docs, DeterministicRelationshipExtractor(vocab, use_default_rules=False) as provider:
            start = perf_counter()
            docs.chunker.load()
            print('Tokenizer initialization ms:', round((perf_counter()-start)*1000, 4))
            for filename in evaluation['FILES']:
                path = root / filename
                processed = docs.process(path, force_reprocess=True)
                source, content, content_hash = docs.loader.read_snapshot(path)
                if content_hash != processed.record.content_hash:
                    raise RuntimeError('PDF changed during diagnostics')
                loaded = docs.loader.load_snapshot(source, content, content_hash)
                for page in loaded.pages:
                    targets = gold.get((filename, page.page_number), set())
                    if not targets:
                        continue
                    chunks = [c for c in processed.chunks if c.page_number == page.page_number]
                    if not chunks:
                        raise RuntimeError('Target page has no chunks')
                    results = []
                    for chunk in chunks:
                        assert page.text[chunk.start_char:chunk.end_char] == chunk.text
                        results.append(provider.extract(ExtractionRequest(chunk, namespace='cedar-evaluation')))
                    probe = page_probe(chunks[0], page.text)
                    page_result = provider.extract(ExtractionRequest(probe, namespace='cedar-evaluation'))
                    print('\nPAGE:', filename, page.page_number)
                    print('  CHUNKS:', [(c.chunk_index,c.start_char,c.end_char) for c in chunks])
                    for target in sorted(targets):
                        status = classify(target, results, page_result)
                        counts[status] = counts.get(status,0) + 1
                        print('  TARGET:', target, '=>', status)
                        if status == 'CHUNK_MATCH':
                            continue
                        print('  FULL PAGE PROBE:')
                        describe(page_result, target)
                        for result in results:
                            c = result.request.chunk
                            print('  CHUNK PROBE:', c.chunk_index, c.start_char, c.end_char)
                            describe(result, target)
                    for result in [*results,page_result]:
                        assert result.metrics.generative_llm_calls == result.metrics.total_tokens == 0
                        assert result.metrics.embedding_calls == result.metrics.vector_store_queries == 0
                        for warning in result.warnings:
                            print('  WARNING:', warning)
    print('\nDIAGNOSTIC COUNTS:', counts)
    print('Targets:', sum(counts.values()))
    print('Page-only matches suggest chunk/context effects, not proof of a specific cause.')
    print('Page misses require inspection of endpoint, grammar and contextual evidence.')
    print('No graph writes. Temporary registry removed. Model calls: 0.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('data/uploads'))
    diagnose(parser.parse_args().root)


if __name__ == '__main__':
    main()
