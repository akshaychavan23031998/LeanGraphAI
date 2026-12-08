"""Opt-in bounded deterministic lookup of numeric and direct source facts."""
from dataclasses import replace
from leangraph_ai.retrieval.citations import Citation, Evidence
from leangraph_ai.retrieval.facts import DeterministicFactExtractor
from leangraph_ai.retrieval.question_intent import direct_intent, NUMERIC_UNITS
from leangraph_ai.retrieval.validation import AnswerSupportValidator
from leangraph_ai.retrieval.diagnostics import record
from leangraph_ai.rag.context_builder import ABSTENTION_TEXT
from .engine import HybridResult
from .role_lookup import MAX_SCAN_CHUNKS, MAX_SCAN_CHARACTERS


def lookup_fact(engine, question):
    extractor = DeterministicFactExtractor()
    query = extractor.parse(question)
    if not query or not (direct_intent(question) or
            (query.question_type == 'what' and query.attribute.casefold() in NUMERIC_UNITS)):
        return None, 0
    chunks = tuple(engine.chunks.values())
    if len(chunks) > MAX_SCAN_CHUNKS or sum(len(c.text) for c in chunks) > MAX_SCAN_CHARACTERS:
        record('literal_fact_lookup', status='skipped', reason='Corpus scan budget exceeded.')
        return None, 0
    original = [Evidence(c.text, 1.0, Citation(f'S{i}', c.document_id, c.filename,
                c.page_number, c.document_version, c.content_hash, c.id, c.start_char, c.end_char))
                for i,c in enumerate(chunks,1)]
    fact = extractor.extract(question, original)
    record('literal_fact_lookup', status=fact.status, reason=fact.reason, scanned=len(chunks))
    if fact.status == 'conflicting':
        return HybridResult(question,'auto','conflict',ABSTENTION_TEXT, reason=fact.reason),len(chunks)
    if fact.status != 'supported':
        from leangraph_ai.retrieval.explicit_patterns import uncertain_match
        if any(uncertain_match(c.text, query) for c in chunks):
            return HybridResult(question,'auto','unresolved',ABSTENTION_TEXT,
                                reason='Uncertain statement about the requested fact.'),len(chunks)
        return None,len(chunks)
    for item in fact.facts:
        source = item.evidence
        chunk = engine.chunks[source.citation.chunk_id]
        # Do not promote a leading fragment of a noninitial chunk. The
        # identical complete sentence may still be present in an overlap.
        if source.citation.start_char == chunk.start_char and chunk.start_char != 0:
            continue
        source = replace(source,citation=replace(source.citation,citation_id='S1'))
        checked = AnswerSupportValidator(extractor).validate(question, f'{fact.value} [S1]', [source], retrieved_evidence=original)
        record('literal_fact_validation', status=checked.status, reason=checked.reason)
        if checked.accepted:
            engine._validate(source)
            return HybridResult(question,'auto','answered',fact.value,
                engine._fuse(literal_items=(source,)),reason='Validated fact in bounded active corpus.'),len(chunks)
    return None,len(chunks)
