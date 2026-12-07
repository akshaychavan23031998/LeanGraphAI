"""Bounded literal role lookup over the active, caller-verified chunk catalog."""
import re
from .engine import HybridResult
from leangraph_ai.rag.context_builder import ABSTENTION_TEXT
from leangraph_ai.retrieval.citations import Citation, Evidence
from leangraph_ai.retrieval.facts import DeterministicFactExtractor


def lookup_role(engine, question):
    """Unscoped role questions only; never bind a possessive to a named subject.

    Scan the entire bounded catalog or decline; do not silently truncate it.
    Only period-terminated literal sentences after an in-chunk sentence boundary
    (or at page start) qualify. Multiple distinct values are a conflict.
    """
    q = DeterministicFactExtractor().parse(question)
    if not q or q.subject is not None or q.question_type != 'who':
        return None, 0
    if not re.fullmatch(r'[A-Za-z]+(?:[ -][A-Za-z]+){0,6} (?:owner|lead|director|maintainer|manager)', q.attribute, re.I):
        return None, 0
    chunks = engine.chunks.values()
    if len(chunks) > 1000 or sum(len(c.text) for c in chunks) > 2_000_000:
        return None, 0
    phrase = r'\s+'.join(re.escape(w) for w in q.attribute.split())
    pattern = re.compile(rf'(?:the|its)\s+{phrase}\s+is\s+(?P<value>[^.!?;]+)\.', re.I)
    extractor = DeterministicFactExtractor()
    found = {}
    uncertain = False
    for c in chunks:
        for m in pattern.finditer(c.text):
            before = c.text[:m.start()].rstrip()
            if (before and before[-1] not in '.!?') or (not before and c.start_char != 0):
                continue
            if m.end() < len(c.text) and not c.text[m.end()].isspace():
                continue
            value = ' '.join(m['value'].split())
            if (len(value.split()) < 2 or not extractor._valid_value(value, 'who')
                    or extractor.UNSAFE_VALUES.search(m[0])):
                uncertain = True
                continue
            citation = Citation('S1', c.document_id, c.filename, c.page_number,
                                c.document_version, c.content_hash, c.id,
                                c.start_char+m.start(), c.start_char+m.end())
            item = Evidence(m[0], 1.0, citation)
            engine._validate(item)
            key = (c.document_id, c.document_version, c.page_number, citation.start_char, citation.end_char)
            found[key] = (value, item)
    if not found:
        if uncertain:
            return HybridResult(question, "auto", "unresolved", ABSTENTION_TEXT,
                                reason="Literal role statement is uncertain."), len(chunks)
        return None, len(chunks)
    values = {v.casefold() for v, _ in found.values()}
    evidence = tuple(item for _, item in found.values())
    # Reuse fusion's size checks; label the literal scan as its own channel.
    fused = engine._fuse(literal_items=evidence)
    if len(values) != 1 or uncertain:
        return HybridResult(question, 'auto', 'conflict', ABSTENTION_TEXT, fused,
                            reason='Conflicting or uncertain literal role statements in active corpus.'), len(chunks)
    return HybridResult(question, 'auto', 'answered', next(iter(found.values()))[0], fused,
                        reason='Unique explicit role statement in bounded active corpus.'), len(chunks)
