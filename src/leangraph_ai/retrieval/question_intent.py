"""Shared bounded question grammar for direct relationship and numeric queries."""
from dataclasses import dataclass
import re


@dataclass(frozen=True, slots=True)
class DirectIntent:
    subject: str
    predicate: str
    attribute: str


def direct_intent(question: str) -> DirectIntent | None:
    if not isinstance(question, str) or len(question) > 1024:
        return None
    text = ' '.join(question.split()).rstrip('?').strip()
    for pattern, predicate, attribute in (
        (r'who owns (.+)', 'owned_by', 'owner'),
        (r'who is the owner of (.+)', 'owned_by', 'owner'),
        (r'who maintains (.+)', 'maintained_by', 'maintainer'),
        (r'who is the maintainer of (.+)', 'maintained_by', 'maintainer'),
    ):
        match = re.fullmatch(pattern, text, re.I)
        if match:
            subject = re.sub(r'^the\s+', '', match[1], flags=re.I)
            # Do not reinterpret a chain or a compound target as a direct fact.
            if (len(subject) > 160 or not re.fullmatch(r"[\w][\w .'-]*", subject)
                    or re.search(r'\b(?:and|or|used by|in|of|which|that)\b', subject, re.I)):
                return None
            return DirectIntent(subject, predicate, attribute)
    return None


NUMERIC_UNITS = {
    'embedding dimension': 'dimensions',
    'embedding dimensions': 'dimensions',
    'chunk size': 'tokens',
    'chunk overlap': 'tokens',
    'maximum sequence budget': 'tokens',
    'context window': 'tokens',
    'fictional context window': 'tokens',
    'cache ttl': 'seconds',
}


def numeric_attribute(attribute: str) -> str:
    """Strip only a known matching unit suffix, not arbitrary question terms."""
    normalized = ' '.join(attribute.casefold().split())
    for name, unit in NUMERIC_UNITS.items():
        if normalized == f'{name} in {unit}':
            return name
    return attribute


@dataclass(frozen=True, slots=True)
class GraphIntent:
    subject: str
    steps: tuple[str, ...]
    subject_type: str | None = None
    alternatives: tuple[tuple[str, ...], ...] = ()
    embedding_only: bool = False
    pipeline_only: bool = False
    chain_kind: str = 'direct'


def graph_intent(question: str) -> GraphIntent | None:
    """Shared grammar with graph-specific multi-hop plans, not fuzzy identity."""
    if not isinstance(question, str) or not question.strip() or len(question) > 1024:
        return None
    direct = direct_intent(question)
    if direct:
        return GraphIntent(direct.subject, (direct.predicate + ':person',))
    text = ' '.join(question.split()).rstrip('?').strip()
    rules = (
        (r'who maintains the embedding model used by (.+)',
         ('contains:component', 'uses:model', 'maintained_by:person'), None,
         (('contains:component', 'uses:collection', 'uses:model', 'maintained_by:person'),), True, True, 'embedding_maintainer'),
        (r'who owns the collection used by (.+)',
         ('contains:component', 'uses:collection', 'owned_by:person'), None,
         (('uses:collection', 'owned_by:person'),), False, True, 'collection_owner'),
        (r'who owns the pipeline in (.+)', ('contains:component', 'owned_by:person'),
         'project', (), False, True, 'direct'),
        # Preserve legacy graph-only resolution for compound/unknown targets;
        # the direct factual scanner will not reinterpret them as single facts.
        (r'who owns (.+)', ('owned_by:person',), None, (), False, False, 'direct'),
        (r'who is the owner of (.+)', ('owned_by:person',), None, (), False, False, 'direct'),
        (r'who maintains (.+)', ('maintained_by:person',), None, (), False, False, 'direct'),
        (r'what embedding model does (.+) use', ('uses:model',), None, (), True, False, 'direct'),
        (r'what model does (.+) use', ('uses:model',), None, (), False, False, 'direct'),
    )
    for pattern, steps, kind, alternatives, embedding, pipeline, chain in rules:
        match = re.fullmatch(pattern, text, re.I)
        if match:
            return GraphIntent(match[1], steps, kind, alternatives, embedding, pipeline, chain)
    return None
