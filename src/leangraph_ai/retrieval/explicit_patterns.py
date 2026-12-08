"""Bounded affirmative factual patterns with exact-source sentence spans.

Rules recognize a limited English grammar, not general semantic entailment.
No conversion between units, inference from arbitrary adjacent numbers, or
corpus-specific names/values is performed.
"""
import re
from .question_intent import NUMERIC_UNITS
from leangraph_ai.extraction.sentence_splitter import SentenceSplitter

_UNSAFE = re.compile(r"\b(?:not|never|no|unknown|may|might|could|would|should|will|"
                     r"possibly|probably|perhaps|if|unless|whether|formerly|previously|"
                     r"example|hypothetical|reported|reportedly|allegedly|claims?|"
                     r"claimed|proposed|planned|expected|uncertain|unconfirmed|"
                     r"assume|suppose|target|at least|at most|approximately|about)\b|"
                     r"\b\w+n['’]t\b", re.I)
_PERSON = r"(?-i:[A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})"
_NUMBER = r'(?P<value>\d{1,12}(?:\.\d{1,8})?)'
_SCOPE = r'(?:In\s+Project\s+[\w-]+(?:\s+[\w-]+){0,3},\s*)?'
_DOC_REF = r'(?:\s+described\s+in\s+(?-i:[A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,5}))?'


def phrase(text):
    return r'\s+'.join(re.escape(word) for word in text.split())


def all_sentences(text):
    for span in SentenceSplitter().split(text):
        sentence = span.extract(text)
        if sentence.endswith('.') and '?' not in sentence:
            yield sentence, span.start, span.end


def sentences(text):
    for sentence, start, end in all_sentences(text):
        if not _UNSAFE.search(sentence) and not re.search(r'["“”]|\b(?:says?|states?|suggests?|believes?|reports?)\s+that\b', sentence, re.I):
            yield sentence, start, end


def direct_matches(text, query):
    if query.subject is None or query.attribute.casefold() not in ('owner', 'maintainer'):
        return
    subject = phrase(query.subject)
    verb, passive = ('owns', 'owned') if query.attribute.casefold() == 'owner' else ('maintains', 'maintained')
    # A coordinated sentence is split only on explicit new agent/verb clauses.
    # Evidence always remains the full sentence, not a fabricated clause.
    splitter = re.compile(r';\s*|,\s*while\s+|\s+and\s+(?=' + _PERSON + r'\s+(?:owns|maintains)\b)', re.I)
    active = re.compile(rf'{_SCOPE}(?P<value>{_PERSON})\s+{verb}\s+(?:the\s+)?{subject}{_DOC_REF}', re.I)
    passive_pattern = re.compile(rf'{_SCOPE}(?:the\s+)?{subject}\s+is\s+{passive}\s+by\s+(?P<value>{_PERSON})(?:\s+for\s+this\s+(?:fictional\s+)?project)?', re.I)
    for sentence, start, end in sentences(text):
        for clause in splitter.split(sentence[:-1]):
            clause = clause.strip()
            for pattern in (active, passive_pattern):
                match = pattern.fullmatch(clause)
                if match:
                    yield match['value'], start, end


def numeric_matches(text, query):
    attribute = query.attribute.casefold()
    if attribute not in NUMERIC_UNITS:
        return
    unit = NUMERIC_UNITS[attribute]
    model_name = phrase(query.subject) if query.subject else r'[\w-]+'
    encoder = rf'\b(?:encoder|embedding model)\s+(?:called|named)\s+{model_name}\s*,?\s+with\s+'
    if attribute in ('embedding dimension', 'embedding dimensions'):
        patterns = (rf'{encoder}{_NUMBER}\s+dimensions\b',)
        if not query.subject:
            patterns += (rf'\b(?:encoder|embedding model)\s+(?:produces|generates)\s+{_NUMBER}-dimensional\s+embeddings\b',
                         rf'\b{_NUMBER}-dimensional\s+[\w-]+\s+encoder\b')
    elif attribute == 'maximum sequence budget':
        patterns = (rf'{encoder}\d+\s+dimensions\s+and\s+(?:a\s+)?maximum\s+sequence\s+budget\s+of\s+{_NUMBER}\s+tokens\b',)
        if not query.subject:
            patterns += (rf'\bmaximum\s+sequence\s+budget\s+of\s+{_NUMBER}\s+tokens\b',)
    elif query.subject:
        # Only the above encoder patterns establish scoped subject identity.
        return
    elif attribute == 'chunk size':
        patterns = (rf'\bchunking\s+policy\s+uses\s+{_NUMBER}\s+(?:content\s+)?tokens\b',
                    rf'\b(?:split|divided)\s+into\s+{_NUMBER}-token\s+chunks\b')
    elif attribute == 'chunk overlap':
        patterns = (rf'\bchunking\s+policy\s+uses\s+\d+\s+(?:content\s+)?tokens\s+and\s+an?\s+overlap\s+of\s+{_NUMBER}\s+tokens\b',
                    rf'\bchunks\s+overlap\s+by\s+{_NUMBER}\s+tokens\b')
    elif attribute in ('context window', 'fictional context window'):
        modifier = r"fictional\s+" if attribute.startswith("fictional") else r"(?:fictional\s+)?"
        patterns = (rf'\b{modifier}context\s+window\s+of\s+{_NUMBER}\s+tokens\b',)
    else:
        patterns = (rf'\bcache\s+TTL\s+of\s+{_NUMBER}\s+seconds\b',)
    for sentence, start, end in sentences(text):
        # Require a declarative configuration statement, not merely a mention
        # of a possible value inside a discussion or quotation.
        if not re.match(r"^(?:[\w'’-]+\s+){0,12}(?:uses|has|sets|configures|allocates|produces|generates|are|is|overlap)\b", sentence, re.I):
            continue
        if re.search(r'\b(?:discusses?|describes?|mentions?|considers?|compares?|suggests?|asks?)\b.*\b(?:uses|has|sets|configures|allocates)\b', sentence, re.I):
            continue
        for pattern in patterns:
            for match in re.finditer(pattern, sentence, re.I):
                value = match['value']
                yield f'{value} {unit}', start, end


def uncertain_match(text, query):
    """Conservative veto for explicit uncertainty about the requested fact.

    Only used for the newly supported grammar. This is not a comprehensive
    negation detector; ambiguous sentences may cause safe abstention.
    """
    attr = query.attribute.casefold()
    if query.question_type == 'who' and query.subject and attr in ('owner', 'maintainer'):
        relation = r'\b(?:owns?|owned|owner|ownership)\b' if attr == 'owner' else r'\b(?:maintains?|maintained|maintainer|maintenance)\b'
        subject = rf'(?<![\w-]){phrase(query.subject)}(?![\w-])'
        return any(_UNSAFE.search(s) and re.search(relation, s, re.I) and re.search(subject,s,re.I)
                   for s, _, _ in all_sentences(text))
    if query.question_type == 'what' and attr in NUMERIC_UNITS:
        # Check explicit attribute assignments, not general educational text.
        attr_pattern = rf'\b{phrase(attr)}\s+(?:is|are|of)\b'
        return any(_UNSAFE.search(s) and re.search(attr_pattern,s,re.I)
                   and (not query.subject or re.search(rf'(?<![\w-]){phrase(query.subject)}(?![\w-])',s,re.I))
                   for s,_,_ in all_sentences(text))
    return False
