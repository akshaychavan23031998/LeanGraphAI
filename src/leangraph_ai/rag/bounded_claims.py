"""Opt-in bounded source proof plans, independent of persisted graph coverage.

This is an explicit English relation algebra, not general NLP or entailment.
Every hop is established from complete affirmative statements in the active
catalog, with exact original-chunk spans and conservative conflict checks.
No model, benchmark answer key, entity proximity, or unbounded traversal.
"""
from dataclasses import dataclass, replace
import re

from leangraph_ai.retrieval.citations import Citation, Evidence
from .claim_support import (
    ClaimProof, ClaimIntent, _PERSON, _QUANTITY, _ROLE, _Match, _Sentence,
    _adjacent, _body_offset, _catalog_pages, _choose, _direct_patterns,
    _match_value, _patterns, _span, _cue, _CORRECTION, _COLLECTION,
    MAX_CATALOG_CHUNKS, MAX_CATALOG_CHARS, MAX_CHUNK_CHARS,
    MAX_CATALOG_PAGE_CHARS, MAX_QUESTION_CHARS, clean_subject, contains,
    normalize, phrase, safe, claim_intent,
)
from leangraph_ai.extraction.sentence_splitter import SentenceSplitter


@dataclass(frozen=True, slots=True)
class Step:
    predicate: str
    attribute: str = ""
    verb: str = ""
    exact: bool = False


@dataclass(frozen=True, slots=True)
class Plan:
    subject: str
    steps: tuple[Step, ...]
    container: str = ""


_ART = r"(?:(?:the|a|an)\s+)?"
# Explicit named resources, including CamelCase and soft-wrapped multiword names.
_NAMED = r"(?-i:[A-Z][A-Za-z0-9_-]*(?:\s+[A-Z][A-Za-z0-9_-]*){0,5})"
_ID = r"[A-Za-z][A-Za-z0-9_.-]{0,95}"
_NUMBER = r"[+-]?\d{1,12}(?:\.\d{1,8})?"
_COUNT_UNIT = r"[A-Za-z][A-Za-z -]{0,39}"


def _subject(text):
    return clean_subject(re.sub(r"^(?:a|an)\s+", "", text, flags=re.I))


def parse_plan(question):
    if not isinstance(question, str) or len(question) > MAX_QUESTION_CHARS:
        return None
    q = " ".join(question.split()).rstrip("?").strip()
    rules = (
        (r"who owns the collection used by (.+?) inside (.+)", (Step("uses_collection"), Step("owner", exact=True)), True),
        (r"who owns the collection used by (.+)", (Step("uses_collection"), Step("owner", exact=True)), False),
        (r"who maintains the (?:encoder|embedding model) used by (.+)", (Step("uses_encoder"), Step("encoder_maintainer", exact=True)), False),
        (r"who maintains the component that (.+) depends on", (Step("dependency"), Step("maintainer", exact=True)), False),
        (r"who owns the controller that (.+) depends on", (Step("dependency", "controller"), Step("owner", exact=True)), False),
        (r"who owns the component that (.+) depends on", (Step("dependency"), Step("owner", exact=True)), False),
        (r"what (?:embedding model|encoder) does (.+) use", (Step("uses_encoder"),), False),
    )
    for regex, steps, scoped in rules:
        match = re.fullmatch(regex, q, re.I)
        if match:
            subject = _subject(match[1])
            container = _subject(match[2]) if scoped else ""
            return Plan(subject, steps, container) if subject and (not scoped or container) else None
    count = re.fullmatch(rf"how many ({_COUNT_UNIT}) does (.+?) (hold|contain|produce)", q, re.I)
    if count:
        subject = _subject(count[2])
        unit = count[1].casefold()
        if subject and len(unit.split()) <= 5 and safe(unit):
            return Plan(subject, (Step("count", unit, count[3].casefold()),))
        return None
    intent = claim_intent(question)
    if intent is not None and intent.kind in ("owner", "maintainer"):
        return Plan(intent.subject, (Step(intent.kind, exact=intent.exact_subject),))
    # 'who is the X lead for Y' is a scoped role, not a fuzzy name query.
    scoped_role = re.fullmatch(r"who is (?:the )?(.+?) (?:of|for) (.+)", q, re.I)
    if scoped_role and _ROLE.fullmatch(scoped_role[1]):
        subject = _subject(scoped_role[2])
        return Plan(subject, (Step("role", scoped_role[1]),)) if subject else None
    role = re.fullmatch(r"who is (?:the )?(.+)", q, re.I)
    if role and _ROLE.fullmatch(role[1]) and not re.search(r"\b(?:owner|maintainer)\b", role[1], re.I):
        return Plan("", (Step("unscoped_role", role[1]),))
    intent = claim_intent(question)
    if intent is not None and intent.kind in ("owner", "maintainer", "quantity", "role"):
        return Plan(intent.subject, (Step(intent.kind, intent.attribute, exact=intent.exact_subject),))
    return None


def _header_offset(parent):
    """Recognize only neutral, explicitly structured page/record metadata.

    This intentionally does not remove arbitrary title-looking prose. A
    correction, modal claim or relationship declaration cannot be a header.
    """
    offset = _body_offset(parent)
    if offset:
        # Legacy layout recognizer may accept a short grammatical heading.
        # Never remove a heading containing an actual assignment verb.
        return 0 if re.search(r"\b(?:owns|owned|maintains|maintained|uses|depends|contains|is|are|has|holds|appointed)\b", parent.text[:offset], re.I) else offset
    if parent.citation.start_char != 0:
        return 0
    lines = parent.text.splitlines(keepends=True)
    if len(lines) < 5:
        return 0
    banner, page, record, heading = [line.strip() for line in lines[:4]]
    if (re.fullmatch(r"[A-Z0-9][A-Z0-9 /&_-]{0,79}\s*\|\s*[A-Za-z ]{1,70}", banner)
            and re.search(r"\b(?:document|record|manual|report|handbook)\b", banner, re.I)
            and re.fullmatch(r"\d{1,6}\s*/\s*\d{1,6}", page)
            and re.fullmatch(r"[A-Z0-9 /&_-]{1,100}\s+\d{1,8}", record)
            and re.search(r"\b(?:RECORD|REPORT|DOCUMENT|MANUAL|SECTION)\b", record)
            and re.fullmatch(r"[A-Za-z][A-Za-z -]{0,65}", heading)
            and len(heading.split()) <= 6
            and all(safe(line) for line in (banner, record, heading))
            and not re.search(r"\b(?:owns|owned|maintains|maintained|uses|depends|contains|is|are|has|holds|appointed|denies)\b", banner + ' ' + record + ' ' + heading, re.I)):
        return sum(map(len, lines[:4]))
    return 0


def _sentences(parent):
    offset = _header_offset(parent)
    text = parent.text[offset:]
    for i, span in enumerate(SentenceSplitter().split(text)):
        value = span.extract(text)
        yield _Sentence(value, offset+span.start, offset+span.end,
                        value.endswith(".") and "?" not in value
                        and not (i == 0 and parent.citation.start_char != 0))


def _target(subject, exact=False):
    p = phrase(subject)
    return rf"(?-i:{p})" if exact else p


def _patterns_for(subject, step):
    kind, attr = step.predicate, step.attribute
    target = _target(subject, step.exact)
    person = rf"(?P<value>{_PERSON})"
    if kind in ("owner", "maintainer", "encoder_maintainer"):
        basic = "owner" if kind == "owner" else "maintainer"
        patterns = _direct_patterns(subject, basic, step.exact)
        patterns += (rf"(?P<value>{_PERSON})\s+is\s+{_ART}{basic}\s+of\s+{_ART}{target}",)
        if kind == "encoder_maintainer":
            patterns += _direct_patterns(subject + " encoder", basic, step.exact)
            patterns += _direct_patterns(subject + " embedding model", basic, step.exact)
        if kind == "owner" and re.fullmatch(_COLLECTION, subject):
            patterns += _direct_patterns(subject+" collection", basic, step.exact)
        return patterns
    if kind == "uses_collection":
        return (rf"{_ART}{target}\s+uses\s+{_ART}(?P<value>{_ID})\s+collection",
                rf"{_ART}(?P<value>{_ID})\s+collection\s+is\s+used\s+by\s+{_ART}{target}")
    if kind == "uses_encoder":
        # Named type suffix is required; no inference from unrelated use edges.
        return (rf"{_ART}{target}(?:\s+collection)?\s+(?:also\s+)?uses\s+{_ART}(?P<value>{_NAMED})\s+(?:encoder|embedding model|embeddings)(?:\s+to\s+(?-i:[a-z][a-z \t\r\n-]{{0,79}}))?",
                rf"{_ART}(?P<value>{_NAMED})\s+(?:encoder|embedding model)\s+is\s+used\s+by\s+{_ART}{target}")
    if kind == "dependency":
        return (rf"{_ART}{target}\s+(?:depends|relies)\s+on\s+{_ART}(?P<value>{_NAMED})",)
    if kind == "quantity":
        patterns = _patterns(ClaimIntent(kind, subject, attr, step.exact))
        # Descriptive object names can have indefinite articles.
        return patterns + (rf"{_ART}{target}\s+has\s+{_ART}{phrase(attr)}\s+of\s+{_QUANTITY}",)
    if kind == "count":
        verb = {"hold":"holds", "contain":"contains", "produce":"produces"}[step.verb]
        return (rf"{_ART}(?:separate\s+)?{target}\s+{verb}\s+(?P<value>{_NUMBER}\s+{phrase(attr)})",)
    if kind == "role":
        return _patterns(ClaimIntent(kind, subject, attr))
    if kind == "unscoped_role":
        role = phrase(attr)
        return (rf"{_ART}{role}\s+is\s+{person}", rf"{person}\s+is\s+{_ART}{role}",
                rf"(?:overall\s+)?(?:accountability|responsibility)\s+rests\s+with\s+{person},\s+the\s+{role}")
    if kind == "contains":
        return (rf"{_ART}{target}\s+contains\s+{_ART}(?P<value>{_NAMED})",)
    return ()


def _relevant(subject, step, text):
    kind = step.predicate
    if kind == "unscoped_role":
        return contains(text, step.attribute)
    if not contains(text, subject):
        return False
    if kind in ("owner", "maintainer", "encoder_maintainer"):
        return _cue(ClaimIntent("owner" if kind == "owner" else "maintainer", subject), text)
    if kind in ("uses_collection", "uses_encoder"):
        return (re.search(r"\b(?:uses?|used|using)\b", text, re.I) is not None and
                re.search(r"\bcollection\b" if kind == "uses_collection" else r"\b(?:encoder|embedding model|embeddings)\b", text, re.I) is not None)
    if kind == "dependency":
        return bool(re.search(r"\b(?:depends?|relies?|dependency)\b", text, re.I))
    if kind == "contains":
        return bool(re.search(r"\b(?:contains?|contained|includes?)\b", text, re.I))
    if kind == "count":
        return contains(text, step.attribute) or bool(re.search(rf"\b{step.verb}s?\b", text, re.I))
    return contains(text, step.attribute)


def _direct_value(subject, step, sentence):
    value = _match_value(_patterns_for(subject, step), sentence)
    if value is not None and step.predicate in ("uses_collection", "uses_encoder", "dependency", "contains") and _subject(value) is None:
        return None
    if value is not None and step.predicate == "dependency" and step.attribute and not normalize(value).endswith(" " + step.attribute):
        return None
    return value


def _role_anchor(subject, step, text):
    # A group name must explicitly match the role's qualifier, and scope
    # must be stated in the same sentence. No nearest-entity heuristic.
    if not safe(text) or not text.endswith('.'):
        return False
    words = step.attribute.split()
    if len(words) < 2:
        return False
    qualifier = phrase(' '.join(words[:-1]))
    scope = phrase(subject)
    team = rf"(?:[a-z]+\s+)?{qualifier}\s+(?:group|team)"
    neutral = r"(?-i:[a-z][a-z0-9 ,'-]{0,180})"
    patterns = (
        rf"(?:in|within)\s+{_ART}{scope},\s+the\s+{team}\s+{neutral}\.",
        rf"the\s+{team}\s+{neutral}\s+for\s+{_ART}{scope}\.",
        rf"{_ART}{scope}['’]s\s+{team}\s+{neutral}\.",
    )
    return any(re.fullmatch(p, text, re.I) for p in patterns)


def _context_value(subject, step, parent, previous, sentence):
    if not (previous and previous.complete and sentence.complete and
            _adjacent(parent, previous, sentence) and safe(previous.text) and safe(sentence.text)):
        return None
    if step.predicate == "role" and _role_anchor(subject, step, previous.text):
        return _match_value((rf"its\s+{phrase(step.attribute)}\s+is\s+(?P<value>{_PERSON})",), sentence)
    if step.predicate == "owner" and re.fullmatch(_COLLECTION, subject):
        # Explicit immediate collection mention, never bind an arbitrary 'it'.
        if re.fullmatch(rf"{_ART}{_NAMED}\s+uses\s+{_ART}{_target(subject, step.exact)}\s+collection\.", previous.text, re.I):
            value = _match_value(_direct_patterns("collection", "owner"), sentence)
            if value is not None:
                return value
    if step.predicate == "uses_encoder" and re.fullmatch(_COLLECTION, subject):
        # A bare collection reference can follow an explicit owner assertion
        # only when that assertion identifies the same collection. The
        # enclosing page must also contain an affirmative typed use of it.
        anchor = _direct_value(subject, Step("owner", exact=True), previous)
        typed = anchor is not None and any(_match_value((rf"{_ART}{_NAMED}\s+uses\s+{_ART}(?P<value>{_target(subject, True)})\s+collection",), s) is not None
                    for s in _sentences(parent) if s.end <= previous.start)
        if typed:
            return _direct_value("collection", Step("uses_encoder"), sentence)
    if step.predicate in ("owner", "maintainer", "quantity"):
        target = _target(subject, step.exact)
        neutral = r"(?-i:[a-z][a-z0-9 ,'-]{0,180})"
        # Lowercase description with a single named grammatical subject.
        description = re.fullmatch(rf"{_ART}{target}\s+is\s+(?P<description>{neutral})\.", previous.text, re.I)
        anchor = bool(description and not re.search(r"\b(?:for|with|of|and|or|to|under|beside|near|another|other)\b", description["description"], re.I))
        # A numeric device property can follow its explicit maintenance
        # statement; this exception is limited to device metrics.
        if step.predicate == "quantity" and normalize(step.attribute) in ("polling interval", "sampling interval", "maximum request budget", "nominal capacity"):
            anchor = anchor or _match_value(_direct_patterns(subject, "maintainer", step.exact), previous) is not None
        if anchor:
            attribute = step.attribute if step.predicate == "quantity" else step.predicate
            value = _QUANTITY if step.predicate == "quantity" else rf"(?P<value>{_PERSON})"
            return _match_value((rf"its\s+{phrase(attribute)}\s+is\s+{value}",), sentence)
    return None


def _semicolon_value(subject, step, sentence):
    # Only two explicit count clauses; do not split away qualifiers or
    # negation. Retain the entire sentence as the proof span.
    if not sentence.complete or not safe(sentence.text) or sentence.text.count(';') != 1:
        return None
    a, b = sentence.text[:-1].split(';')
    if step.predicate == "count":
        verb = {"hold":"holds", "contain":"contains", "produce":"produces"}[step.verb]
        generic = rf"{_ART}(?:separate\s+)?[A-Za-z][A-Za-z -]{{0,100}}\s+{verb}\s+{_NUMBER}\s+{phrase(step.attribute)}"
        if all(re.fullmatch(generic, clause.strip(), re.I) for clause in (a,b)):
            values = [_direct_value(subject, step, _Sentence(clause.strip()+'.',0,0,True)) for clause in (a,b)]
            values = [v for v in values if v is not None]
            return values[0] if len(values) == 1 else None
    if step.predicate == "role":
        # Explicit qualified group and named project in the same semicolon
        # sentence. Both clauses must be affirmative and scope is exact.
        words = step.attribute.split()
        if len(words) >= 2:
            qualifier = phrase(' '.join(words[:-1]))
            team = rf"(?:[a-z]+\s+)?{qualifier}\s+(?:team|group)"
            neutral = r"(?-i:[a-z][a-z0-9 ,'-]{0,180})"
            scope = phrase(subject)
            anchor = re.fullmatch(rf"the\s+{team}\s+{neutral}", a.strip(), re.I)
            if anchor:
                explicit = _match_value((rf"its\s+{phrase(step.attribute)}\s+for\s+{_ART}{scope}\s+is\s+(?P<value>{_PERSON})",), _Sentence(b.strip()+'.',0,0,True))
                if explicit is not None:
                    return explicit
            if _role_anchor(subject, step, a.strip()+'.'):
                return _match_value((rf"its\s+{phrase(step.attribute)}\s+is\s+(?P<value>{_PERSON})",), _Sentence(b.strip()+'.',0,0,True))
    return None


def _scan(subject, step, evidence):
    matches, uncertain = [], False
    for parent in evidence:
        if (contains(parent.text, subject) if subject else contains(parent.text, step.attribute)) and _CORRECTION.search(parent.text):
            uncertain = True
        previous = None
        for sentence in _sentences(parent):
            value = _direct_value(subject, step, sentence)
            start = sentence.start
            if value is None:
                value = _semicolon_value(subject, step, sentence)
            if value is None:
                value = _context_value(subject, step, parent, previous, sentence)
                if value is not None:
                    start = previous.start
            if value is not None:
                matches.append(_Match(value, _span(parent, start, sentence.end)))
            elif _relevant(subject, step, sentence.text):
                uncertain = True
            elif subject and contains(parent.text, subject):
                # Do not silently discard a potentially competing unbound
                # reference anywhere on the same page. The only exception is
                # an exact, immediately preceding statement naming a different
                # collection, followed by an explicit owner statement for it.
                if re.match(r"(?:its|it|the collection|this|that)\b", sentence.text, re.I) and _relevant(subject, step, subject+' '+sentence.text):
                    other_collection = (_direct_value(subject, Step("uses_collection"), previous)
                                        if previous is not None and _adjacent(parent, previous, sentence) else None)
                    distinct_collection = (step.predicate == "owner" and other_collection is not None
                        and normalize(other_collection) != normalize(subject)
                        and re.match(r"the\s+collection\b", sentence.text, re.I)
                        and _match_value(_direct_patterns("collection", "owner"), sentence) is not None)
                    if not distinct_collection:
                        uncertain = True
            previous = sentence
    return matches, uncertain


def _page_key(e):
    c = e.citation
    return (c.document_id, c.document_version, c.content_hash, c.filename,
            c.page_number, c.start_char, c.end_char, e.text)


def _prove_step(subject, step, pages, original):
    numeric = step.predicate in ("quantity", "count", "uses_collection", "uses_encoder", "dependency", "contains")
    global_matches, uncertain = _scan(subject, step, pages)
    # A correction on another page of the same source can invalidate a
    # previously affirmative statement. Use existing conservative cues.
    docs = {p.citation.document_id for p in pages if (contains(p.text, subject) if subject else contains(p.text, step.attribute))}
    uncertain |= any(p.citation.document_id in docs and _CORRECTION.search(p.text)
                     and _relevant(subject, step, subject+' '+p.text) for p in pages)
    status, selected = _choose(global_matches, uncertain, numeric=numeric)
    if status != "supported":
        return status, None
    local_matches, _ = _scan(subject, step, original)
    complete = {_page_key(m.source) for m in global_matches if m.value == selected.value}
    # Publication always cites original chunks, never reconstructed pages.
    eligible = [m for m in local_matches if m.value == selected.value and _page_key(m.source) in complete]
    if not eligible:
        return "unverified", None
    return "supported", sorted(eligible, key=lambda m:(m.source.citation.document_id,m.source.citation.start_char,m.source.citation.chunk_id))[0]


def prove_active_catalog(question, chunks):
    plan = parse_plan(question)
    if plan is None:
        return ClaimProof("unsupported", "Question is outside the generalized bounded proof grammar."), 0
    if (not 0 < len(chunks) <= MAX_CATALOG_CHUNKS
            or sum(len(c.text) for c in chunks.values()) > MAX_CATALOG_CHARS
            or any(not 0 < len(c.text) <= MAX_CHUNK_CHARS for c in chunks.values())):
        return ClaimProof("insufficient", "Bounded source scan exceeds its catalog budget."), 0
    pages = _catalog_pages(chunks)
    if pages is None or any(p.citation.start_char != 0 for p in pages):
        return ClaimProof("unverified", "Active catalog coverage or overlap check failed."), len(chunks)
    # Explicit work bound even for adversarial punctuation-dense documents.
    if sum(len(SentenceSplitter().split(p.text)) for p in pages) > 5000:
        return ClaimProof("insufficient", "Bounded source scan exceeds its sentence budget."), len(chunks)
    original = [Evidence(c.text, 1.0, Citation(f'S{i}',c.document_id,c.filename,c.page_number,
                c.document_version,c.content_hash,c.id,c.start_char,c.end_char))
                for i,c in enumerate(chunks.values(),1)]
    # The new recovery path cannot hide a known conflict in the existing
    # deterministic grammar. It still requires its own complete proof.
    from leangraph_ai.retrieval.facts import DeterministicFactExtractor
    legacy = DeterministicFactExtractor().extract(question, original)
    if legacy.status == "conflicting":
        return ClaimProof("conflicting", "Existing factual extractor found competing or uncertain claims."), len(chunks)
    sources = []
    if plan.container:
        status, edge = _prove_step(plan.container, Step("contains"), pages, original)
        if status != "supported" or normalize(edge.value) != normalize(plan.subject):
            return ClaimProof(status if status != "supported" else "unverified", "Explicit container scope could not be proved."), len(chunks)
        sources.append(edge.source)
    current, seen = plan.subject, {normalize(plan.subject)}
    for i, step in enumerate(plan.steps):
        status, match = _prove_step(current, step, pages, original)
        if status != "supported":
            return ClaimProof(status, "Required bounded source relation is missing, competing or uncertain."), len(chunks)
        sources.append(match.source)
        current = match.value
        if i < len(plan.steps)-1:
            if normalize(current) in seen:
                return ClaimProof("unverified", "Bounded proof path contains a cycle."), len(chunks)
            seen.add(normalize(current))
    if legacy.status == "supported" and normalize(legacy.value) != normalize(current):
        return ClaimProof("unverified", "Bounded proof disagrees with the existing fact representation."), len(chunks)
    unique = {}
    for source in sources:
        unique[(source.citation.chunk_id, source.citation.start_char, source.citation.end_char)] = source
    selected = tuple(replace(s, citation=replace(s.citation, citation_id=f'S{i}')) for i,s in enumerate(unique.values(),1))
    return ClaimProof("supported", "Complete bounded relation proof in the active source catalog.", current, selected,
                      plan.steps[-1].predicate in ("quantity", "count")), len(chunks)
