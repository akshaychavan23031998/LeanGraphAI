"""Bounded, independent evidence proofs for opt-in recovery.

This is not a general entailment model. It proves a small, explicit relation
algebra using complete affirmative statements and exact source spans. It never
trusts a model's claimed proof, guesses a missing edge, converts units, or
promotes a retrieved name/number just because it appears in the source.
Consistency is checked over the supplied retrieved candidates, not the entire
corpus. Unrecognized assertions and ambiguous contextual references fail closed.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import re
from time import perf_counter

from leangraph_ai.extraction.sentence_splitter import SentenceSplitter
from leangraph_ai.retrieval.citations import Citation, Evidence
from leangraph_ai.retrieval.question_intent import direct_intent
from leangraph_ai.retrieval.validation import AnswerSupportValidator, ValidationResult

MAX_EVIDENCE = 32
MAX_CHUNK_CHARS = 20_000
MAX_TOTAL_CHARS = 128_000
MAX_QUESTION_CHARS = 1024
MAX_ANSWER_CHARS = 512
MAX_CATALOG_CHUNKS = 256
MAX_CATALOG_CHARS = 1_000_000
MAX_CATALOG_PAGE_CHARS = 40_000

_PERSON = r"(?-i:[A-Z][a-z]+(?:[-'’][A-Z][a-z]+)*(?:\s+[A-Z][a-z]+(?:[-'’][A-Z][a-z]+)*){1,3})"
# Units are exact, case-sensitive strings. No scaling or conversion.
_QUANTITY = r"(?P<number>[+-]?\d{1,12}(?:\.\d{1,8})?)\s*(?P<unit>[%A-Za-zµμ°][A-Za-z0-9µμ°%/^²³·-]{0,19})"
_NAME = r"[\w][\w .'-]{0,159}"
_COLLECTION = r"[A-Za-z][A-Za-z0-9_.-]{0,95}"
_UNSAFE = re.compile(
    r"\b(?:not|never|no|none|unknown|unspecified|may|might|could|would|should|will|"
    r"possibly|probably|perhaps|if|unless|whether|former|formerly|previous|previously|"
    r"example|hypothetical|assume|suppose|reported|reportedly|allegedly|claims?|claimed|"
    r"proposed|planned|expected|uncertain|unconfirmed|target|approximately|about|"
    r"at least|at most|incorrect|false|unverified|disputed|draft|rumou?r|"
    r"purported|suggests?|believes?|says?|said|told|states?|mentions?|discusses?|describes?|"
    r"unapproved|tentative|illustrative|denies|according to)\b|"
    r"\b\w+n['’]t\b|[\"“”‘]|(?<!\w)'|'(?!\w)|\?", re.I,
)
_CORRECTION = re.compile(
    r"\b(?:retract(?:ed|s)?|supersed(?:ed|es)|correction|incorrect|"
    r"conflicting|contradict(?:s|ed|ory)?|disagree(?:s|d)?|not true|false|fabricat(?:ed|ion)|"
    r"hypothetical|counterexample|rejected claim|unverified claim|unconfirmed claim|fictional example)\b", re.I,
)
_ROLE = re.compile(r"(?:[A-Za-z][A-Za-z-]*\s+){0,4}(?:owner|lead|manager|director|maintainer|coordinator|supervisor|administrator|officer|engineer|representative)", re.I)


def normalize(text):
    return " ".join(text.split()).casefold()


def clean_subject(text):
    text = re.sub(r"^the\s+", "", " ".join(text.split()), flags=re.I)
    if normalize(text) in {"collection", "model", "controller", "project", "team", "service", "system", "it", "they", "this", "that", "device", "component", "battery", "engine"}:
        return None
    if not re.fullmatch(_NAME, text) or re.search(r"\b(?:and|or|of|in|which|that|through|used by|responsible for)\b", text, re.I):
        return None
    return text


def phrase(text):
    return r"\s+".join(re.escape(word) for word in text.split())


def contains(text, value):
    return bool(re.search(rf"(?<![\w.-]){phrase(value)}(?![\w-]|\.(?=\w))", text, re.I))


def safe(text):
    return not _UNSAFE.search(text) and not _CORRECTION.search(text)


@dataclass(frozen=True, slots=True)
class ClaimIntent:
    kind: str
    subject: str
    attribute: str = ""
    exact_subject: bool = False


def claim_intent(question):
    if not isinstance(question, str) or len(question) > MAX_QUESTION_CHARS:
        return None
    text = " ".join(question.split()).rstrip("?").strip()
    chain = re.fullmatch(r"who owns the collection used by (.+)", text, re.I)
    if chain:
        subject = clean_subject(chain[1])
        return ClaimIntent("collection_owner", subject) if subject else None
    direct = direct_intent(question)
    if direct:
        subject = clean_subject(direct.subject)
        return ClaimIntent(direct.attribute, subject) if subject else None
    scoped = re.fullmatch(r"(who|what) is (?:the )?(.+?) of (.+)", text, re.I)
    if not scoped:
        return None
    subject = clean_subject(scoped[3])
    attr = scoped[2].strip()
    if not subject or not re.fullmatch(r"[A-Za-z][A-Za-z -]{0,79}", attr) or len(attr.split()) > 6:
        return None
    if scoped[1].casefold() == "who" and _ROLE.fullmatch(attr):
        return ClaimIntent("role", subject, attr)
    if scoped[1].casefold() == "what":
        return ClaimIntent("quantity", subject, attr)
    return None


@dataclass(frozen=True, slots=True)
class ClaimProof:
    status: str
    reason: str
    value: str | None = None
    sources: tuple[Evidence, ...] = ()
    numeric: bool = False


@dataclass(frozen=True, slots=True)
class _Match:
    value: str
    source: Evidence


@dataclass(frozen=True, slots=True)
class _Sentence:
    text: str
    start: int
    end: int
    complete: bool


def _span(parent, start, end):
    return Evidence(parent.text[start:end], parent.similarity,
                    replace(parent.citation, start_char=parent.citation.start_char + start,
                            end_char=parent.citation.start_char + end))


def _body_offset(parent):
    """Recognize a deliberately narrow, neutral page-header layout.

    Only initial page chunks can have a removable banner. A banner must be
    uppercase metadata with a separator and a document-type word, followed
    by a short alphabetic heading. Never strip uncertain/reported headings.
    Unrecognized layouts remain part of the sentence (and cannot be guessed).
    """
    if parent.citation.start_char != 0:
        return 0
    lines = parent.text.splitlines(keepends=True)
    if len(lines) < 3:
        return 0
    banner, heading = (line.strip() for line in lines[:2])
    if (len(banner) <= 120 and re.fullmatch(r"[A-Z0-9 /|&_-]+", banner)
            and ("/" in banner or "|" in banner)
            and re.search(r"\b(?:CORPUS|MANUAL|DOCUMENT|HANDBOOK|SPECIFICATION|REFERENCE)\b", banner)
            and re.fullmatch(r"[A-Za-z][A-Za-z -]{0,65}", heading)
            and 1 <= len(heading.split()) <= 6
            and safe(banner) and safe(heading)):
        return len(lines[0]) + len(lines[1])
    return 0


def _sentences(parent):
    offset = _body_offset(parent)
    text = parent.text[offset:]
    for index, span in enumerate(SentenceSplitter().split(text)):
        sentence = span.extract(text)
        start, end = offset + span.start, offset + span.end
        # A leading fragment of a noninitial chunk is not a complete proof.
        complete = (sentence.endswith(".") and "?" not in sentence
                    and not (index == 0 and parent.citation.start_char != 0))
        yield _Sentence(sentence, start, end, complete)


def _adjacent(parent, first, second):
    gap = parent.text[first.end:second.start]
    return bool(gap and gap.isspace() and not re.search(r"\n[ \t\r]*\n", gap))


def _match_value(patterns, sentence):
    if not sentence.complete or not safe(sentence.text):
        return None
    for pattern in patterns:
        match = re.fullmatch(pattern, sentence.text[:-1].strip(), re.I)
        if match:
            if "number" in match.groupdict():
                number, unit = match["number"], match["unit"]
                return number + ("" if unit == "%" else " ") + unit
            return " ".join(match["value"].split())
    return None


def _direct_patterns(subject, kind, exact_subject=False):
    target = phrase(subject)
    if exact_subject:
        target = rf"(?-i:{target})"
    verb, passive = ("owns", "owned") if kind == "owner" else ("maintains", "maintained")
    return (
        rf"(?P<value>{_PERSON})\s+{verb}\s+(?:the\s+)?{target}",
        rf"(?:the\s+)?{target}\s+is\s+{passive}\s+by\s+(?P<value>{_PERSON})",
        rf"(?:the\s+)?{kind}\s+of\s+(?:the\s+)?{target}\s+is\s+(?P<value>{_PERSON})",
        rf"(?:the\s+)?{target}['’]s\s+{kind}\s+is\s+(?P<value>{_PERSON})",
    )


def _uses_pattern(subject=None):
    target = phrase(subject) if subject else _NAME
    return rf"(?:the\s+)?{target}\s+uses\s+(?:the\s+)?(?P<value>{_COLLECTION})\s+collection"


def _patterns(intent):
    subject, attr = phrase(intent.subject), phrase(intent.attribute)
    if intent.kind in ("owner", "maintainer"):
        return _direct_patterns(intent.subject, intent.kind, intent.exact_subject)
    if intent.kind == "uses_collection":
        return (_uses_pattern(intent.subject),)
    value = _QUANTITY if intent.kind == "quantity" else rf"(?P<value>{_PERSON})"
    patterns = (
        rf"(?:the\s+)?{attr}\s+of\s+(?:the\s+)?{subject}\s+is\s+{value}",
        rf"(?:the\s+)?{subject}['’]s\s+{attr}\s+is\s+{value}",
    )
    if intent.kind == "quantity":
        patterns += (rf"(?:the\s+)?{subject}\s+has\s+(?:a\s+|an\s+|the\s+)?{attr}\s+of\s+{value}",)
    return patterns


def _cue(intent, text):
    if intent.kind == "owner":
        return bool(re.search(r"\b(?:owns?|owned|owner|ownership|belongs?)\b", text, re.I))
    if intent.kind == "maintainer":
        return bool(re.search(r"\b(?:maintains?|maintained|maintainer|maintenance)\b", text, re.I))
    if intent.kind == "uses_collection":
        return bool(re.search(r"\bcollection\b", text, re.I) and re.search(r"\b(?:uses?|used|using|collection)\b", text, re.I))
    return contains(text, intent.attribute)


def _contextual_role(intent, parent, previous, current):
    """Only an explicit project subject or matching named team antecedent.

    'Its project coordinator' following a team subject is deliberately not
    treated as a project-level assignment. General coreference is unsupported.
    """
    if intent.kind != "role" or not intent.subject.casefold().startswith("project "):
        return None
    if not (previous.complete and current.complete and _adjacent(parent, previous, current)
            and safe(previous.text) and safe(current.text)):
        return None
    target, attr = phrase(intent.subject), phrase(intent.attribute)
    role = re.fullmatch(rf"(?:Its|The)\s+{attr}\s+is\s+(?P<value>{_PERSON})\.", current.text, re.I)
    if not role:
        return None
    # Explicit named project is the preceding grammatical subject.
    explicit = re.fullmatch(rf"{target}\s+(?:is|has|coordinates|operates|manages|runs|supports)\s+(?P<description>[^.!?;]+)\.", previous.text, re.I)
    if explicit and (not normalize(intent.attribute).startswith("project ")
                     or re.search(r"\b(?:team|person|organization|company|department)\b", explicit["description"], re.I)
                     or re.search(r"[A-Z]", explicit["description"])):
        explicit = None
    # A named team can establish only its matching qualified role in a project.
    team = re.fullmatch(rf"In\s+(?:the\s+fictional\s+)?{target},\s+the\s+(?P<team>[A-Za-z-]+)\s+team\s+(?P<description>[^.!?;]+)\.", previous.text, re.I)
    if team and (re.search(r"\b(?:team|organization|company|department)\b", team["description"], re.I)
                 or re.search(r"[A-Z]", team["description"])):
        team = None
    if not explicit and not (team and normalize(intent.attribute).startswith(normalize(team["team"]) + " ")):
        return None
    # Any additional named project in the anchor makes scope ambiguous.
    # Count the word Project rather than rely on capitalization heuristics.
    if len(re.findall(r"\bproject\b", previous.text, re.I)) != 1:
        return None
    return " ".join(role["value"].split())


def _scan(intent, evidence, *, strict_references=False):
    matches = []
    uncertain = False
    patterns = _patterns(intent)
    for parent in evidence:
        sentences = list(_sentences(parent))
        # A source-level correction or explicit hypothetical framing can
        # change the meaning of an otherwise affirmative sentence.
        if contains(parent.text, intent.subject) and _CORRECTION.search(parent.text):
            uncertain = True
        for index, sentence in enumerate(sentences):
            previous = sentences[index - 1] if index else None
            value = _match_value(patterns, sentence)
            start = sentence.start
            if value is None and previous is not None:
                if intent.kind == "owner" and re.fullmatch(_COLLECTION, intent.subject):
                    # Bind 'the collection' only to the immediately preceding
                    # complete explicit uses statement naming that collection.
                    collection = _match_value((_uses_pattern(),), previous)
                    if collection and (collection == intent.subject if intent.exact_subject else normalize(collection) == normalize(intent.subject)) and _adjacent(parent, previous, sentence):
                        value = _match_value(_direct_patterns("collection", "owner"), sentence)
                        if value is not None:
                            start = previous.start
                        elif (_cue(intent, sentence.text) and
                              re.search(r"\b(?:the|this|that|its)\s+collection\b", sentence.text, re.I)):
                            uncertain = True
                if value is None:
                    value = _contextual_role(intent, parent, previous, sentence)
                    if value is not None:
                        start = previous.start
            if value is not None:
                matches.append(_Match(value, _span(parent, start, sentence.end)))
            elif (intent.kind == "owner" and intent.exact_subject
                  and contains(parent.text, intent.subject) and _cue(intent, sentence.text)
                  and re.search(r"\b(?:the|this|that|its)\s+collection\b", sentence.text, re.I)):
                uncertain = True
            elif contains(sentence.text, intent.subject) and _cue(intent, sentence.text):
                # An unrecognized or nonaffirmative assignment concerning the
                # same subject/relation may be a competing claim. Fail closed.
                # Project introductions mentioning a role are not automatically
                # treated as an assignment unless they use an assignment cue.
                uncertain = True
            elif previous is not None and intent.kind == "role" and contains(previous.text, intent.subject) and _cue(intent, sentence.text):
                if _adjacent(parent, previous, sentence):
                    uncertain = True
            elif (strict_references and contains(parent.text, intent.subject)
                  and _cue(intent, sentence.text)
                  and (re.search(r"\b(?:it|its|they|their|this|that)\b", sentence.text, re.I)
                       or (intent.kind in ("quantity", "role") and re.match(
                           rf"(?:the\s+)?{phrase(intent.attribute)}\b", sentence.text, re.I)))):
                # An unresolved reference on a page mentioning the subject
                # may be competing evidence. Do not guess its antecedent.
                uncertain = True
    return matches, uncertain


def _key(value, numeric):
    # Preserve unit capitalization and exact numeric spelling for quantities.
    return " ".join(value.split()) if numeric else normalize(value)


def _choose(matches, uncertain, numeric=False):
    if len({_key(m.value, numeric) for m in matches}) > 1:
        return "conflicting", None
    if uncertain:
        return "unverified", None
    if not matches:
        return "insufficient", None
    return "supported", sorted(matches, key=lambda m: (-m.source.similarity, m.source.citation.document_id,
                                                       m.source.citation.start_char, m.source.citation.chunk_id))[0]


def _merge_sources(matches, original):
    # One context item per chunk, retaining the complete span envelope when
    # multiple proof edges originate in a single chunk.
    spans = {}
    for match in matches:
        source = match.source
        key = AnswerSupportValidator._identity(source.citation)[:6]
        old = spans.get(key)
        low, high = source.citation.start_char, source.citation.end_char
        spans[key] = (min(old[0], low), max(old[1], high)) if old else (low, high)
    merged = []
    for key, (low, high) in spans.items():
        parent = next((item for item in original if AnswerSupportValidator._identity(item.citation)[:6] == key
                       and item.citation.start_char <= low < high <= item.citation.end_char), None)
        if parent is None:
            return ()
        merged.append(_span(parent, low - parent.citation.start_char, high - parent.citation.start_char))
    return tuple(merged)


def prepare_claim_proof(question, original):
    intent = claim_intent(question)
    if intent is None:
        return ClaimProof("unsupported", "Question is outside the bounded recovery grammar.")
    if (not original or len(original) > MAX_EVIDENCE
            or any(len(item.text) > MAX_CHUNK_CHARS for item in original)
            or sum(len(item.text) for item in original) > MAX_TOTAL_CHARS):
        return ClaimProof("insufficient", "Claim evidence is missing or exceeds the proof budget.")
    validator = AnswerSupportValidator()
    if (any(item.citation.page_number < 1 or item.citation.document_version < 1
            or item.citation.start_char < 0 or not item.citation.document_id
            or not item.citation.chunk_id or not item.citation.content_hash
            or not item.citation.filename for item in original)
            or not validator._validate_evidence(original, original)):
        return ClaimProof("invalid_citations", "Claim evidence has invalid source provenance.")
    numeric = intent.kind == "quantity"
    if intent.kind == "collection_owner":
        first = ClaimIntent("uses_collection", intent.subject)
        status, edge = _choose(*_scan(first, original), numeric=True)  # preserve identifier case
        if status != "supported":
            return ClaimProof(status, "Collection identity is missing, competing or uncertain.")
        second = ClaimIntent("owner", edge.value, exact_subject=True)
        status, owner = _choose(*_scan(second, original))
        if status != "supported":
            return ClaimProof(status, "Collection ownership is missing, competing or uncertain.")
        value, matches = owner.value, (edge, owner)
    else:
        status, match = _choose(*_scan(intent, original), numeric=numeric)
        if status != "supported":
            return ClaimProof(status, "Claim is missing, competing or uncertain in retrieved evidence.")
        value, matches = match.value, (match,)
    sources = _merge_sources(matches, original)
    if not sources:
        return ClaimProof("invalid_citations", "Complete proof spans could not be reconstructed.")
    return ClaimProof("supported", "Complete bounded proof in retrieved evidence.", value, sources, numeric)


def collection_recovery_target(question, original):
    """Permit one follow-up only for a unique first edge and absent second edge.

    An uncertain or competing edge is terminal, not a reason to retrieve
    until a preferred answer appears. The expanded candidate set must still
    be verified from scratch.
    """
    intent = claim_intent(question)
    if (intent is None or intent.kind != "collection_owner" or not original
            or len(original) > MAX_EVIDENCE
            or any(len(item.text) > MAX_CHUNK_CHARS for item in original)
            or sum(len(item.text) for item in original) > MAX_TOTAL_CHARS
            or not AnswerSupportValidator()._validate_evidence(original, original)):
        return None
    status, edge = _choose(*_scan(ClaimIntent("uses_collection", intent.subject), original), numeric=True)
    if status != "supported":
        return None
    status, _ = _choose(*_scan(ClaimIntent("owner", edge.value, exact_subject=True), original))
    return edge.value if status == "insufficient" else None


def merge_recovery_evidence(original, additional):
    """Deduplicate exact source spans and assign unique local citation IDs.

    Each retrieval batch must have valid provenance; conflicting text at
    an identical source location is rejected rather than silently replaced.
    """
    validator = AnswerSupportValidator()
    if not (validator._validate_evidence(original, original)
            and validator._validate_evidence(additional, additional)):
        return None
    merged = {}
    for item in [*original, *additional]:
        key = validator._identity(item.citation)
        if key in merged and merged[key].text != item.text:
            return None
        if key not in merged:
            merged[key] = item
    if (len(merged) > MAX_EVIDENCE
            or sum(len(item.text) for item in merged.values()) > MAX_TOTAL_CHARS
            or any(len(item.text) > MAX_CHUNK_CHARS for item in merged.values())):
        return None
    return [replace(item, citation=replace(item.citation, citation_id=f"S{index}"))
            for index, item in enumerate(merged.values(), 1)]


def proof_context_complete(proof, context, original):
    if proof.status != "supported" or not context or not proof.sources:
        return False
    validator = AnswerSupportValidator()
    if not validator._validate_evidence(context, original):
        return False
    # Exact context spans (with new citation IDs) must match all proof spans.
    # Do not allow extra unrelated sources or an omitted intermediate edge.
    expected = {(validator._identity(item.citation), item.text) for item in proof.sources}
    supplied = {(validator._identity(item.citation), item.text) for item in context}
    return expected == supplied and len(context) == len(proof.sources)


def validate_generated_claim(question, answer, context, original, *, allow_equivalent_statement=False):
    """Validate a single concise model-proposed value against a fresh proof."""
    start = perf_counter()
    def result(status, reason, citations=None, expected=None):
        return ValidationResult(status=status, reason=reason, expected_value=expected,
                                citations=citations or [], execution_time_ms=(perf_counter()-start)*1000)
    if not isinstance(answer, str) or not answer.strip() or len(answer) > MAX_ANSWER_CHARS:
        return result("unverified", "Generated claim is empty or exceeds the answer budget.")
    proof = prepare_claim_proof(question, original)
    if proof.status != "supported":
        status = proof.status if proof.status != "unsupported" else "unverified"
        return result(status, proof.reason)
    if not proof_context_complete(proof, context, original):
        return result("invalid_citations", "Generated claim context does not contain the complete original proof.")
    # Accept only a value followed by citation IDs. No arbitrary additional
    # clauses, quoted claims, unsupported prose or citations inside the value.
    citation_tail = (r"\[S[1-9][0-9]*\](?:\s*,?\s*\[S[1-9][0-9]*\])*"
                     if allow_equivalent_statement else r"(?:\[S[1-9][0-9]*\]\s*)+")
    match = re.fullmatch(r"\s*([^\[\]\r\n]+?)\s+(" + citation_tail + r")\s*\.?\s*", answer)
    if not match:
        return result("unverified", "Generated claim must contain only one value and its citations.")
    ids = AnswerSupportValidator.CITATION_PATTERN.findall(match[2])
    available = {item.citation.citation_id: item.citation for item in context}
    if len(ids) != len(set(ids)) or set(ids) != set(available):
        return result("invalid_citations", "Generated claim does not cite every required proof span exactly once.")
    body = match[1].strip().rstrip(".")
    if _key(body, proof.numeric) != _key(proof.value, proof.numeric):
        equivalent = None
        if allow_equivalent_statement:
            intent = claim_intent(question)
            if intent and intent.kind in ("owner", "maintainer", "role", "quantity"):
                equivalent = _match_value(_patterns(intent), _Sentence(body + ".", 0, len(body)+1, True))
            elif intent and intent.kind == "collection_owner":
                # A complete conclusion is permitted only for the exact
                # independently proven chain and every required citation.
                target = phrase(intent.subject)
                patterns = (
                    rf"(?P<value>{_PERSON})\s+owns\s+the\s+collection\s+used\s+by\s+(?:the\s+)?{target}",
                    rf"the\s+collection\s+used\s+by\s+(?:the\s+)?{target}\s+is\s+owned\s+by\s+(?P<value>{_PERSON})",
                )
                equivalent = _match_value(patterns, _Sentence(body + ".", 0, len(body)+1, True))
        if equivalent is None or _key(equivalent, proof.numeric) != _key(proof.value, proof.numeric):
            return result("contradicted", "Generated value does not match the independently established proof.")
    return result("supported", "Generated value matches a complete bounded source proof.",
                  [available[identifier] for identifier in ids], proof.value)


# The active catalog is bound by HybridEngine for exactly one vector call.
# A standalone engine cannot assert active publication merely from retrieval.
_ACTIVE_REVIEW = ContextVar("leangraph_active_claim_review", default=None)


@contextmanager
def bind_active_claim_review(engine, review):
    token = _ACTIVE_REVIEW.set((engine, review))
    try:
        yield
    finally:
        _ACTIVE_REVIEW.reset(token)


def review_active_claim(engine, request, retrieval, original, proof):
    binding = _ACTIVE_REVIEW.get()
    if binding is None or binding[0] is not engine:
        return ClaimProof("unverified", "Active source catalog is unavailable for proof publication.")
    return binding[1](request, retrieval, original, proof)


def _catalog_pages(chunks):
    """Reconstruct contiguous indexed page windows solely for consistency scans.

    Overlaps must agree byte-for-character; gaps are not silently filled.
    These synthetic scan windows must NEVER be used as returned citations.
    The active chunk catalog is not a guarantee of full original PDF coverage.
    """
    if not 0 < len(chunks) <= MAX_CATALOG_CHUNKS:
        return None
    groups = {}
    total = 0
    for chunk in chunks.values():
        total += len(chunk.text)
        if (total > MAX_CATALOG_CHARS or not 0 < len(chunk.text) <= MAX_CHUNK_CHARS
                or chunk.start_char < 0 or chunk.end_char - chunk.start_char != len(chunk.text)):
            return None
        key = (chunk.document_id, chunk.document_version, chunk.content_hash,
               chunk.filename, chunk.page_number)
        groups.setdefault(key, []).append(chunk)
    pages = []
    for index, (key, group) in enumerate(sorted(groups.items()), 1):
        group.sort(key=lambda c: (c.start_char, c.end_char, c.id))
        first = group[0]
        start, end, text = first.start_char, first.end_char, first.text
        for chunk in group[1:]:
            if chunk.start_char > end:
                return None
            overlap = min(end, chunk.end_char) - chunk.start_char
            left = chunk.start_char - start
            if text[left:left + overlap] != chunk.text[:overlap]:
                return None
            if chunk.end_char > end:
                text += chunk.text[overlap:]
                end = chunk.end_char
            if len(text) > MAX_CATALOG_PAGE_CHARS:
                return None
        doc, version, digest, filename, page = key
        pages.append(Evidence(text, 0.0, Citation(f"S{index}", doc, filename, page,
                             version, digest, f"scan-only-{index}", start, end)))
    return pages


def verify_catalog_claim(question, original, proof, chunks):
    """Verify candidate provenance and compare against all bounded active chunks.

    This checks recognized relations and uncertainty cues, not unrestricted
    entailment or all possible paraphrases. Exceeding a budget, unknown scope,
    incomplete proof, conflicting pages or incompatible overlaps fail closed.
    Only the original retrieved, independently proven spans are publishable.
    """
    fresh = prepare_claim_proof(question, original)
    if (proof.status != "supported" or fresh.status != "supported"
            or proof.value != fresh.value or proof.numeric != fresh.numeric
            or proof.sources != fresh.sources):
        return ClaimProof("unverified", "Candidate proof could not be reproduced.")
    for item in [*original, *fresh.sources]:
        c = item.citation
        chunk = chunks.get(c.chunk_id)
        if (chunk is None or (c.document_id, c.document_version, c.content_hash,
                c.filename, c.page_number) != (chunk.document_id, chunk.document_version,
                chunk.content_hash, chunk.filename, chunk.page_number)):
            return ClaimProof("invalid_citations", "Claim evidence is outside the active source catalog.")
        left, right = c.start_char - chunk.start_char, c.end_char - chunk.start_char
        if not 0 <= left < right <= len(chunk.text) or chunk.text[left:right] != item.text:
            return ClaimProof("invalid_citations", "Claim evidence differs from the active source catalog.")
    pages = _catalog_pages(chunks)
    if pages is None:
        return ClaimProof("unverified", "Active catalog consistency budget or coverage check failed.")
    intent = claim_intent(question)
    if intent is None:
        return ClaimProof("unverified", "Claim is outside the bounded consistency grammar.")
    relations = [intent]
    if intent.kind == "collection_owner":
        first = ClaimIntent("uses_collection", intent.subject)
        status, edge = _choose(*_scan(first, original), numeric=True)
        if status != "supported":
            return ClaimProof("unverified", "Collection identity could not be reproduced.")
        relations = [first, ClaimIntent("owner", edge.value, exact_subject=True)]

    def page_span(item):
        c = item.citation
        # Scan-only page windows have synthetic chunk IDs. Exact document,
        # version, page, offsets and text still must match the retrieved proof.
        return (c.document_id, c.document_version, c.content_hash, c.filename,
                c.page_number, c.start_char, c.end_char, item.text)

    for relation in relations:
        numeric = relation.kind in ("quantity", "uses_collection")
        local_status, local_match = _choose(*_scan(relation, original), numeric=numeric)
        if local_status != "supported":
            return ClaimProof("unverified", "Required proof edge could not be reproduced.")
        global_matches, uncertain = _scan(relation, pages, strict_references=True)
        # A correction on another indexed page of the same document can
        # invalidate an otherwise affirmative assertion. This is deliberately
        # conservative and limited to recognized correction/relation cues.
        subject_docs = {p.citation.document_id for p in pages if contains(p.text, relation.subject)}
        uncertain = uncertain or any(p.citation.document_id in subject_docs
            and _CORRECTION.search(p.text) and _cue(relation, p.text) for p in pages)
        global_status, global_match = _choose(global_matches, uncertain, numeric=numeric)
        if global_status != "supported":
            return ClaimProof(global_status, "Active catalog contains competing, uncertain or incomplete claim evidence.")
        if _key(global_match.value, numeric) != _key(local_match.value, numeric):
            return ClaimProof("conflicting", "Retrieved proof disagrees with the active catalog.")
        if not any(_key(m.value, numeric) == _key(local_match.value, numeric)
                   and page_span(m.source) == page_span(local_match.source) for m in global_matches):
            return ClaimProof("unverified", "Retrieved proof span is not complete in the active page context.")
    return replace(fresh, reason="Complete bounded source proof checked against the active indexed catalog.")
