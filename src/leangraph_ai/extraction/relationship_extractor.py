"""Extract explicit binary relationships with exact source evidence."""
import re
from time import perf_counter
from .base import BaseExtractionProvider
from .entity_extractor import DeterministicEntityExtractor
from .relationship_rules import (
    DOCUMENT_REFERENCE, default_relationship_rules, is_supported_statement,
)
from .schemas import ExtractionMetrics, ExtractionResult, RelationshipCandidate, SourceSpan
from .sentence_splitter import SentenceSplitter

_PREFIX = re.compile(r'\s*(?:(?:the|a|an|project)\s+)?', re.IGNORECASE)
_ARTICLE = re.compile(r'\s+(?:the|a|an)\s*$', re.IGNORECASE)
_MODIFIERS = {
    'collection': r'collection',
    'model': r'(?:embedding\s+model|model|encoder|embeddings)',
    'project': r'project',
    'database': r'database',
}
_SCOPE = re.compile(r'In\s+Project\s+[A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,2},\s*')


def _clauses(sentence, text):
    """Keep semicolon boundaries; never turn an unterminated sentence into a fact."""
    statement = sentence.extract(text)
    if not is_supported_statement(statement):
        return
    start = sentence.start
    for end in [sentence.start + m.end() for m in re.finditer(';', statement)] + [sentence.end]:
        left = start
        while left < end and text[left].isspace():
            left += 1
        if left < end:
            yield SourceSpan(left, end)
        start = end


def _strip_subject_modifier(bridge, entity_type):
    modifier = _MODIFIERS.get(entity_type)
    if modifier:
        bridge = re.sub(rf'^\s+{modifier}(?=\s)', ' ', bridge, count=1, flags=re.IGNORECASE)
    return _ARTICLE.sub(' ', bridge)


def _valid_suffix(suffix, entity_type):
    modifier = _MODIFIERS.get(entity_type)
    optional = rf'(?:\s+{modifier})?' if modifier else ''
    # Narrow qualifier: does not resolve an implicit subject or object.
    suffix = DOCUMENT_REFERENCE.sub("", suffix, count=1)
    return re.fullmatch(optional + r'(?:\s+for\s+this\s+fictional\s+project)?\s*[.;]\s*', suffix, re.IGNORECASE) is not None


class DeterministicRelationshipExtractor(BaseExtractionProvider):
    def __init__(self, vocabulary=(), *, use_default_rules=True):
        self._entities = DeterministicEntityExtractor(vocabulary, use_default_rules=use_default_rules)
        self._splitter = SentenceSplitter()
        self._rules = default_relationship_rules()

    @property
    def name(self):
        return 'deterministic-relationships'

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):
        started = perf_counter()
        entity_result = self._entities.extract(request)
        entities = entity_result.entities
        text = request.chunk.text
        relationships = []
        seen = set()
        warnings = list(entity_result.warnings)
        for sentence in self._splitter.split(text):
            for clause in _clauses(sentence, text):
                if clause.length > request.config.max_evidence_characters:
                    continue
                # An explicit project scope is not an endpoint. Retain it in evidence.
                scope = _SCOPE.match(clause.extract(text))
                body_start = clause.start + (scope.end() if scope else 0)
                mentions = sorted((e for e in entities if clause.contains(e.span) and e.span.start >= body_start), key=lambda e: e.span.start)
                matches = []
                if len(mentions) == 3:
                    # Only a complete explicit named collection-use clause.
                    # Do not resolve pronouns or infer unnamed owners.
                    actor, collection, owner = mentions
                    if (
                        actor.entity_type in ('project', 'component', 'organization')
                        and collection.entity_type == 'collection'
                        and owner.entity_type in ('person', 'organization')
                        and _PREFIX.fullmatch(text[body_start:actor.span.start])
                        and re.fullmatch(r'\s+uses\s+(?:the\s+|a\s+|an\s+)?',
                                         text[actor.span.end:collection.span.start], re.IGNORECASE)
                        and re.fullmatch(r'\s+collection\s+owned\s+by\s+',
                                         text[collection.span.end:owner.span.start], re.IGNORECASE)
                        and re.fullmatch(r'\s*[.;]\s*', text[owner.span.end:clause.end])
                    ):
                        matches.extend(((actor, 'uses', collection, 0.90),
                                        (collection, 'owned_by', owner, 0.90)))
                elif len(mentions) == 2:
                    left, right = mentions
                    if not _PREFIX.fullmatch(text[body_start:left.span.start]):
                        continue
                    if not _valid_suffix(text[right.span.end:clause.end], right.entity_type):
                        continue
                    bridge = _strip_subject_modifier(text[left.span.end:right.span.start], left.entity_type)
                    for rule in self._rules:
                        if not rule.pattern.fullmatch(bridge):
                            continue
                        subject, object_ = (right, left) if rule.reverse else (left, right)
                        if rule.predicate in ('owned_by', 'maintained_by') and object_.entity_type not in ('person', 'organization'):
                            continue
                        matches.append((subject, rule.predicate, object_, rule.confidence))
                        break
                for subject, predicate, object_, confidence in matches:
                    candidate = RelationshipCandidate.create(request, subject, predicate, object_, clause,
                        confidence=min(confidence, subject.confidence, object_.confidence), citation_id=f'E{len(relationships)+1}')
                    if candidate.relationship_id in seen:
                        continue
                    if len(relationships) >= request.config.max_relationships_per_chunk:
                        warnings.append('Relationship limit reached; additional candidates omitted.')
                        return self._build_result(request, entities, relationships, warnings, started)
                    relationships.append(candidate)
                    seen.add(candidate.relationship_id)
        return self._build_result(request, entities, relationships, warnings, started)

    def _build_result(self, request, entities, relationships, warnings, started):
        return ExtractionResult(request=request, provider=self.name, entities=entities, relationships=tuple(relationships),
            warnings=tuple(warnings), metrics=ExtractionMetrics(execution_time_ms=(perf_counter()-started)*1000))

    def close(self):
        self._entities.close()
