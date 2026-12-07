"""Deterministic entity candidate extraction without model inference."""
import re
from time import perf_counter
from leangraph_ai.exceptions import GraphStoreError
from .base import BaseExtractionProvider
from .entity_rules import VocabularyEntry, default_rules
from .schemas import EntityMention, ExtractionMetrics, ExtractionResult, SourceSpan
from .sentence_splitter import SentenceSplitter


class DeterministicEntityExtractor(BaseExtractionProvider):
    """Prefer explicit vocabulary, then contextual patterns, then longer spans."""

    def __init__(self, vocabulary: tuple[VocabularyEntry, ...] = (), *, use_default_rules: bool = True):
        if not isinstance(vocabulary, tuple) or len(vocabulary) > 512:
            raise GraphStoreError('Vocabulary must be a tuple of at most 512 entries.')
        if type(use_default_rules) is not bool:
            raise GraphStoreError('use_default_rules must be boolean.')
        seen = {}
        compiled = []
        for entry in vocabulary:
            if not isinstance(entry, VocabularyEntry):
                raise GraphStoreError('Expected VocabularyEntry.')
            key = ' '.join(entry.text.casefold().split())
            if key in seen:
                if seen[key] != entry.entity_type:
                    raise GraphStoreError('Conflicting vocabulary types.')
                continue
            seen[key] = entry.entity_type
            literal = r'\s+'.join(re.escape(word) for word in entry.text.split())
            compiled.append((entry.entity_type, re.compile(r'(?<![\w-])(?:'+literal+r')(?![\w-])', re.IGNORECASE)))
        self._vocabulary = tuple(compiled)
        self._rules = default_rules() if use_default_rules else ()
        self._splitter = SentenceSplitter()

    @property
    def name(self):
        return 'deterministic-entities'

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):
        start = perf_counter()
        candidates = {}
        limit = min(request.config.max_mention_characters, request.config.max_evidence_characters, 1024)
        text = request.chunk.text
        warnings = []

        def add(left, right, kind, priority, confidence):
            # Ignore leading articles caught by title-case patterns.
            article = re.match(r'(?:The|A|An)\s+', text[left:right])
            if article and priority < 100:
                left += article.end()
            if not 0 < right-left <= limit:
                return
            key = (left, right, kind)
            score = (priority, confidence)
            if key not in candidates or score > candidates[key]:
                candidates[key] = score

        for sentence in self._splitter.split(text):
            segment = sentence.extract(text)
            for kind, pattern in self._vocabulary:
                for match in pattern.finditer(segment):
                    add(sentence.start+match.start(), sentence.start+match.end(), kind, 100, 1.0)
            for rule in self._rules:
                for match in rule.pattern.finditer(segment):
                    left, right = match.span('entity')
                    add(sentence.start+left, sentence.start+right, rule.entity_type, rule.priority, rule.confidence)

        ranked = sorted(candidates, key=lambda k: (-candidates[k][0], -(k[1]-k[0]), -candidates[k][1], k[0], k[1], k[2]))
        selected = []
        occupied = bytearray(len(text))
        for left, right, kind in ranked:
            if any(occupied[left:right]):
                continue
            if len(selected) >= request.config.max_entities_per_chunk:
                warnings.append('Entity limit reached; additional candidates omitted.')
                break
            occupied[left:right] = b'\x01' * (right-left)
            selected.append((left,right,kind))
        entities = tuple(EntityMention.create(request, SourceSpan(left,right), kind, candidates[(left,right,kind)][1]) for left,right,kind in sorted(selected))
        return ExtractionResult(request=request, provider=self.name, entities=entities, metrics=ExtractionMetrics(execution_time_ms=(perf_counter()-start)*1000), warnings=tuple(warnings))
