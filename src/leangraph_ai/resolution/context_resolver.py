"""Opt-in, same-chunk definite-reference recovery with original evidence.

No pronoun guessing, no permanent aliases, no cross-chunk inference.
"""
import re
from time import perf_counter
from leangraph_ai.extraction import (
    BaseExtractionProvider, DeterministicRelationshipExtractor, ExtractionMetrics,
    ExtractionResult, RelationshipCandidate, SentenceSplitter, SourceSpan,
)
from leangraph_ai.extraction.relationship_rules import is_supported_statement
from leangraph_ai.graph.schemas import normalize_name
from leangraph_ai.exceptions import GraphStoreError
from .schemas import ResolutionConfig

_REFERENCE = re.compile(r"The\s+(collection|pipeline)\s+uses\s+(?:the\s+|an?\s+)?", re.I)
# Only a simple model object or a narrowly bounded coordinated retrieval statement.
_SUFFIX = re.compile(r"\s+(?:embeddings|encoder|model)(?:,\s+retrieves\s+up\s+to\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+passages\s+by\s+default\s+and\s+attaches\s+document\s+and\s+page\s+citations)?\s*\.", re.I)


class ContextualRelationshipExtractor(BaseExtractionProvider):
    """Extend explicit extraction with a narrow adjacent-sentence rule."""
    def __init__(self, vocabulary=(), *, use_default_rules=True, resolution_config=None):
        # Choosing this provider is explicit opt-in; a supplied config can disable it.
        self.resolution_config = (ResolutionConfig(allow_context=True)
                                  if resolution_config is None else resolution_config)
        if not isinstance(self.resolution_config, ResolutionConfig):
            raise GraphStoreError('Expected ResolutionConfig.')
        self.explicit = DeterministicRelationshipExtractor(vocabulary, use_default_rules=use_default_rules)
        self.splitter = SentenceSplitter()

    @property
    def name(self):
        return "contextual-relationships"

    @property
    def requires_llm(self):
        return False

    def _extract(self, request):
        started = perf_counter()
        result = self.explicit.extract(request)
        text = request.chunk.text
        sentences = self.splitter.split(text)
        entities = {e.mention_id: e for e in result.entities}
        relationships = list(result.relationships)
        warnings = list(result.warnings)
        # A truncated entity inventory cannot establish uniqueness safely.
        pairs = () if (not self.resolution_config.allow_context or
                       any('Entity limit' in w for w in warnings)) else zip(sentences, sentences[1:])
        for previous, current in pairs:
            old, new = previous.extract(text), current.extract(text)
            gap = text[previous.end:current.start]
            # No paragraph breaks, headings, uncertain statements or semicolon lists.
            if ((previous.start == 0 and request.chunk.start_char != 0)
                    or not gap.isspace() or re.search(r"\n[ \t\r]*\n", gap)
                    or not is_supported_statement(old) or not is_supported_statement(new)
                    or ';' in old or ';' in new):
                continue
            ref = _REFERENCE.match(new)
            if not ref:
                continue
            kind = ref.group(1).lower()
            antecedents = [e for e in result.entities if previous.contains(e.span)
                           and (e.entity_type == 'collection' if kind == 'collection' else
                                e.entity_type == 'component' and normalize_name(e.text).endswith(' pipeline'))]
            # Even repeated occurrences are conservatively ambiguous.
            if len(antecedents) != 1:
                continue
            antecedent = antecedents[0]
            # Require a previously extracted complete explicit fact anchoring the antecedent.
            anchor = any(r.evidence_span == previous and (
                (kind == 'collection' and r.predicate == 'uses' and r.object_mention_id == antecedent.mention_id)
                or (kind == 'pipeline' and r.predicate == 'owned_by' and r.subject_mention_id == antecedent.mention_id)
            ) for r in result.relationships)
            if not anchor:
                continue
            objects = [e for e in result.entities if current.contains(e.span)]
            if len(objects) != 1 or objects[0].entity_type != 'model':
                continue
            obj = objects[0]
            if obj.span.start != current.start + ref.end() or not _SUFFIX.fullmatch(text[obj.span.end:current.end]):
                continue
            span = SourceSpan(previous.start, current.end)
            if span.length > request.config.max_evidence_characters:
                continue
            if len(relationships) >= request.config.max_relationships_per_chunk:
                warnings.append('Contextual relationship limit reached.')
                break
            candidate = RelationshipCandidate.create(request, antecedent, 'uses', obj, span,
                confidence=min(0.8, antecedent.confidence, obj.confidence), citation_id=f'E{len(relationships)+1}')
            relationships.append(candidate)
        return ExtractionResult(request, self.name, result.entities, tuple(relationships),
            ExtractionMetrics(execution_time_ms=(perf_counter()-started)*1000), tuple(warnings))

    def close(self):
        self.explicit.close()
