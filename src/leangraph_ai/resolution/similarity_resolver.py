"""Bounded lexical suggestions, never a similarity-based identity selection."""
from time import perf_counter
from leangraph_ai.extraction.schemas import ExtractionMetrics, validate_confidence
from leangraph_ai.graph.schemas import normalize_name
from .exact_resolver import ExactEntityResolver
from .schemas import ResolutionCandidate, ResolutionResult


def lexical_similarity(left, right):
    a, b = normalize_name(left), normalize_name(right)
    # Character bigram Dice plus token Jaccard. Linear in input length,
    # rather than a quadratic edit-distance scan over every alias.
    def bigrams(value):
        padded = "^" + value + "$"
        return {padded[i:i+2] for i in range(len(padded)-1)}
    u, v = bigrams(a), bigrams(b)
    x, y = set(a.split()), set(b.split())
    return 0.7 * (2 * len(u & v)/(len(u)+len(v))) + 0.3 * (len(x & y)/len(x | y))


class SimilarityEntityResolver(ExactEntityResolver):
    def __init__(self, min_score=0.65):
        validate_confidence(min_score)
        self.min_score = min_score

    @property
    def name(self):
        return "lexical-entity-resolver"

    def _resolve(self, request):
        started = perf_counter()
        exact = super()._resolve(request)
        if exact.status != "unresolved" or not request.config.allow_similarity:
            return exact
        ranked = []
        for node in request.candidates:
            names = (node.name, *node.aliases) if request.config.allow_aliases else (node.name,)
            score = max(lexical_similarity(request.mention.text, name) for name in names)
            if score >= self.min_score:
                ranked.append(ResolutionCandidate(node.entity_id, "similarity", score))
        ranked.sort(key=lambda m: (-m.score, m.entity_id))
        return ResolutionResult(request, self.name, "unresolved", "Lexical suggestions only; identity not established",
                                tuple(ranked), metrics=ExtractionMetrics(execution_time_ms=(perf_counter()-started)*1000))
