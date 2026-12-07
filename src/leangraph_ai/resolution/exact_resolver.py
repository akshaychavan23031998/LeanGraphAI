"""Deterministic name and trusted alias matching; no graph mutation."""
from time import perf_counter
from leangraph_ai.extraction.schemas import ExtractionMetrics
from leangraph_ai.graph.schemas import normalize_name
from .base import BaseResolutionProvider
from .schemas import ResolutionCandidate, ResolutionResult


def exact_matches(request):
    name = normalize_name(request.mention.text)
    matches = []
    for node in request.candidates:
        if node.normalized_name == name:
            method = "exact"
        elif request.config.allow_aliases and any(normalize_name(a) == name for a in node.aliases):
            method = "alias"
        else:
            continue
        matches.append(ResolutionCandidate(node.entity_id, method, 1.0))
    return tuple(sorted(matches, key=lambda m: (m.method != "exact", m.entity_id)))


class ExactEntityResolver(BaseResolutionProvider):
    @property
    def name(self):
        return "exact-entity-resolver"

    def _resolve(self, request):
        started = perf_counter()
        matches = exact_matches(request)
        if len(matches) == 1:
            status, reason, selected = "matched", "Unique eligible name or alias", matches[0].entity_id
        elif matches:
            status, reason, selected = "ambiguous", "Multiple eligible identities", None
        else:
            status, reason, selected = "unresolved", "No eligible name or alias", None
        return ResolutionResult(request, self.name, status, reason, matches, selected,
                                ExtractionMetrics(execution_time_ms=(perf_counter()-started)*1000))
