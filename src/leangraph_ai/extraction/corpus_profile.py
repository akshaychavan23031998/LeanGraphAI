"""Bounded corpus-derived vocabulary, with source-backed display names.

Used by the application snapshot builder, not by legacy SDK defaults.
Names are collected from explicit contextual entity rules, never from a
question, evaluation label, or externally supplied identity guess.
"""
import re
from dataclasses import replace

from . import DeterministicEntityExtractor, ExtractionRequest, VocabularyEntry
from leangraph_ai.graph.schemas import normalize_name
from leangraph_ai.resolution import ResolvingGraphIngestionEngine


def discover_vocabulary(chunks, *, namespace='default'):
    chunks = tuple(chunks)
    if len(chunks) > 10000 or sum(len(c.text) for c in chunks) > 2_000_000:
        return ()
    names = {}
    with DeterministicEntityExtractor() as extractor:
        for chunk in chunks:
            for mention in extractor.extract(ExtractionRequest(chunk, namespace=namespace)).entities:
                key = normalize_name(mention.text)
                name = ' '.join(mention.text.split())
                # Only propagate reasonably specific names. Generic terms
                # must still be discovered in their explicit local context.
                if len(key.split()) == 1 and not re.search(r'[-_]', key) and mention.entity_type != 'project':
                    continue
                if len(name) > 256:
                    continue
                entry = names.setdefault(key, {})
                entry.setdefault(mention.entity_type, name)
    entries = [VocabularyEntry(next(iter(types.values())), next(iter(types)))
               for key, types in sorted(names.items()) if len(types) == 1]
    # Never silently favor the first 512 names of a larger catalog.
    return tuple(entries) if len(entries) <= 512 else ()


class CorpusGraphIngestionEngine(ResolvingGraphIngestionEngine):
    """Preserve original casing; only add project aliases backed by source."""
    def _node_for_mention(self, request, mention):
        node = super()._node_for_mention(request, mention)
        existing = self.graph_store.get_node(node.entity_id)
        if existing is None:
            node = replace(node, name=' '.join(mention.text.split()))
        if mention.entity_type == 'project':
            prefix = request.chunk.text[max(0, mention.span.start-20):mention.span.start]
            match = re.search(r'\bProject\s+$', prefix, re.I)
            if match:
                alias = 'Project ' + ' '.join(mention.text.split())
                aliases = tuple(dict.fromkeys((*node.aliases, alias)))
                # Include actual alias spelling in evidence, not just the suffix.
                from .schemas import SourceSpan
                proof = request.build_evidence(SourceSpan(mention.span.start-len(match[0]), mention.span.end))
                node = replace(node, aliases=aliases, evidence=(*node.evidence, proof))
        return node
