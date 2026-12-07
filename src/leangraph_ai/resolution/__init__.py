"""Entity resolution public contracts."""
from .base import BaseResolutionProvider
from .schemas import (
    MatchMethod, ResolutionStatus, ResolutionConfig, ResolutionRequest,
    ResolutionCandidate, ResolutionResult,
)

__all__ = [
    "BaseResolutionProvider", "MatchMethod", "ResolutionStatus",
    "ResolutionConfig", "ResolutionRequest", "ResolutionCandidate",
    "ResolutionResult",
]

from .exact_resolver import ExactEntityResolver
from .similarity_resolver import SimilarityEntityResolver, lexical_similarity
from .context_resolver import ContextualRelationshipExtractor
from .graph_integration import ResolvingGraphIngestionEngine

__all__ += ["ExactEntityResolver", "SimilarityEntityResolver", "lexical_similarity",
            "ContextualRelationshipExtractor", "ResolvingGraphIngestionEngine"]
