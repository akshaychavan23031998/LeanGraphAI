
"""Configurable literal vocabulary and conservative contextual entity rules.

Default extraction uses bounded English-language patterns rather than
generative inference. Custom vocabulary remains supported for applications
that have explicit domain knowledge.
"""

import re
from dataclasses import dataclass

from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.schemas import ENTITY_TYPES, EntityType


@dataclass(frozen=True, slots=True)
class VocabularyEntry:
    text: str
    entity_type: EntityType

    def __post_init__(self):
        if (
            not isinstance(self.text, str)
            or not self.text.strip()
            or self.text != self.text.strip()
            or len(self.text) > 256
        ):
            raise GraphStoreError("Invalid vocabulary text.")

        if (
            not isinstance(self.entity_type, str)
            or self.entity_type not in ENTITY_TYPES
        ):
            raise GraphStoreError("Invalid vocabulary entity type.")


@dataclass(frozen=True, slots=True)
class EntityRule:
    name: str
    entity_type: EntityType
    pattern: re.Pattern
    priority: int
    confidence: float


# ---------------------------------------------------------------------
# Named entity grammar
# ---------------------------------------------------------------------

_TITLE_WORD = (
    r"[A-Z][A-Za-z0-9]*"
    r"(?:[-_][A-Za-z0-9]+)*"
)

_NAME = rf"{_TITLE_WORD}(?:[ \t\r\n]+{_TITLE_WORD}){{0,2}}"

_PERSON = (
    r"[A-Z][a-z]+"
    r"(?:[ \t\r\n]+[A-Z][a-z]+){1,2}"
)

_GENERIC_WORDS = (
    "the",
    "a",
    "an",
    "this",
    "that",
    "these",
    "those",
    "it",
    "its",
    "they",
    "their",
    "changing",
    "fictional",
    "used",
    "new",
    "old",
    "existing",
    "current",
    "default",
    "local",
    "different",
    "another",
    "each",
    "every",
    "any",
    "some",
    "unknown",
    "following",
    "previous",
    "next",
    "same",
)

_GENERIC = "(?:" + "|".join(
    re.escape(word) for word in _GENERIC_WORDS
) + ")"

_NAMED = (
    rf"(?!(?i:{_GENERIC})(?![A-Za-z0-9_-]))"
    rf"{_NAME}"
)

_IDENTIFIER = (
    r"[A-Za-z][A-Za-z0-9]*"
    r"(?:_[A-Za-z0-9]+)+"
)

# Restrict contextual suffixes to useful architectural concepts.
_COMPONENT_SUFFIX = (
    r"(?:[Pp]ipeline|[Ee]ngine|[Ss]ervice|"
    r"[Rr]outer|[Ee]xtractor)"
)


def default_rules() -> tuple[EntityRule, ...]:
    """Return conservative, source-preserving entity recognition rules."""

    specs = (
        # Explicit named encoder and bare identifier in a usage clause.
        ("named_encoder", "model",
         rf"(?i:\b(?:encoder|embedding model)\s+(?:called|named)\s+)(?P<entity>{_NAMED})(?![\w-])", 74, 0.88),
        ("hyphenated_maintained_model", "model",
         rf"(?<![\w-])(?P<entity>[A-Z][A-Za-z0-9]*-[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*)(?=\s+is\s+maintained\s+by\b)", 65, 0.85),
        ("collection_usage", "collection",
         rf"(?i:\buses\s+(?:the\s+)?)(?P<entity>{_IDENTIFIER})(?=\s*[.;])", 65, 0.85),
        # Narrow lower-case resource noun phrases in explicit ownership clauses.
        ("owned_resource", "concept",
         rf"(?i:\b(?:owns|maintains)\s+(?:the\s+)?)(?P<entity>(?:[A-Z][a-z]+\s+)?(?:[a-z]+[ \t\r\n]+){{0,4}}(?:evaluation|set|runtime|assembly|policy|roles|criteria))(?=\s*(?:[.;]|,\s*while\s+|\s+and\s+[A-Z]))", 45, 0.75),

        # -------------------------------------------------------------
        # People
        # -------------------------------------------------------------

        (
            "person_action",
            "person",
            rf"(?<!\w)(?P<entity>{_PERSON})"
            rf"(?=\s+(?:owns|maintains|leads|manages|approves)\b)",
            70,
            0.85,
        ),

        (
            "person_passive",
            "person",
            rf"(?i:\b(?:owned|maintained|managed|led)\s+by\s+)"
            rf"(?P<entity>{_PERSON})(?!\w)",
            70,
            0.85,
        ),

        (
            "person_role_assignment",
            "person",
            rf"(?i:\b(?:owner|lead|maintainer|manager|director)"
            rf"\s+is\s+)"
            rf"(?P<entity>{_PERSON})(?!\w)",
            72,
            0.88,
        ),

        # -------------------------------------------------------------
        # Projects
        # -------------------------------------------------------------

        (
            "project_context",
            "project",
            rf"(?i:\bproject\s+)"
            rf"(?P<entity>{_NAMED})(?![\w-])",
            65,
            0.80,
        ),

        (
            "project_suffix",
            "project",
            rf"(?<!\w)(?<![Aa]n )(?<![Aa] )(?P<entity>{_NAMED})"
            rf"(?=\s+project\b)",
            65,
            0.80,
        ),

        # -------------------------------------------------------------
        # Explicitly named applications and systems
        # -------------------------------------------------------------

        (
            "named_application",
            "component",
            rf"(?i:\b(?:application|assistant|system|platform)"
            rf"\s+(?:called|named)\s+)"
            rf"(?P<entity>{_NAMED})(?![\w-])",
            68,
            0.86,
        ),

        # -------------------------------------------------------------
        # Collections
        # -------------------------------------------------------------

        (
            "collection_context",
            "collection",
            rf"(?<![\w-])"
            rf"(?P<entity>{_IDENTIFIER})"
            rf"(?=\s+collection\b)",
            65,
            0.90,
        ),

        (
            "collection_after_context",
            "collection",
            rf"(?i:\bcollection\s+"
            rf"(?:named\s+|called\s+|is\s+)?)"
            rf"(?P<entity>{_IDENTIFIER})(?![\w-])",
            65,
            0.90,
        ),

        # -------------------------------------------------------------
        # Models and embedding encoders
        # -------------------------------------------------------------

        (
            "model_context",
            "model",
            rf"(?<!\w)(?P<entity>{_NAMED})"
            rf"(?=\s+(?:embedding\s+)?model\b(?!\s+roles\b))",
            65,
            0.85,
        ),

        (
            "model_after_context",
            "model",
            rf"(?i:\b(?:embedding\s+)?model\s+"
            rf"(?:is\s+|uses\s+|:\s+|named\s+|called\s+)?)"
            rf"(?P<entity>{_NAMED})(?![\w-])",
            68,
            0.88,
        ),

        (
            "embedding_model_context",
            "model",
            rf"(?<![\w-])"
            rf"(?P<entity>{_TITLE_WORD})"
            rf"(?=\s+(?:embeddings|encoder)\b)",
            65,
            0.85,
        ),

        # -------------------------------------------------------------
        # Components
        # -------------------------------------------------------------

        (
            "component_pipeline",
            "component",
            rf"(?<!\w)"
            rf"(?P<entity>(?:{_TITLE_WORD}\s+){{1,3}}"
            rf"[Pp]ipeline)(?!\w)",
            50,
            0.80,
        ),

        (
            "component_suffix",
            "component",
            rf"(?<!\w)"
            rf"(?P<entity>(?:{_TITLE_WORD}\s+){{1,3}}"
            rf"{_COMPONENT_SUFFIX})(?!\w)",
            50,
            0.80,
        ),

        # -------------------------------------------------------------
        # Databases
        # -------------------------------------------------------------

        (
            "database_suffix",
            "database",
            rf"(?<!\w)"
            rf"(?P<entity>(?:{_TITLE_WORD}\s+){{1,3}}"
            rf"[Dd]atabase)(?!\w)",
            50,
            0.80,
        ),
    )

    return tuple(
        EntityRule(
            name=name,
            entity_type=entity_type,
            pattern=re.compile(pattern),
            priority=priority,
            confidence=confidence,
        )
        for name, entity_type, pattern, priority, confidence in specs
    )
