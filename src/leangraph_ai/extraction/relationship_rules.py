
"""Conservative deterministic relationship grammar.

Relationship predicates describe explicit source statements.
No relationship is inferred from entity proximity alone.
"""

import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RelationshipRule:
    predicate: str
    pattern: re.Pattern
    reverse: bool = False
    confidence: float = 0.90


def default_relationship_rules():
    """Return explicit binary relationship patterns.

    Ownership and maintenance retain the existing graph direction:

        resource -> owned_by -> owner
        resource -> maintained_by -> maintainer
    """

    specifications = (

        # Ownership
        ("owned_by", r"owns", True),
        ("owned_by", r"is\s+owned\s+by", False),
        ("owned_by", r"owner\s+is", False),

        (
            "owned_by",
            r"is\s+(?:the\s+)?owner\s+of",
            True,
        ),

        # Maintenance
        ("maintained_by", r"maintains", True),

        (
            "maintained_by",
            r"is\s+maintained\s+by",
            False,
        ),

        (
            "maintained_by",
            r"maintainer\s+is",
            False,
        ),

        (
            "maintained_by",
            r"is\s+(?:the\s+)?maintainer\s+of",
            True,
        ),

        # Resource usage
        ("uses", r"uses", False),
        ("uses", r"is\s+used\s+by", True),

        # Dependencies
        (
            "depends_on",
            r"(?:depends|relies)\s+on",
            False,
        ),

        # Component composition
        ("contains", r"contains", False),
        ("contains", r"is\s+contained\s+in", True),

        # Support
        ("supports", r"supports", False),
        ("supports", r"is\s+supported\s+by", True),

        # Requirements
        ("requires", r"requires", False),
        ("requires", r"is\s+required\s+by", True),
    )

    return tuple(
        RelationshipRule(
            predicate,
            re.compile(
                rf"\s+{pattern}\s+",
                re.IGNORECASE,
            ),
            reverse,
        )
        for predicate, pattern, reverse in specifications
    )


# ---------------------------------------------------------------------
# Evidence safety
# ---------------------------------------------------------------------

_UNSAFE = re.compile(
    r"\b(?:"
    r"not|never|no|cannot|"
    r"may|might|could|should|would|will|"
    r"possibly|probably|perhaps|potentially|"
    r"allegedly|reportedly|"
    r"if|unless|whether|unlikely|"
    r"previously|formerly|"
    r"assume|suppose|"
    r"hypothetical|hypothetically|"
    r"example|imagine|"
    r"proposed|planned|expected|"
    r"rumored|unconfirmed|"
    r"uncertain|"
    r"claims|claimed|"
    r"believes|believed|"
    r"denies|denied"
    r")\b",
    re.IGNORECASE,
)


_NEGATIVE_CONTRACTION = re.compile(
    r"\b(?:"
    r"isn|aren|wasn|weren|"
    r"doesn|don|didn|"
    r"hasn|haven|hadn|"
    r"can|couldn|wouldn|shouldn|"
    r"won|mustn"
    r")[’']t\b",
    re.IGNORECASE,
)


def is_supported_statement(text: str) -> bool:
    """Accept only complete, apparently affirmative statements.

    This is a conservative grammatical filter, not a guarantee
    that a source document itself is factually correct.
    """

    if not isinstance(text, str):
        return False

    statement = text.strip()

    if not statement.endswith("."):
        return False

    if "?" in statement or re.search(r'["“”]', statement):
        return False

    if _UNSAFE.search(statement):
        return False

    if _NEGATIVE_CONTRACTION.search(statement):
        return False

    return True


# Preserve the existing narrow document-reference support.
DOCUMENT_REFERENCE = re.compile(
    r"\s+(?i:described\s+in)\s+[A-Z][A-Za-z0-9-]*"
    r"(?:\s+[A-Z][A-Za-z0-9-]*){0,5}"
    r"(?=\s*[.;]\s*$)"
)
