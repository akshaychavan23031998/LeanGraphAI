"""Conservative deterministic relationship rules."""
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RelationshipRule:
    predicate: str
    pattern: re.Pattern
    reverse: bool = False
    confidence: float = 0.90


def default_relationship_rules():
    specifications = (
        ('owned_by', r'owns', True),
        ('owned_by', r'is\s+owned\s+by', False),
        ('owned_by', r'owner\s+is', False),
        ('uses', r'uses', False),
        ('depends_on', r'(?:depends|relies)\s+on', False),
        ('contains', r'contains', False),
        ('maintained_by', r'maintains', True),
        ('maintained_by', r'is\s+maintained\s+by', False),
        ('supports', r'supports', False),
        ('requires', r'requires', False),
    )
    return tuple(RelationshipRule(p, re.compile(rf'\s+{pattern}\s+', re.IGNORECASE), reverse)
                 for p, pattern, reverse in specifications)


_UNSAFE = re.compile(
    r'\b(?:not|never|no|cannot|may|might|could|should|would|will|possibly|perhaps|'
    r'allegedly|if|unless|whether|unlikely|previously|formerly|reportedly|'
    r'assume|suppose|hypothetical|hypothetically|example|imagine)\b', re.IGNORECASE)


def is_supported_statement(text: str) -> bool:
    return text.rstrip().endswith('.') and '?' not in text and _UNSAFE.search(text) is None


# Case-sensitive title words after a fixed reference phrase. No arbitrary tail.
DOCUMENT_REFERENCE = re.compile(
    r"\s+(?i:described\s+in)\s+[A-Z][A-Za-z0-9-]*"
    r"(?:\s+[A-Z][A-Za-z0-9-]*){0,5}(?=\s*[.;]\s*$)"
)
