"""Configurable literal vocabulary and conservative contextual entity rules."""
import re
from dataclasses import dataclass
from leangraph_ai.exceptions import GraphStoreError
from leangraph_ai.graph.schemas import ENTITY_TYPES, EntityType


@dataclass(frozen=True, slots=True)
class VocabularyEntry:
    text: str
    entity_type: EntityType

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip() or self.text != self.text.strip() or len(self.text) > 256:
            raise GraphStoreError('Invalid vocabulary text.')
        if not isinstance(self.entity_type, str) or self.entity_type not in ENTITY_TYPES:
            raise GraphStoreError('Invalid vocabulary entity type.')


@dataclass(frozen=True, slots=True)
class EntityRule:
    name: str
    entity_type: EntityType
    pattern: re.Pattern
    priority: int
    confidence: float


# These are deliberately narrow English-language heuristics, not a trained NER model.
_TITLE_WORD = r'[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*'
_NAME = rf'{_TITLE_WORD}(?:[ \t]+{_TITLE_WORD}){{0,2}}'
_PERSON = r'[A-Z][a-z]+(?:[ \t]+[A-Z][a-z]+){1,2}'


def default_rules() -> tuple[EntityRule, ...]:
    specs = (
        ('person_action', 'person', rf'(?<!\w)(?P<entity>{_PERSON})(?=\s+(?:owns|maintains|leads|manages|approves)\b)', 70, .85),
        ('person_passive', 'person', rf'(?i:\b(?:owned|maintained|managed|led)\s+by\s+)(?P<entity>{_PERSON})(?!\w)', 70, .85),
        ('project_context', 'project', rf'(?i:\bproject\s+)(?P<entity>{_NAME})(?!\w)', 65, .8),
        ('project_suffix', 'project', rf'(?<!\w)(?P<entity>{_NAME})(?=\s+project\b)', 65, .8),
        ('collection_context', 'collection', r'(?<![\w-])(?P<entity>[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+)(?=\s+collection\b)', 65, .9),
        ('model_context', 'model', rf'(?<!\w)(?P<entity>{_NAME})(?=\s+(?:embedding\s+)?model\b)', 65, .85),
        ('component_suffix', 'component', rf'(?<!\w)(?P<entity>(?:{_TITLE_WORD}\s+){{1,3}}(?:Pipeline|Engine|Service|Router|Extractor))(?!\w)', 50, .8),
        ('database_suffix', 'database', rf'(?<!\w)(?P<entity>(?:{_TITLE_WORD}\s+){{1,3}}Database)(?!\w)', 50, .8),
    )
    return tuple(EntityRule(n,t,re.compile(p),priority,c) for n,t,p,priority,c in specs)
