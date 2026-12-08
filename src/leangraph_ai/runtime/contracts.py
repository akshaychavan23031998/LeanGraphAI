"""Shared request validation; no HTTP or worker dependencies."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool


class Input(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)


class Question(Input):
    question: str = Field(min_length=1, max_length=1024)
    mode: Literal['auto','vector','graph','hybrid'] = 'auto'
    allow_generation: StrictBool = False
    save_history: StrictBool = False


class Compare(Input):
    question: str = Field(min_length=1, max_length=1024)


class InspectQuery(Compare):
    mode: Literal['auto','vector','graph','hybrid'] = 'auto'
    top_k: int = Field(default=8, ge=1, le=20, strict=True)
    min_similarity: float = Field(default=0.25, ge=-1, le=1, allow_inf_nan=False)
    revision: int = Field(ge=0, strict=True)


class ToolInput(Input):
    name: Literal['calculate','list_documents','ask_documents']
    arguments: dict = Field(default_factory=dict)


class RawToolInput(Input):
    call: str = Field(min_length=1,max_length=8192)


class AgentInput(Input):
    task: str = Field(min_length=1, max_length=1024)


class ModelInput(Input):
    name: str = Field(min_length=1, max_length=128, pattern=r'^[A-Za-z0-9][A-Za-z0-9._:/-]*$')
    provider: Literal['ollama'] = 'ollama'
    role: Literal['fast','balanced','reasoning'] = 'fast'
    enabled: StrictBool = True
    priority: int = Field(default=100, ge=0, le=10000, strict=True)


class Traverse(Input):
    start_id: str = Field(min_length=1,max_length=128)
    target_id: str = Field(min_length=1,max_length=128)
    direction: Literal['both','outgoing','incoming'] = 'outgoing'
    max_hops: int = Field(default=4,ge=1,le=6,strict=True)


class EvalInput(Input):
    suite: Literal['transfer','development','new_questions','tools'] = 'transfer'


