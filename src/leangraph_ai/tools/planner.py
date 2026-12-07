"""Optional single-call BYOM JSON proposal; not provider-native tool calling."""
from dataclasses import dataclass
from threading import Lock
from leangraph_ai.models import ChatMessage, GenerationRequest
from leangraph_ai.models.resources import ResourceGuard
from .engine import ToolError, _json

_LOCK = Lock()


@dataclass(frozen=True, slots=True)
class Proposal:
    raw: str | None
    status: str
    model: str
    provider: str
    llm_calls: int
    tokens: int


def propose_call(question, session, model_registry, *, enabled=False, role='fast', resource_guard=None):
    if enabled is not True:
        raise ToolError('Model planning requires explicit opt-in.')
    if not isinstance(question, str) or not question.strip() or len(question) > 1024:
        raise ToolError('Invalid planning question.')
    schemas = _json(session.registry.schemas(session.allowed))
    if len(schemas) > 4096:
        raise ToolError('Tool schema prompt budget exceeded.')
    if not _LOCK.acquire(blocking=False):
        raise ToolError('Another tool-planning call is active.')
    try:
        (resource_guard or ResourceGuard()).check()
        registration = model_registry.select(role=role)
        provider = model_registry.get_provider(registration.provider)
        response = provider.generate(GenerationRequest([
            ChatMessage('system', 'Propose exactly one JSON object with keys name and arguments. No markdown. Do not invent tools. If no tool applies return null. Tools: '+schemas),
            ChatMessage('user',question)], model=registration.name, temperature=0.0,
            context_length=4096, max_output_tokens=256))
        # No execution here. The caller explicitly decides whether to dispatch.
        raw = None
        status = 'invalid'
        if isinstance(response.text, str) and len(response.text) <= session.max_input_bytes:
            if response.text.strip() == 'null':
                status = 'no_tool'
            else:
                try:
                    session.preview_json(response.text)
                except ToolError:
                    pass
                else:
                    raw = response.text
                    status = 'proposed'
        return Proposal(raw, status, response.model, response.provider,
                        response.metrics.generative_llm_calls, response.metrics.total_tokens)
    finally:
        _LOCK.release()
