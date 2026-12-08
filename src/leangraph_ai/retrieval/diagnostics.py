"""Opt-in, ephemeral diagnostic events. No persistence or model execution.

Context-local state avoids cross-request data leakage. Events are bounded;
callers must explicitly capture them and may display them only locally.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field


@dataclass(slots=True)
class DiagnosticCapture:
    events: list[dict] = field(default_factory=list)
    dropped: int = 0


_CAPTURE = ContextVar('leangraph_retrieval_diagnostics', default=None)


@contextmanager
def capture_diagnostics():
    if _CAPTURE.get() is not None:
        raise RuntimeError('Nested diagnostics are not supported.')
    capture = DiagnosticCapture()
    token = _CAPTURE.set(capture)
    try:
        yield capture
    finally:
        _CAPTURE.reset(token)


def active():
    return _CAPTURE.get() is not None


def record(stage, **details):
    capture = _CAPTURE.get()
    if capture is None:
        return
    if len(capture.events) >= 64:
        capture.dropped += 1
        return
    capture.events.append({'stage':stage, **details})
