"""Single-owner internal session for the HTTP adapter and future SDK.

Only this boundary serializes non-HTTP operations. The existing LocalGuard
continues to serialize HTTP requests. Do not mix direct Workspace calls with
session operations; the raw workspace is an internal compatibility surface.
"""
from contextlib import contextmanager
from pathlib import Path
from threading import RLock
from collections.abc import Mapping

from pydantic import ValidationError

from .contracts import Question
from .errors import AppError, SessionClosedError
from .workspace import Workspace


class RuntimeSession:
    """Own one workspace and serialize operations through its worker pipe.

    Explicit root required. No server, network, model loading or worker start
    on construction. Use a Windows main guard when starting a spawned worker.
    This is an internal contract, not the public Project 13 SDK.
    """
    def __init__(self, root: str | Path, *, workspace_factory=Workspace):
        self._lock = RLock()
        self._active = False
        self._closing = False
        self._closed = False
        if not isinstance(root, (str, Path)) or (isinstance(root, str) and not root.strip()):
            raise AppError("An explicit workspace path is required.", 422)
        self._workspace = workspace_factory(root)

    @contextmanager
    def operation(self):
        """Internal trusted adapter boundary; not an unvalidated public API."""
        with self._lock:
            if self._closed or self._closing:
                raise SessionClosedError('Runtime session is closed or closing.')
            if self._active:
                raise AppError("Reentrant runtime operation is not allowed.", 409)
            self._active = True
            try:
                yield self._workspace
            finally:
                self._active = False

    def __enter__(self):
        with self.operation():
            return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
            if self._active:
                raise AppError("Cannot close during an active operation.", 409)
            self._closing = True
            # On shutdown failure, retain ownership and reject further work.
            # The caller can retry close, but cannot resume a partial shutdown.
            self._workspace.close()
            self._closed = True

    def state(self):
        with self.operation() as workspace:
            return workspace.state()

    def ask(self, request: Question | Mapping, *, _invoke=None):
        """Shared validated ask operation. HTTP may supply its telemetry adapter."""
        try:
            payload = request.model_dump() if isinstance(request, Question) else request
            body = Question.model_validate(payload)
        except (ValidationError, TypeError, ValueError):
            raise AppError('Invalid request.', 422) from None
        with self.operation() as workspace:
            data = body.model_dump(exclude={'save_history'}) | {'models': workspace.models()}
            result = (workspace.call('ask', data) if _invoke is None else _invoke(data)) | {
                'workspace_revision': workspace.state()[0]}
            if body.save_history:
                try:
                    result['history_saved'] = workspace.save_chat(result)
                except Exception:
                    result['history_saved'] = False
            return result
