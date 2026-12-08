"""Stable public SDK exceptions. Messages never contain raw request data or paths."""
from leangraph_ai.exceptions import LeanGraphAIError
from leangraph_ai.runtime.errors import (
    AppError, EvaluationResourcesError, SessionClosedError, WorkspaceBusyError,
)


class SDKError(LeanGraphAIError):
    """Base SDK error; use code for programmatic handling."""

    code = 'operation_failed'
    status = 500
    message = ('Local operation failed. Check the workspace state before retrying '
               'a mutation.')

    def __init__(self):
        super().__init__(self.message)


class SDKValidationError(SDKError):
    code = 'invalid_input'
    status = 422
    message = 'Invalid SDK input. Check argument types, allowed values and limits.'


class SDKWorkspaceInUseError(SDKError):
    code = 'workspace_in_use'
    status = 409
    message = 'Workspace already in use. Close the other owner or use a separate workspace.'


class SDKClosedError(SDKError):
    code = 'session_closed'
    status = 409
    message = 'SDK session is closed or closing.'


class SDKConflictError(SDKError):
    code = 'conflict'
    status = 409
    message = 'Workspace conflict, duplicate source, or source integrity failure.'


class SDKRevisionConflictError(SDKConflictError):
    code = 'revision_conflict'
    message = 'Workspace revision changed. Read the current revision and retry.'


class SDKNotFoundError(SDKError):
    code = 'not_found'
    status = 404
    message = 'Requested document, source, graph element or report not found.'


class SDKResourceLimitError(SDKError):
    code = 'resource_limit'
    status = 413
    message = 'Local size, capacity, or memory budget exceeded.'


class SDKModelUnavailableError(SDKError):
    code = 'model_unavailable'
    status = 422
    message = 'Required local model or provider unavailable. Check installed models, registration and local cache.'


class SDKTimeoutError(SDKError):
    code = 'operation_timeout'
    status = 504
    message = 'Local operation timed out. Inspect state before retrying.'


class SDKWorkerUnavailableError(SDKError):
    code = 'worker_unavailable'
    status = 503
    message = 'Local worker unavailable. Check available resources and retry if appropriate.'


class SDKEvaluationUnavailableError(SDKError):
    code = 'evaluation_unavailable'
    status = 422
    message = 'Repository evaluation resources are unavailable in this installation.'


class SDKOperationError(SDKError):
    pass


def translate_error(exc: Exception) -> SDKError:
    """Map internal failures to fixed public messages, never raw exception text."""
    if isinstance(exc, SDKError):
        return exc
    if isinstance(exc, WorkspaceBusyError):
        return SDKWorkspaceInUseError()
    if isinstance(exc, SessionClosedError):
        return SDKClosedError()
    if isinstance(exc, EvaluationResourcesError):
        return SDKEvaluationUnavailableError()
    if isinstance(exc, AppError):
        # Worker.receive serializes exception class names, not private details.
        text = str(exc)
        if text.endswith('(EvaluationResourcesError)'):
            return SDKEvaluationUnavailableError()
        if text.endswith(('(ModelNotFoundError)', '(ModelProviderError)', '(EmbeddingError)')):
            return SDKModelUnavailableError()
        if text.endswith('(ResourceLimitError)') or exc.status == 413 or text == 'Model registry capacity exceeded.':
            return SDKResourceLimitError()
        if exc.status == 409:
            if text.startswith('Workspace revision changed'):
                return SDKRevisionConflictError()
            return SDKConflictError()
        if exc.status == 404:
            return SDKNotFoundError()
        if exc.status == 504:
            return SDKTimeoutError()
        if exc.status == 503:
            return SDKWorkerUnavailableError()
        if exc.status in (400, 422):
            return SDKValidationError()
    return SDKOperationError()
