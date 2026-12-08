"""Internal runtime errors; legacy HTTP status and message contract retained."""
class AppError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


class WorkspaceBusyError(RuntimeError):
    """Another independent owner holds the workspace lock."""


class SessionClosedError(RuntimeError):
    """A closed or closing session cannot admit new operations."""


class EvaluationResourcesError(ValueError):
    """Repository-only evaluation fixtures are not available."""
