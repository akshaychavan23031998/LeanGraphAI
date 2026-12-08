"""Repository evaluation resources are optional, not installed runtime assets."""
from pathlib import Path

from .errors import EvaluationResourcesError

# In a source checkout: <repo>/src/leangraph_ai/runtime/resources.py.
PROJECT = Path(__file__).resolve().parents[3]


def require_evaluation_root(root: Path = PROJECT) -> Path:
    root = Path(root)
    if not (root / 'pyproject.toml').is_file() or not (root / 'examples' / '35_evaluation.py').is_file() or not (root / 'datasets' / 'project11').is_dir():
        raise EvaluationResourcesError('Repository evaluation resources unavailable.')
    return root
