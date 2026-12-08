"""Compatibility alias for the package-owned workspace module."""
import sys
from leangraph_ai.runtime import workspace as _implementation

# Keep one module identity, including legacy monkeypatch and import targets.
sys.modules[__name__] = _implementation
