"""Compatibility alias for the package-owned worker module."""
import sys
from leangraph_ai.runtime import worker as _implementation

# Keep one module identity, including legacy monkeypatch and import targets.
sys.modules[__name__] = _implementation
