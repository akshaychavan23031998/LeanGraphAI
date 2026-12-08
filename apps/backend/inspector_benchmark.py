"""Compatibility alias for the package-owned inspector_benchmark module."""
import sys
from leangraph_ai.runtime import inspector_benchmark as _implementation

# Keep one module identity, including legacy monkeypatch and import targets.
sys.modules[__name__] = _implementation
