"""Compatibility alias for the package-owned inspector module."""
import sys
from leangraph_ai.runtime import inspector as _implementation

# Keep one module identity, including legacy monkeypatch and import targets.
sys.modules[__name__] = _implementation
