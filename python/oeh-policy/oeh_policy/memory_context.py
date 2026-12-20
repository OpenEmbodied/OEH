"""Compatibility import for Context-owned model presentation."""
import sys
from .context import memory_context as _implementation
sys.modules[__name__] = _implementation
