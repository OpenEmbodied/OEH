"""Compatibility import for Context-owned model presentation."""
import sys
from .context import semmem_context as _implementation
sys.modules[__name__] = _implementation
