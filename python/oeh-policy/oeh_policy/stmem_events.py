"""Compatibility import for Context-owned notification presentation."""
import sys
from .context import stmem_events as _implementation
sys.modules[__name__] = _implementation
