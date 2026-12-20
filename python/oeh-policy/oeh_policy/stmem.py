"""Compatibility import; implementation lives in oeh_policy.memory.stmem."""
import sys as _sys
from .memory import stmem as _implementation
_sys.modules[__name__] = _implementation
