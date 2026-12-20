"""Compatibility import; implementation lives in oeh_policy.memory.memory_time."""
import sys as _sys
from .memory import memory_time as _implementation
_sys.modules[__name__] = _implementation
