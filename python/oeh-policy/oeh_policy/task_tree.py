"""Compatibility import; implementation lives in oeh_policy.memory.task_tree."""
import sys as _sys
from .memory import task_tree as _implementation
_sys.modules[__name__] = _implementation
