"""Compatibility import; implementation lives in oeh_policy.memory.event_tree_time."""
import sys as _sys
from .memory import event_tree_time as _implementation
_sys.modules[__name__] = _implementation
