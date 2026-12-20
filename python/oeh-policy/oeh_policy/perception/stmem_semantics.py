"""Compatibility entry for oeh_policy.memory.stmem_semantics (memory-side work, moved out of perception by F7b); one implementation."""
import sys as _sys
from ..memory import stmem_semantics as _implementation
_sys.modules[__name__] = _implementation
