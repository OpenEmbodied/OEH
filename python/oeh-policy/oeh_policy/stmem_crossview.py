"""Compatibility entry for oeh_policy.perception.stmem_crossview; one implementation."""
import sys as _sys
from .perception import stmem_crossview as _implementation
_sys.modules[__name__] = _implementation
