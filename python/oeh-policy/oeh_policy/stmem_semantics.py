"""Compatibility entry for oeh_policy.perception.stmem_semantics; one implementation."""
import sys as _sys
from .perception import stmem_semantics as _implementation
_sys.modules[__name__] = _implementation
