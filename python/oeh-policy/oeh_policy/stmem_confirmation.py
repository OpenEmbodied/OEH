"""Compatibility entry for oeh_policy.perception.stmem_confirmation; one implementation."""
import sys as _sys
from .perception import stmem_confirmation as _implementation
_sys.modules[__name__] = _implementation
