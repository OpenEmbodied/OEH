"""Compatibility import; implementation lives in oeh_policy.memory.stmem_llm_contract."""
import sys as _sys
from .memory import stmem_llm_contract as _implementation
_sys.modules[__name__] = _implementation
