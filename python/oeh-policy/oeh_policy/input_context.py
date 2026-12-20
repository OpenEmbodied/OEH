"""Compatibility entry for oeh_policy.context.input_context; one implementation."""
import sys as _sys
from .context import input_context as _implementation
_sys.modules[__name__] = _implementation
