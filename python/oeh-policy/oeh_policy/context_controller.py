"""Compatibility entry for oeh_policy.context.context_controller; one implementation."""
import sys as _sys
from .context import context_controller as _implementation
_sys.modules[__name__] = _implementation
