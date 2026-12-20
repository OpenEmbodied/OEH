"""Compatibility entry for oeh_policy.context.state_context; one implementation."""
import sys as _sys
from .context import state_context as _implementation
_sys.modules[__name__] = _implementation
