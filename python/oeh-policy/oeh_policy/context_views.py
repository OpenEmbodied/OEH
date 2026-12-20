"""Compatibility entry for oeh_policy.context.context_views; one implementation."""
import sys as _sys
from .context import context_views as _implementation
_sys.modules[__name__] = _implementation
