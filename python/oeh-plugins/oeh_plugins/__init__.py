"""The plugin host OEH's Python packages share (oeh-policy, oeh-eval). Nothing here knows a part: a consumer package
builds a Host from its own event table and manifest list, and its parts reach each other through that host.

Lifted from exp/planner-plugins' oeh_policy/plugins/host.py (see docs/planner-plugins.md) with one change: the manifest
names the package its module lives under, so a plugin from another distribution (an entry point) is a row like any other.
Host.activate adds the lifecycle (lifecycle.py): apply, and dispose in reverse (docs/plugin-protocol.md §4, §12 A1).
"""
from .host import BAIL, COLLECT, EMIT, WATERFALL, Host, Manifest
from .lifecycle import Activation, ApplyError, Context, DisposeError, LifecycleError

__all__ = ["BAIL", "COLLECT", "EMIT", "WATERFALL", "Activation", "ApplyError", "Context", "DisposeError", "Host",
           "LifecycleError", "Manifest"]
