"""The bench rows' switch, adapter lookup and capabilities: a thin layer over the benchmark registry's data. Importing this
module imports no adapter; adapter_of() loads the one the registry names, as oeh_eval.registry did.

The module of every row whose benchmark has no Provider module of its own (oeh_eval.plugins.PROVIDERS). adapter_of,
capabilities_of and named are the definition's (oeh_eval.plugins), shared with the Provider modules (R1.3), and served
here under the same names."""
from __future__ import annotations

from ..benchmarks import REGISTRY
from . import adapter_of, capabilities_of, named  # noqa: F401  (the registry's data, as for every row)


def __getattr__(name):
    """`enabled_<benchmark>`: the row's switch, active for the campaign config that names that benchmark."""
    if name.startswith('enabled_') and name[len('enabled_'):] in REGISTRY:
        benchmark = name[len('enabled_'):]
        return lambda cfg: named(cfg) == benchmark
    raise AttributeError(name)
