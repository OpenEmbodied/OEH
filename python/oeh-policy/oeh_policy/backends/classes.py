"""Backend rows for develop's class contract (oeh_policy.model.load_backend), resolved through it and nothing else.

A backend distribution that registers a class (entry point `name = "pkg:Class"`, or a package `oeh_backend_<name>` with a
`BACKEND` attribute, as oeh-backend-wallx does) becomes the row `backend.<name>` with this module as its code
(plugins.registry.class_row). The row answers what the host asks of every row: whether this configuration selects it (its
switch, one per row, named switch(row_id)), its validator `validate_config`, which checks nothing, as validate_config checked
nothing of the `backend` block before the seam (the class checks its own block when the policy server constructs it), and
its capabilities. oeh_policy.model then constructs the backend exactly as before the seam: `load_backend(plugin)(cfg,
model_cfg)`, its `official_arguments()` reported under the entry "model_backend_plugin".

Capabilities come from the row's manifest (docs/plugin-protocol.md R1.8, host addition A5): capabilities(cfg) is the
selected class row's Manifest.capabilities, the full locked key set with fixed values (oeh_policy.backends checks it), or
None when the manifest declares none. A row the registry builds from an entry point or from a discovered package declares
none, so what the gateway and the runtime do for it is what they did before the seam (OEH_ACK_HEAD_FRAME, record_frame when
the object has one). A value that depends on the configuration (WallX's chunk_steps follows backend.replan) cannot be fixed
in a manifest; that needs the function form or a class-level capabilities(cfg), which this module does not read.
"""
from __future__ import annotations

import re

CLASS_CONTRACT = True
REPORT_ENTRY = "model_backend_plugin"

SWITCH = "enabled_"  # every row's switch is an attribute of this module whose name starts so; switch() spells it
_READABLE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")


def name_of(row_id: str) -> str:
    """The `backend.plugin` value load_backend resolves for the row `backend.<name>`."""
    return row_id[len("backend."):] if row_id.startswith("backend.") else row_id


def load(row_id: str):
    """The backend class of a class row, through load_backend (entry point, module:attr, or oeh_backend_<name>.BACKEND)."""
    from ..model import load_backend
    return load_backend(name_of(row_id))


def switch(row_id: str) -> str:
    """The manifest `enabled` of the class row `row_id`: an identifier, as the shared schema oeh.plugin_manifest.v1 asks,
    and one per row. `enabled_<name>` when the name is ASCII letters, digits and '_' starting with a letter
    (`backend.wallx` -> `enabled_wallx`); otherwise `enabled__` and the name's UTF-8 bytes in hex (load_backend's
    `module:attr`, `backend.pkg.mod:Cls` -> `enabled__706b672e6d6f643a436c73`), which starts with '_' and so never equals
    the first form."""
    name = name_of(row_id)
    return SWITCH + name if _READABLE.fullmatch(name) else SWITCH + "_" + name.encode().hex()


def _row_of(attribute: str):
    """The row id whose switch is `attribute` (switch's inverse), or None."""
    if not attribute.startswith(SWITCH):
        return None
    rest = attribute[len(SWITCH):]
    if rest.startswith("_"):
        try:
            return "backend." + bytes.fromhex(rest[1:]).decode()
        except ValueError:
            return None
    return "backend." + rest if _READABLE.fullmatch(rest) else None


def capabilities(cfg):
    """The capabilities the selected class row's manifest declares (a copy), or None when it declares none."""
    from .. import plugins
    from . import selected_id
    declared = plugins.HOST.manifest(selected_id(cfg)).capabilities
    return None if declared is None else dict(declared)


def validate_config(cfg):
    """Nothing: before the seam validate_config did not read the `backend` block beyond carrying it."""


def _enabled(row_id):
    def enabled(cfg):
        from . import selected_id
        return selected_id(cfg) == row_id
    return enabled


def __getattr__(name):
    # The rows' switches are per row: switch(row_id), resolved back to the row here.
    row_id = _row_of(name)
    if row_id is not None:
        return _enabled(row_id)
    raise AttributeError(name)
