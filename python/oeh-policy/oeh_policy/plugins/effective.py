"""oeh_policy's effective-configuration snapshot (docs/plugin-protocol.md R5.10, §12 A3), and its command line:

    python -m oeh_policy.plugins explain <config.json>

explain(value) validates the configuration exactly as `oeh_policy.cli check` does (validate_config), so an invalid one fails
with validate_config's own error, and describes the result: the host's part (oeh_plugins Host.snapshot: every row and
whether it is active, the manifests, each service's providers, the missing injects, each event's listeners) plus what only
this binding knows:

    profile, bundles, composed   the composition as validate_config recorded it (development, [], [] without `plugins`)
    rows[].origin                {layer, source, overridden}: where the row's state comes from
                                   rows      a row of plugins.rows; source `plugins.rows[i]`
                                   bundle    a bundle's row; source the bundle's name
                                   flat_key  no row, the flat key the part reads; source its dotted path
                                   default   neither: what the part does when nothing names it
                                 overridden lists the earlier rows of the same id, earliest first (the last row wins whole)
    rows[].disabled, .config     the chosen row's `disabled` and `config` (a flat key's value for `flat_key`), redacted
    rows[].lowered_to            the flat keys composition wrote for the row (dotted paths)
    plugins_sha256               bundles.identity, only for a configuration with `plugins` (null otherwise, as the runtime)
    configuration_sha256         digest(validate_config(value)), as cli check prints it

The snapshot is not part of any identity and nothing writes it; explain reads no credential file. Secrets in a row's config
are redacted by key name (oeh_plugins.snapshot.redact).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from oeh_plugins.snapshot import dumps, redact

from . import bundles

# The one flat key that turns a row on and that no row lowers to (the part reads it directly; plugins.registry).
POSE_PROVIDER_KEY = ('review', 'rescue_skills', 'pose_provider')


def explain(value) -> dict:
    """The snapshot of the configuration validate_config makes of `value`; validate_config's error when it refuses it."""
    from ..contracts import digest, validate_config
    from . import HOST
    cfg = validate_config(value)
    chosen, sources = _rows(cfg)  # before the host's part: choosing the rows registers a backend row a dispose removed
    snapshot = HOST.snapshot(cfg)
    for row in snapshot['rows']:
        row.update(_origin(cfg, row['id'], chosen.get(row['id']), sources.get(row['id'], [])))
    spec = cfg.get('plugins') or {}
    snapshot.update(profile=spec.get('profile', 'development'), bundles=list(spec.get('bundles', [])),
                    composed=list(spec.get('composed', [])),
                    plugins_sha256=bundles.identity(cfg) if 'plugins' in cfg else None,
                    configuration_sha256=digest(cfg))
    return snapshot


def _rows(cfg):
    """The chosen row of each id, and where every row naming it came from (bundles._chosen, as compose chooses them)."""
    if 'plugins' not in cfg:
        return {}, {}
    spec = cfg['plugins']
    if isinstance(spec, dict) and 'composed' in spec:
        spec = {key: value for key, value in spec.items() if key != 'composed'}
    sources = {}
    chosen = bundles._chosen(spec, {plugin.id for plugin in bundles._plugins()}, sources)
    return chosen, sources


def _dotted(path):
    return '.'.join(path)


def _at(cfg, path):
    for key in path:
        cfg = cfg[key]
    return cfg


def _flat_key(cfg, plugin_id):
    """The flat key that decides `plugin_id` without a row, when the configuration holds it and composition did not write
    it; None otherwise. With `plugins`, a switch's flat key is composition's (compose refuses it written both ways)."""
    if plugin_id in bundles.SWITCHES:
        path = None if 'plugins' in cfg else bundles.SWITCHES[plugin_id][0]
    elif plugin_id == 'perception.pose_provider':
        path = POSE_PROVIDER_KEY
    elif bundles._backend_row(plugin_id):
        from ..backends import selected_id
        path = ('backend',) if isinstance(cfg.get('backend'), dict) and selected_id(cfg) == plugin_id else None
    else:
        path = None
    return path if path is not None and bundles._holds(cfg, path) else None


def _lowered(cfg, plugin_id, row):
    """The flat keys compose wrote for `plugin_id`: a switch's key when its row is on (or off by a row, or absent, for a
    switch on by default), the backend block for a backend row that is on."""
    if 'plugins' not in cfg:
        return []
    disabled = row is None or row.get('disabled', False)
    if plugin_id in bundles.SWITCHES:
        path, _, on_by_default = bundles.SWITCHES[plugin_id]
        return [_dotted(path)] if not disabled or on_by_default else []
    if bundles._backend_row(plugin_id) and not disabled:
        return ['backend']
    return []


def _origin(cfg, plugin_id, row, history):
    if row is not None:
        layer = 'rows' if history[-1].startswith('plugins.rows[') else 'bundle'
        return {'origin': {'layer': layer, 'source': history[-1], 'overridden': history[:-1]},
                'disabled': row.get('disabled', False), 'config': redact(row['config']) if 'config' in row else None,
                'lowered_to': _lowered(cfg, plugin_id, row)}
    path = _flat_key(cfg, plugin_id)
    if path is not None:
        return {'origin': {'layer': 'flat_key', 'source': _dotted(path), 'overridden': []}, 'disabled': False,
                'config': redact(_at(cfg, path)), 'lowered_to': []}
    return {'origin': {'layer': 'default', 'source': None, 'overridden': []}, 'disabled': False, 'config': None,
            'lowered_to': _lowered(cfg, plugin_id, None)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog='python -m oeh_policy.plugins',
                                     description='Inspect what a policy configuration composes (docs/plugin-protocol.md R5.10).')
    commands = parser.add_subparsers(dest='command', required=True)
    explain_parser = commands.add_parser('explain', help='print the effective-configuration snapshot of a configuration '
                                                         '(validated as `oeh_policy.cli check` validates it)')
    explain_parser.add_argument('configuration', type=Path, help='a policy configuration or a frozen file (JSON)')
    args = parser.parse_args(argv)
    value = json.loads(args.configuration.read_text(encoding='utf-8'))
    try:
        snapshot = explain(value)
    except ValueError as exc:  # validate_config's refusal, word for word
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    sys.stdout.write(dumps(snapshot))
    return 0
