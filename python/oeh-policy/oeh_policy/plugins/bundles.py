"""Composing a frozen configuration's plugins, as DeepSeek Harness composes its plugins: ordered bundles, then rows.

    plugins: {profile: evaluation, bundles: [], rows: [{id: backend.wallx, config: {url: ..., ckpt_dir: ...}},
                                                      {id: perception.locate, config: {provider: perception, socket: ...}}]}

A row addresses a plugin by id and the last write wins, whole: a later row replaces the config of an earlier one, it does
not merge. The result is exact: what no row turns on is off. It lowers onto the flat keys the parts already read, before
any validator runs, so each part's `enabled(cfg)` stays the one truth and a configuration without this key is untouched.
Setting a part both ways (a row and its flat key) is refused rather than ordered.

`profile` (decoupling charter §2.3, §9.3): `development` (default) composes anything; `evaluation` is the retained-score
shape: only bundles in EVALUATION_BUNDLES, no row of kind `truth`, and, after every validator, no active plugin of kind
`truth` and no `review.sim_truth` (the flat key cannot bypass the row rule). A truth provider and a perception provider
provide the same service name, so the filter is by kind, not by service.

Frozen: `plugins.composed` records the composed ids; loading the frozen file composes again, checks the record and
leaves the lowered keys as they are (compose() is idempotent on its own output).

A row whose plugin declares a `config_schema` has its config checked against it once the rows are chosen (the last row of
each id, disabled or not), before anything lowers: on the first composition and again on every reload of the frozen file.
"""
from __future__ import annotations

from pathlib import Path

REQUIRED = object()  # a switch with nothing sensible to default to: the row must carry its config
PROFILES = ('development', 'evaluation')

# plugin id -> (path of its key, value when a row gives no config, whether it is on when the key is absent)
SWITCHES = {
    'truth.sim_probe': (('review', 'sim_truth'), REQUIRED, False),
    'perception.locate': (('review', 'rescue_skills', 'locate'), REQUIRED, False),
}
# Each adds to what comes before it in the list; none needs another bundle.
BUNDLES = {}
EVALUATION_BUNDLES = frozenset()  # what a `profile: evaluation` configuration may name in `bundles`
EVALUATION_FORBIDDEN_KEYS = ((('review', 'sim_truth'), 'review.sim_truth'),)  # flat keys no evaluation configuration carries


def _backend_row(row_id):
    return row_id.startswith('backend.')


def _chosen(spec, known, sources=None):
    """The last row of each id the spec names, in composition order. `sources`, when given, receives for each id where
    every row naming it came from, earliest first: a bundle's name or `plugins.rows[i]` (the snapshot's origin, A3)."""
    if not isinstance(spec, dict) or set(spec) - {'bundles', 'rows', 'profile'}:
        raise ValueError('plugins takes {bundles, rows, profile}')
    if spec.get('profile', 'development') not in PROFILES:
        raise ValueError(f'plugins.profile is one of {list(PROFILES)}')
    rows, origin = [], []
    for name in spec.get('bundles', []):
        if name not in BUNDLES:
            raise ValueError(f'unknown plugin bundle {name}')
        rows += BUNDLES[name]
        origin += [name] * len(BUNDLES[name])
    rows += spec.get('rows', [])
    origin += [f'plugins.rows[{index}]' for index in range(len(rows) - len(origin))]
    chosen = {}
    for row, source in zip(rows, origin):
        if not isinstance(row, dict) or 'id' not in row or set(row) - {'id', 'disabled', 'config'}:
            raise ValueError(f'a plugin row is {{id, disabled, config}}: {row}')
        if _backend_row(row['id']):
            from .registry import discover
            discover(row['id'])
            known = known | {plugin.id for plugin in _plugins()}
        if row['id'] not in known:
            raise ValueError(f'unknown plugin {row["id"]}')
        if type(row.get('disabled', False)) is not bool:
            raise ValueError(f'plugin {row["id"]}: disabled must be boolean')
        chosen.pop(row['id'], None)
        chosen[row['id']] = row
        if sources is not None:
            sources.setdefault(row['id'], []).append(source)
    # Each chosen row's config against its plugin's config_schema, disabled rows too, before anything lowers or validates
    # (docs/plugin-protocol.md R5.8, A2). A plugin without a schema adds no check.
    manifests = {plugin.id: plugin for plugin in _plugins()}
    for row in chosen.values():
        if 'config' in row:
            manifests[row['id']].check_config(row['config'])
    return chosen


def _plugins():
    from .registry import plugins
    return plugins()


def _holds(cfg, path):
    for key in path:
        if not isinstance(cfg, dict) or key not in cfg:
            return False
        cfg = cfg[key]
    return True


def _write(cfg, path, value):
    for key in path[:-1]:
        cfg = cfg.setdefault(key, {})
    cfg[path[-1]] = value


def _composed(chosen):
    return sorted(plugin for plugin, row in chosen.items() if not row.get('disabled'))


def _kind(plugin_id):
    for plugin in _plugins():
        if plugin.id == plugin_id:
            return plugin.kind
    raise KeyError(plugin_id)


def compose(cfg):
    if 'plugins' not in cfg:
        return
    spec = cfg['plugins']
    frozen = isinstance(spec, dict) and 'composed' in spec
    chosen = _chosen({k: v for k, v in spec.items() if k != 'composed'} if frozen else spec, {plugin.id for plugin in _plugins()})
    profile = spec.get('profile', 'development')
    if profile == 'evaluation':
        foreign = sorted(set(spec.get('bundles', [])) - EVALUATION_BUNDLES)
        if foreign:
            raise ValueError(f'plugins.profile evaluation admits no bundle {foreign[0]}')
        truth = sorted(plugin for plugin, row in chosen.items() if not row.get('disabled') and _kind(plugin) == 'truth')
        if truth:
            raise ValueError(f'plugins.profile evaluation admits no truth plugin ({truth[0]})')
        for path, name in EVALUATION_FORBIDDEN_KEYS:
            if _holds(cfg, path):
                raise ValueError(f'plugins.profile evaluation admits no {name}')
    if frozen:
        # A frozen configuration: the flat keys are already lowered and normalized, and every process that loads it validates it
        # again. The record has to be what these rows compose; the validators check the rest.
        if spec['composed'] != _composed(chosen):
            raise ValueError(f'plugins.composed {spec["composed"]} is not what the rows compose: {_composed(chosen)}')
        return
    backends = [plugin for plugin in chosen if _backend_row(plugin) and not chosen[plugin].get('disabled')]
    if len(backends) > 1:
        raise ValueError(f'plugins compose one backend, not {backends}')
    if backends:
        if 'backend' in cfg:
            raise ValueError(f'backend belongs to plugin {backends[0]}: set it by a row of plugins, not by both')
        config = chosen[backends[0]].get('config', {})
        if not isinstance(config, dict) or 'plugin' in config:
            raise ValueError(f'plugin {backends[0]}: its config is the backend block without `plugin`')
        _write(cfg, ('backend',), {'plugin': backends[0][len('backend.'):], **config})
    for plugin, (path, on_value, on_by_default) in SWITCHES.items():
        if _holds(cfg, path):
            raise ValueError(f'{".".join(path)} belongs to plugin {plugin}: set it by a row of plugins, not by both')
        row = chosen.get(plugin)
        if row is None or row.get('disabled'):
            if on_by_default:
                _write(cfg, path, False)
            continue
        value = row.get('config', on_value)
        if value is REQUIRED:
            raise ValueError(f'plugin {plugin} needs a config')
        _write(cfg, path, value)
    cfg['plugins'] = {**cfg['plugins'], 'composed': _composed(chosen)}


def check_profile(cfg):
    """After every validator: an evaluation configuration runs no truth plugin, by rows or by flat keys."""
    profile = (cfg.get('plugins') or {}).get('profile', 'development') if isinstance(cfg.get('plugins'), dict) else 'development'
    if profile != 'evaluation':
        return
    from . import HOST
    active = [plugin.id for plugin in HOST._active(cfg) if plugin.kind == 'truth']
    if active:
        raise ValueError(f'plugins.profile evaluation admits no truth plugin, but {active[0]} is active')
    for path, name in EVALUATION_FORBIDDEN_KEYS:
        if _holds(cfg, path):
            raise ValueError(f'plugins.profile evaluation admits no {name}')


def identity(cfg):
    """`plugins_sha256`: what the composition was and the sources of the host and of every composed plugin's package. Only a
    configuration with a `plugins` key records it, so every older identity keeps its bytes (charter §9.3.1)."""
    from ..contracts import digest, file_digest
    import oeh_plugins
    here = Path(__file__).parent
    sources = {}
    for root, prefix in ((Path(oeh_plugins.__file__).parent, 'oeh_plugins'), (here, 'oeh_policy.plugins'), (here.parent / 'backends', 'oeh_policy.backends')):
        sources.update({f'{prefix}/{p.name}': file_digest(p) for p in sorted(root.glob('*.py'))})
    from . import HOST
    spec = cfg.get('plugins') or {}
    for plugin_id in spec.get('composed', []):
        plugin = HOST.manifest(plugin_id)
        if plugin.package == '':  # another distribution: its package's sources
            package = Path(HOST.module(plugin).__file__).parent
            sources.update({f'{plugin.module}/{p.relative_to(package)}': file_digest(p) for p in sorted(package.rglob('*.py'))})
        elif getattr(HOST.module(plugin), 'CLASS_CONTRACT', False):  # a class row: the sources of the class's package
            import sys
            owner = HOST.module(plugin).load(plugin.id).__module__.split('.')[0]
            package = Path(sys.modules[owner].__file__).parent
            sources.update({f'{owner}/{p.relative_to(package)}': file_digest(p) for p in sorted(package.rglob('*.py'))})
    return digest({'profile': spec.get('profile', 'development'), 'bundles': list(spec.get('bundles', [])),
                   'rows': list(spec.get('rows', [])), 'composed': list(spec.get('composed', [])), 'sources': sources})
