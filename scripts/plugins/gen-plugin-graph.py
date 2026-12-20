#!/usr/bin/env python3
"""The generated plugin module graph and decision.transport table, and their freshness check (docs/plugin-protocol.md §12 A4,
R1.3, R1.4, R13.4).

    python3 scripts/plugins/gen-plugin-graph.py           # rewrite the three files below from the code
    python3 scripts/plugins/gen-plugin-graph.py --check   # exit 1, naming each stale file, when a committed one differs

Three generated files, committed with the code they describe (the graph JSON next to this script: the repository ignores
docs/**/*.json):

    scripts/plugins/plugin-graph.json         oeh.plugin_graph.v1: per Python host (oeh_policy, oeh_eval) every
                                              registered row with its origin, module, file and manifest document
                                              (Manifest.document: kind,
                                              provide, inject, events ...), every event with its mode and listeners,
                                              every service with its layer, Service Definition module, providers and
                                              injectors; the Service Definition modules with the definitions each
                                              imports; the layer of each package; the import findings (R1.3, and
                                              R1.4 over every module of both packages, A6)
    docs/plugin-graph.md                      the same for a reader: Mermaid graphs and tables
    crates/oeh-proto/generated/decision-transports.json
                                              oeh.decision_transports.v2: the decision.transport vocabulary and every
                                              transport (each a row) with its row, module and capabilities
                                              (oeh_policy.decision.transport_service). The Rust twin compiles it in:
                                              oeh-proto's transport_table module reads it with include_str! at build
                                              time and serde, and oeh-brain's brain-teacher row admits the transports
                                              whose brain_channel is true (R13.4, open question 10). It is the only
                                              copy (A4b; A4 and E5 wrote it to scripts/plugins/)

Where the rows come from: oeh_policy's registry.BUILTIN, then the backend entry points the repository's own distributions
declare (`[project.entry-points."oeh_policy.backends"]` in python/*/pyproject.toml), built by registry.external_backends
itself; oeh_eval's rows from its benchmark registry. Installed distributions and rows discovered on PYTHONPATH are not read,
so the output depends on the tree only, never on the environment.

Deterministic: the same tree gives the same bytes. Rows keep registry order, everything else is sorted; no clock, no
absolute path, no hash-seed-dependent order. Generation fails when two Service Definition modules import each other in a
cycle (R1.4), when a service key's namespace has no layer (LAYERS), or when two definition modules claim one key.

No Python identity (identity_files, configuration_sha256, plugins_sha256) reads these files. The transport table is
part of the kernel binary (include_str!), so it is covered wherever the kernel's sha256 is; a change to it rebuilds the
kernel, and CI's rust job runs (the file is under crates/).

A Service Definition module is a module with a top-level `SERVICE = "<key>"` (the convention of oeh_policy.backends,
decision.transport_service, perception.locate_definition, memory.clock_service, memory.store_service, oeh_eval.plugins).
An import is any `import` / `from ... import` statement of the module, at any depth, relative ones resolved; only direct
imports are edges.

The R1.4 findings (A6) cover every module of the packages the graph reads (oeh_policy and oeh_eval), not only the rows'
and definitions' modules: a module imports a module of a higher layer, or a lower layer's module that is not a Service
Definition. A module's layer is its row's (the first key the row provides), else its definition's (the key's), else its
package's: a package one level below oeh_policy or oeh_eval takes the single layer of the rows and definitions inside it.
A module at a package's root with neither (runtime, teacher, contracts, matrix, campaign ...: core and Consumers) has no
layer, so its imports, and imports of it, are not R1.4 findings. An alias shell (alias_target: a docstring, `import sys`,
`from ... import <name> as _implementation`, `sys.modules[__name__] = _implementation`) is an old name, not a module: it
is not scanned, and an import of it counts as an import of the module it names.

Needs Python 3.10 or newer (what oeh-policy admits) and nothing outside the standard library; run as a script it puts the
tree's python/oeh-plugins, python/oeh-policy and python/oeh-eval first on sys.path.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = 'scripts/plugins/gen-plugin-graph.py'
GRAPH_JSON = 'scripts/plugins/plugin-graph.json'
GRAPH_MD = 'docs/plugin-graph.md'
# Where the Rust twin compiles it in from (crates/oeh-proto/src/transport_table.rs, include_str!): the table lives with
# the crate that builds it into the kernel, so a binary and its table always come from one tree (open question 10).
TRANSPORTS_JSON = 'crates/oeh-proto/generated/decision-transports.json'
OUTPUTS = (GRAPH_JSON, GRAPH_MD, TRANSPORTS_JSON)
# Where earlier generators wrote a file that now lives elsewhere. `--check` fails while one exists (a rebase that kept
# it would leave a second table nothing checks against the code); generating deletes it.
RETIRED = {'scripts/plugins/decision-transports.json': TRANSPORTS_JSON}  # A4, E5 -> A4b
GRAPH_SCHEMA = 'oeh.plugin_graph.v1'
# v2 (E5): every transport is a row, so the per-transport `source` (`row` | `legacy`) is gone and `row`, `module` are never
# null; v1 had the LEGACY fallback.
TRANSPORTS_SCHEMA = 'oeh.decision_transports.v2'
STALE = f'stale: run {GENERATOR} and commit'
SOURCE_PACKAGES = ('oeh-plugins', 'oeh-policy', 'oeh-eval')  # put on sys.path when run as a script

# The layer of a service key, by its first segment (docs/plugin-protocol.md §13). A key in a namespace not listed fails
# generation: a new namespace says which layer it belongs to here.
LAYERS = {
    'bench': 'L1',
    'policy': 'L2',
    'scene': 'L3', 'gripper_state': 'L3',
    'skills': 'L4', 'action': 'L4',
    'decision': 'L5', 'tool': 'L5',
    'context': 'L6', 'memory': 'L6',
    'experience': 'L7', 'subgoal': 'L7', 'attribution': 'L7', 'skill': 'L7', 'base': 'L7',
}
LAYER_NAMES = {'L1': 'environment / evaluation', 'L2': 'base policy', 'L3': 'perception', 'L4': 'action and skills',
               'L5': 'decision (Review)', 'L6': 'context / memory / token', 'L7': 'experience and improvement'}


def layer(key) -> str:
    """The layer of a service key (LAYERS), or ValueError naming the key."""
    head = key.split('.', 1)[0]
    if head not in LAYERS:
        raise ValueError(f'service key {key!r} has no layer: add {head!r} to LAYERS in {GENERATOR} '
                         f'(docs/plugin-protocol.md §13)')
    return LAYERS[head]


# --- the tree


def _rel(root, path) -> str:
    return Path(path).relative_to(root).as_posix()


def package_dir(root, top):
    """The directory (or single file) of the top-level package `top` in the tree: python/<distribution>/<top>."""
    found = sorted(p for p in (root / 'python').glob(f'*/{top}') if p.is_dir() and (p / '__init__.py').is_file())
    found += sorted(p for p in (root / 'python').glob(f'*/{top}.py') if p.is_file())
    if len(found) > 1:
        raise ValueError(f'package {top} is in more than one distribution: {[_rel(root, p) for p in found]}')
    return found[0] if found else None


def module_file(root, module):
    """(file, is_package) of a dotted module in the tree, or (None, False) when the tree does not have it."""
    top, *rest = module.split('.')
    base = package_dir(root, top)
    if base is None:
        return None, False
    if base.suffix == '.py':
        return (base, False) if not rest else (None, False)
    path = base.joinpath(*rest)
    if path.with_suffix('.py').is_file() and rest:
        return path.with_suffix('.py'), False
    if (path / '__init__.py').is_file():
        return path / '__init__.py', True
    return None, False


def _entry_point_table(text, group):
    """{name: value} of `[project.entry-points."<group>"]` in a pyproject.toml: tomllib's reading on Python 3.11+, else the
    table's `name = "value"` lines (oeh-policy still admits 3.10, which has no tomllib)."""
    try:
        import tomllib
    except ModuleNotFoundError:
        table, inside = {}, False
        for line in text.splitlines():
            stripped = line.split('#', 1)[0].strip()
            if stripped.startswith('['):
                inside = stripped in (f'[project.entry-points."{group}"]', f"[project.entry-points.'{group}']")
            elif inside and '=' in stripped:
                name, value = (part.strip() for part in stripped.split('=', 1))
                table[name.strip('"\'')] = value.strip('"\'')
        return table
    return tomllib.loads(text).get('project', {}).get('entry-points', {}).get(group, {})


def repo_entry_points(root, group):
    """[(name, value, distribution)] of `group` over the tree's python/*/pyproject.toml, sorted by name; a name declared
    twice is refused."""
    found = {}
    for pyproject in sorted((root / 'python').glob('*/pyproject.toml')):
        for name, value in sorted(_entry_point_table(pyproject.read_text(encoding='utf-8'), group).items()):
            if name in found:
                raise ValueError(f'entry point {name!r} of {group} is declared by {found[name][1]} and '
                                 f'{_rel(root, pyproject.parent)}')
            found[name] = (value, _rel(root, pyproject.parent))
    return [(name, value, distribution) for name, (value, distribution) in sorted(found.items())]


@contextmanager
def declared_entry_points(registry, points):
    """registry.external_backends() over `points` instead of the installed distributions: the real code path, with
    importlib.metadata.entry_points answered from the tree; the cache is cleared before and after."""
    from importlib.metadata import EntryPoint
    group = registry.BACKEND_GROUP
    declared = tuple(EntryPoint(name=name, value=value, group=group) for name, value, _ in points)
    original = registry.entry_points
    registry.entry_points = lambda group=None, **_: tuple(point for point in declared if point.group == group)
    registry.external_backends.cache_clear()
    try:
        yield registry.external_backends()
    finally:
        registry.entry_points = original
        registry.external_backends.cache_clear()


def bindings(root):
    """[(Host, {row id: origin})] of the two Python bindings, rows from the tree only (see the module docstring)."""
    from oeh_plugins import Host
    from oeh_policy import plugins as policy
    from oeh_policy.plugins import registry
    from oeh_eval import plugins as evaluation
    points = repo_entry_points(root, registry.BACKEND_GROUP)
    with declared_entry_points(registry, points) as external:
        rows = tuple(registry.BUILTIN) + tuple(external)
    origins = {row.id: {'source': 'builtin'} for row in registry.BUILTIN}
    by_name = {name: (value, distribution) for name, value, distribution in points}
    for row in external:
        value, distribution = by_name[row.id[len('backend.'):]]
        origins[row.id] = {'source': 'entry_point', 'group': registry.BACKEND_GROUP, 'distribution': distribution,
                           'value': value}
    policy_host = Host(policy.HOST.package, policy.EVENTS, lambda: rows, policy.MOTION_API)
    eval_rows = evaluation.HOST.plugins()
    eval_origins = {row.id: {'source': 'benchmark_registry', 'registry': 'oeh_eval.benchmarks.REGISTRY'}
                    for row in eval_rows}
    return [(policy_host, origins), (evaluation.HOST, eval_origins)]


def qualified(host, row) -> str:
    root = host.package if row.package is None else row.package
    return f'{root}.{row.module}' if root else row.module


# --- imports and Service Definitions


def _package(module, is_package) -> str:
    """The package a module's relative imports start from."""
    return module if is_package else module.rpartition('.')[0]


def _from_target(node, package):
    """The absolute module a `from ... import` names, relative ones resolved against `package`; None when it climbs above
    the top-level package."""
    if not node.level:
        return node.module
    parts = package.split('.')
    if node.level > len(parts):
        return None
    base = '.'.join(parts[:len(parts) - node.level + 1])
    return f'{base}.{node.module}' if node.module else base


def imports(path, module, is_package) -> set:
    """Every absolute name an import statement of the file reaches, at any depth, relative ones resolved: for
    `from a import b`, both `a` and `a.b`."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    package = _package(module, is_package)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _from_target(node, package)
            if target is None:
                continue
            found.add(target)
            found.update(f'{target}.{alias.name}' for alias in node.names)
    return found


def import_statements(path, module, is_package, known) -> list:
    """[(line, name)], sorted, of every import statement of the file, at any depth (inside functions too), relative ones
    resolved: the module each statement loads, as finely as `known` (module names) tells: for `from a import b`, `a.b`
    when it is a known module, else `a`; for `import a.b`, `a.b`."""
    tree = ast.parse(path.read_bytes(), filename=str(path))
    package = _package(module, is_package)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update((node.lineno, alias.name) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            target = _from_target(node, package)
            if target is None:
                continue
            for alias in node.names:
                name = f'{target}.{alias.name}'
                found.add((node.lineno, name if name in known else target))
    return sorted(found)


def alias_target(path, module, is_package):
    """The module an alias shell names, or None for any other file. A shell keeps an old module name working after the
    module moved. It is exactly a docstring and three statements: `import sys` (or `import sys as _sys`), `from <package>
    import <name> as _implementation` (relative <package> resolved), and `sys.modules[__name__] = _implementation`, bare or,
    for a shell that also runs under `python -m`, in the `else:` of `if __name__ == '__main__': _implementation.main()`.
    It holds no code: it is a name, not a dependency, so the R1.4 scan does not scan it and counts an import of it as an
    import of what it names (resolved). A file with anything more is a module, scanned like any other."""
    body = ast.parse(path.read_bytes(), filename=str(path)).body
    if len(body) != 4 or not (isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant)
                              and isinstance(body[0].value.value, str)):
        return None
    head, node, tail = body[1:]
    if not (isinstance(head, ast.Import) and [alias.name for alias in head.names] == ['sys']
            and isinstance(node, ast.ImportFrom) and len(node.names) == 1):
        return None
    bound = node.names[0].asname or node.names[0].name
    replace = f'{head.names[0].asname or "sys"}.modules[__name__] = {bound}'
    if ast.unparse(tail) not in (replace, f"if __name__ == '__main__':\n    {bound}.main()\nelse:\n    {replace}"):
        return None
    target = _from_target(node, _package(module, is_package))
    return None if target is None else f'{target}.{node.names[0].name}'


def resolved(root, module) -> str:
    """`module` through any chain of alias shells in the tree (oeh_policy.stmem_confirmation ->
    oeh_policy.perception.stmem_confirmation -> oeh_policy.memory.stmem_confirmation); itself when it is not a shell.
    ValueError for shells that name each other in a cycle."""
    chain = [module]
    while True:
        path, is_package = module_file(root, chain[-1])
        target = alias_target(path, chain[-1], is_package) if path is not None else None
        if target is None:
            return chain[-1]
        if target in chain:
            raise ValueError('alias shells name each other in a cycle: ' + ' -> '.join(chain + [target]))
        chain.append(target)


def _service_constant(path):
    """The literal `SERVICE = "<key>"` at the top level of a file, or None."""
    text = path.read_text(encoding='utf-8')
    if 'SERVICE' not in text:
        return None
    for node in ast.parse(text, filename=str(path)).body:
        target = value = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target, value = node.targets[0], node.value
        elif isinstance(node, ast.AnnAssign):
            target, value = node.target, node.value
        if (isinstance(target, ast.Name) and target.id == 'SERVICE' and isinstance(value, ast.Constant)
                and isinstance(value.value, str)):
            return value.value
    return None


def _module_name(base, path):
    parts = list(path.relative_to(base.parent).with_suffix('').parts)
    if parts[-1] == '__init__':
        return '.'.join(parts[:-1]), True
    return '.'.join(parts), False


def tree_modules(root, packages) -> dict:
    """{module: (file, is_package)} of every module of the given top-level packages in the tree (tests excluded), in
    package order, then file order."""
    found = {}
    for top in sorted(set(packages)):
        base = package_dir(root, top)
        if base is None or base.suffix == '.py':
            continue
        for path in sorted(base.rglob('*.py')):
            if 'tests' in path.relative_to(base).parts:
                continue
            module, is_package = _module_name(base, path)
            found[module] = (path, is_package)
    return found


def scanned_packages(hosts) -> set:
    """The top-level packages the graph reads: each host's and those of the rows' modules (oeh_policy, oeh_eval)."""
    return {qualified(host, row).split('.')[0] for host, _ in hosts for row in host.plugins()} | {
        host.package for host, _ in hosts}


def definitions(root, packages) -> list:
    """The Service Definition modules of the given top-level packages, sorted by service key: [{service, layer, module,
    file, imports}] where `imports` are the other definition modules it imports directly. ValueError for a key two modules
    claim and for a cycle among definition modules (R1.4), naming the cycle."""
    found = {}
    for module, (path, is_package) in tree_modules(root, packages).items():
        key = _service_constant(path)
        if key is None:
            continue
        if key in found:
            raise ValueError(f'service {key} has two Service Definition modules: {found[key]["module"]} and {module}')
        found[key] = {'service': key, 'layer': layer(key), 'module': module, 'file': _rel(root, path),
                      '_imports': imports(path, module, is_package)}
    modules = {entry['module'] for entry in found.values()}
    for entry in found.values():
        entry['imports'] = sorted((entry.pop('_imports') & modules) - {entry['module']})
    _refuse_cycle({entry['module']: entry['imports'] for entry in found.values()})
    return [found[key] for key in sorted(found)]


def _refuse_cycle(edges):
    """ValueError naming the first cycle of a directed graph {node: [nodes]} (nodes visited in sorted order)."""
    state, stack = {}, []

    def visit(node):
        state[node] = 'open'
        stack.append(node)
        for nxt in sorted(edges.get(node, ())):
            if state.get(nxt) == 'open':
                cycle = stack[stack.index(nxt):] + [nxt]
                raise ValueError('Service Definition modules import each other in a cycle: ' + ' -> '.join(cycle)
                                 + ' (docs/plugin-protocol.md R1.4: the graph of definition modules is acyclic)')
            if nxt not in state:
                visit(nxt)
        stack.pop()
        state[node] = 'done'

    for node in sorted(edges):
        if node not in state:
            visit(node)


def _subpackage(module, modules):
    """The package one level below the top-level package that `module` lies in (or is), or None (a root module)."""
    name = '.'.join(module.split('.')[:2])
    return name if name.count('.') == 1 and modules.get(name, (None, False))[1] else None


def layers(hosts, defs, modules) -> tuple:
    """({module: layer} for every module of `modules` that has one, {package: [layers]}) for the R1.4 scan.

    A module's layer: its row's (the first key the row provides, as A4 reads a row), else its Service Definition's (the
    key's), else its package's. The packages are those one level below a top-level package (oeh_policy.perception,
    oeh_eval.plugins ...); each lists the layers of the rows and definitions inside it, and its other modules take that
    layer when there is exactly one. A root module with neither row nor definition (core and Consumers: runtime, teacher,
    matrix ...) and the modules of a package with no or mixed layers have none."""
    own = {}
    for host, _ in hosts:
        for row in host.plugins():
            if row.provide:
                own.setdefault(qualified(host, row), layer(row.provide[0]))
    for entry in defs:
        own.setdefault(entry['module'], entry['layer'])
    packages = {name: set() for name in modules if _subpackage(name, modules) == name}
    for module, value in own.items():
        if _subpackage(module, modules) in packages:
            packages[_subpackage(module, modules)].add(value)
    found = {}
    for module in modules:
        inherited = packages.get(_subpackage(module, modules), set())
        value = own.get(module, next(iter(inherited)) if len(inherited) == 1 else None)
        if value is not None:
            found[module] = value
    return found, {name: sorted(values) for name, values in sorted(packages.items())}


def layer_imports(root, hosts, defs) -> list:
    """The R1.4 findings statement by statement, over every module of the packages the graph reads: [{from, to, what, file,
    line, imported}], sorted. A finding is an import of a module of a higher layer than the importer's (upward), or of a
    lower layer's module that is not a Service Definition (cross-layer dependencies point downward and only through
    Service Definitions). Imports at any depth count, relative ones resolved; alias shells are not scanned, and an import
    of one counts as an import of the module it names (`imported` keeps the name the statement used)."""
    modules = tree_modules(root, scanned_packages(hosts))
    layer_of, _ = layers(hosts, defs, modules)
    definition_modules = {entry['module'] for entry in defs}
    targets = {}
    found = []
    for module, (path, is_package) in modules.items():
        own = layer_of.get(module)
        if own is None or alias_target(path, module, is_package) is not None:
            continue
        source = f'{own} definition' if module in definition_modules else own
        for line, name in import_statements(path, module, is_package, modules):
            if name not in modules:
                continue
            if name not in targets:
                targets[name] = resolved(root, name)
            target = targets[name]
            other = layer_of.get(target)
            if target == module or other is None or other == own:
                continue
            if other > own:
                what = f'{source} imports the {other} definition' if target in definition_modules else \
                    f'{source} imports an {other} module'
            elif target not in definition_modules:
                what = f'{source} imports an {other} module that is not a Service Definition'
            else:
                continue
            found.append({'from': module, 'to': target, 'what': what, 'file': _rel(root, path), 'line': line,
                          'imported': name})
    return sorted(found, key=lambda item: (item['from'], item['to'], item['line'], item['imported']))


def findings(root, hosts, defs) -> list:
    """The import findings, sorted: R1.3, a row's module imports another row's module (Providers never import each
    other); R1.4, layer_imports() by module pair (any module of oeh_policy and oeh_eval, A6; A4 read only the rows' and
    definitions' modules)."""
    providers = dict.fromkeys(qualified(host, row) for host, _ in hosts for row in host.plugins())
    found = set()
    for module in providers:
        path, is_package = module_file(root, module)
        if path is None:
            continue
        reached = imports(path, module, is_package)
        for other in sorted((reached & set(providers)) - {module}):
            found.add(('R1.3', module, other, 'a Provider module imports another Provider module'))
    found.update(('R1.4', item['from'], item['to'], item['what']) for item in layer_imports(root, hosts, defs))
    return [{'rule': rule, 'from': source, 'to': target, 'what': what} for rule, source, target, what in sorted(found)]


# --- the graph


def graph(root=ROOT, hosts=None) -> dict:
    """The oeh.plugin_graph.v1 document of the tree (`hosts`: bindings(root), when already built)."""
    hosts = bindings(root) if hosts is None else hosts
    packages = scanned_packages(hosts)
    defs = definitions(root, packages)
    by_key = {entry['service']: entry['module'] for entry in defs}
    documents = []
    for host, origins in hosts:
        manifests = host.plugins()
        host.names()  # refuses a duplicate id
        rows = []
        for row in manifests:
            module = qualified(host, row)
            path, _ = module_file(root, module)
            rows.append({'id': row.id, 'origin': origins[row.id], 'module': module,
                         'file': _rel(root, path) if path is not None else None, 'manifest': row.document()})
        services = {}
        for row in manifests:
            for key in dict.fromkeys(row.provide):
                services.setdefault(key, {'providers': [], 'injected_by': []})['providers'].append(row.id)
            for key in dict.fromkeys(row.inject):
                services.setdefault(key, {'providers': [], 'injected_by': []})['injected_by'].append(row.id)
        for key, entry in services.items():
            entry.update(layer=layer(key), definition=by_key.get(key))
        events = {event: {'mode': mode, 'listeners': [row.id for row in manifests if event in row.on]}
                  for event, mode in host.events.items()}
        documents.append({'host': host.package, 'events': events, 'rows': rows, 'services': services})
    _, package_layers = layers(hosts, defs, tree_modules(root, packages))
    return {'schema': GRAPH_SCHEMA, 'generator': GENERATOR, 'protocol': 'docs/plugin-protocol.md §12 A4',
            'hosts': documents, 'definitions': defs, 'package_layers': package_layers,
            'findings': findings(root, hosts, defs)}


def transports(root=ROOT, hosts=None) -> dict:
    """The oeh.decision_transports.v2 table: decision.transport's vocabulary and every transport's row, module and
    capabilities, in the registry's order (every transport is a row), read through the definition's own functions on
    oeh_policy's rows."""
    from oeh_policy.decision import transport_service as definition
    hosts = bindings(root) if hosts is None else hosts
    host = next(host for host, _ in hosts if host.package == 'oeh_policy')
    rows = definition.registered(host)
    table = []
    for name in definition.names(host):
        row = rows[name]
        table.append({'name': name, 'row': row.id, 'module': qualified(host, row),
                      'capabilities': definition.capabilities(host, name)})
    path, _ = module_file(root, definition.__name__)
    return {'schema': TRANSPORTS_SCHEMA, 'generator': GENERATOR, 'protocol': 'docs/plugin-protocol.md R13.3, R13.4',
            'service': definition.SERVICE, 'definition': {'module': definition.__name__, 'file': _rel(root, path)},
            'row_prefix': definition.ROW_PREFIX, 'default': definition.DEFAULT,
            'capability_keys': list(definition.CAPABILITY_KEYS),
            'boolean_capabilities': list(definition.BOOLEAN_CAPABILITIES),
            'effort_scales': {scale: sorted(values) for scale, values in sorted(definition.EFFORT_SCALES.items())},
            'provider_api': list(definition.PROVIDER_API), 'lifecycle': list(definition.LIFECYCLE),
            'class_entry': definition.CLASS_ENTRY, 'unknown': dict(definition.UNKNOWN), 'transports': table}


def dumps(document) -> str:
    """A generated JSON file's bytes: keys sorted, two-space indent, one trailing newline."""
    return json.dumps(document, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False) + '\n'


# --- Markdown


def _node(prefix, name):
    return prefix + re.sub(r'[^A-Za-z0-9]', '_', name)


def _cell(values):
    return ', '.join(f'`{value}`' for value in values) if values else '—'


def _origin(origin):
    if origin['source'] == 'entry_point':
        return f'entry point `{origin["value"]}` ({origin["distribution"]})'
    if origin['source'] == 'benchmark_registry':
        return 'benchmark registry'
    return origin['source']


def _row_layer(row):
    provide = row['manifest']['provide']
    return layer(provide[0]) if provide else None


def _host_section(entry):
    lines = [f'## Host `{entry["host"]}`', '']
    lines += ['Rows → services: a solid edge is `provide`, a dashed edge is `inject`. Rows and services are grouped by the '
              'layer of the service (a row by the first key it provides).', '', '```mermaid', 'flowchart LR']
    groups = {}
    for row in entry['rows']:
        groups.setdefault(_row_layer(row), {'rows': [], 'services': []})['rows'].append(row)
    for key, service in sorted(entry['services'].items()):
        groups.setdefault(service['layer'], {'rows': [], 'services': []})['services'].append(key)
    for name in sorted(groups, key=lambda value: (value is None, value or '')):
        group = groups[name]
        label = f'{name} {LAYER_NAMES[name]}' if name else 'no service'
        lines.append(f'  subgraph {_node("layer_", entry["host"] + "_" + (name or "none"))}["{label}"]')
        for row in group['rows']:
            lines.append(f'    {_node("row_", row["id"])}["{row["id"]}<br/>{row["manifest"]["kind"]}"]')
        for key in group['services']:
            lines.append(f'    {_node("svc_", key)}(["{key}"])')
        lines.append('  end')
    for row in entry['rows']:
        for key in row['manifest']['provide']:
            lines.append(f'  {_node("row_", row["id"])} --> {_node("svc_", key)}')
        for key in row['manifest']['inject']:
            lines.append(f'  {_node("row_", row["id"])} -.-> {_node("svc_", key)}')
    lines += ['```', '', '| Row | Kind | Module | Provide | Inject | Events | Origin |', '|---|---|---|---|---|---|---|']
    for row in entry['rows']:
        manifest = row['manifest']
        events = [f'{event} → {function}' for event, function in sorted(manifest['events'].items())]
        lines.append(f'| `{row["id"]}` | {manifest["kind"]} | `{row["module"]}` | {_cell(manifest["provide"])} | '
                     f'{_cell(manifest["inject"])} | {_cell(events)} | {_origin(row["origin"])} |')
    lines += ['', '| Service | Layer | Service Definition | Providers | Injected by |', '|---|---|---|---|---|']
    for key, service in sorted(entry['services'].items()):
        definition = f'`{service["definition"]}`' if service['definition'] else 'none'
        lines.append(f'| `{key}` | {service["layer"]} | {definition} | {_cell(service["providers"])} | '
                     f'{_cell(service["injected_by"])} |')
    lines += ['', '| Event | Mode | Listeners |', '|---|---|---|']
    for event, info in entry['events'].items():
        lines.append(f'| `{event}` | {info["mode"]} | {_cell(info["listeners"])} |')
    return lines + ['']


def markdown(document, table) -> str:
    """docs/plugin-graph.md: the graph document and the transport table, for a reader."""
    lines = ['# Plugin module graph', '',
             f'Generated by `{GENERATOR}` from the code; do not edit. Rewrite it with `python3 {GENERATOR}` whenever a '
             'manifest row, an entry point, a benchmark registry entry, a Service Definition module, a Provider\'s imports, '
             'an import that adds or removes an R1.4 finding anywhere in `oeh_policy` or `oeh_eval`, '
             f'or the `decision.transport` vocabulary changes; CI runs `python3 {GENERATOR} --check` and fails when this file, '
             f'[`plugin-graph.json`](../{GRAPH_JSON}) or [`decision-transports.json`](../{TRANSPORTS_JSON}) is stale. '
             'Rules: [plugin protocol](plugin-protocol.md) §12 A4, R1.3, R1.4, R13.4.', '',
             'Rows come from the tree only: `oeh_policy.plugins.registry.BUILTIN`, the `oeh_policy.backends` entry points '
             'the repository\'s distributions declare in their `pyproject.toml`, and `oeh_eval`\'s benchmark registry. '
             'Installed distributions and backends discovered on `PYTHONPATH` at run time are not listed.', '']
    for entry in document['hosts']:
        lines += _host_section(entry)
    lines += ['## Service Definition modules (R1.4)', '',
              'A Service Definition module is a module with a top-level `SERVICE = "<key>"`. An edge is a direct import of one '
              'definition module by another; generation fails on a cycle.', '', '```mermaid', 'flowchart TB']
    by_layer = {}
    for entry in document['definitions']:
        by_layer.setdefault(entry['layer'], []).append(entry)
    for name in sorted(by_layer):
        lines.append(f'  subgraph {_node("def_layer_", name)}["{name} {LAYER_NAMES[name]}"]')
        for entry in by_layer[name]:
            lines.append(f'    {_node("def_", entry["module"])}["{entry["service"]}<br/>{entry["module"]}"]')
        lines.append('  end')
    for entry in document['definitions']:
        for other in entry['imports']:
            lines.append(f'  {_node("def_", entry["module"])} --> {_node("def_", other)}')
    lines += ['```', '', '| Layer | Service | Definition module | Imports definitions |', '|---|---|---|---|']
    for entry in sorted(document['definitions'], key=lambda item: (item['layer'], item['service'])):
        lines.append(f'| {entry["layer"]} | `{entry["service"]}` | `{entry["module"]}` | {_cell(entry["imports"])} |')
    defined = {entry['service'] for entry in document['definitions']}
    missing = sorted({key for host in document['hosts'] for key in host['services']} - defined)
    lines += ['', f'Services without a definition module: {_cell(missing)}.', '',
              '## Layers of the packages (R1.4)', '',
              'A module\'s layer is its row\'s (the first key the row provides), else its Service Definition\'s, else its '
              'package\'s: a package below `oeh_policy` or `oeh_eval` takes the single layer of the rows and definitions '
              'inside it. Root modules with neither (core and Consumers: `runtime`, `teacher`, `matrix` ...) and the modules '
              'of a package without one layer have no layer and are not R1.4 findings either way.', '',
              '| Package | Layers of its rows and definitions | Layer of its other modules |', '|---|---|---|']
    for name, values in document['package_layers'].items():
        lines.append(f'| `{name}` | {", ".join(values) or "—"} | {values[0] if len(values) == 1 else "none"} |')
    lines += ['', '## Import findings (R1.3, R1.4)', '',
              'R1.3: a Provider module (a row\'s module) imports another row\'s module. R1.4: a module imports a module of a '
              'higher layer than its own, or a lower layer\'s module that is not a Service Definition (cross-layer '
              'dependencies point downward and only through Service Definitions). R1.4 scans every module of `oeh_policy` '
              'and `oeh_eval`, imports at any depth (inside functions too), relative ones resolved; an alias shell (a '
              'docstring, `import sys`, `from … import … as _implementation`, `sys.modules[__name__] = _implementation`, '
              'nothing else) is an old name, not scanned, and an import of it counts as one of the module it names. '
              'Listed, not refused: a new finding shows up in this file\'s diff.', '']
    if document['findings']:
        lines += ['| Rule | From | To | What |', '|---|---|---|---|']
        lines += [f'| {item["rule"]} | `{item["from"]}` | `{item["to"]}` | {item["what"]} |' for item in document['findings']]
    else:
        lines.append('None.')
    lines += ['', '## `decision.transport` table (R13.4)', '',
              f'From `{table["definition"]["module"]}`; the machine-readable table is '
              f'[`decision-transports.json`](../{TRANSPORTS_JSON}), which `oeh-proto` compiles into the kernel '
              '(`include_str!`), and `oeh-brain`\'s `brain-teacher` row admits the transports whose `brain_channel` is '
              f'true. Default transport: `{table["default"]}`. Every transport is a row; its capabilities are its '
              'Provider\'s `CAPABILITIES`. There is no fallback.', '']
    names = [entry['name'] for entry in table['transports']]
    lines.append('| Capability | ' + ' | '.join(f'`{name}`' for name in names) + ' |')
    lines.append('|---|' + '---|' * len(names))
    lines.append('| module | ' + ' | '.join(f'`{entry["module"]}`' for entry in table['transports']) + ' |')
    for key in table['capability_keys']:
        values = [json.dumps(entry['capabilities'][key]) for entry in table['transports']]
        lines.append(f'| `{key}` | ' + ' | '.join(f'`{value}`' for value in values) + ' |')
    return '\n'.join(lines) + '\n'


# --- generate / check


def generate(root=ROOT) -> dict:
    """{repo-relative path: text} of the three generated files."""
    hosts = bindings(root)
    document = graph(root, hosts)
    table = transports(root, hosts)
    return {GRAPH_JSON: dumps(document), GRAPH_MD: markdown(document, table), TRANSPORTS_JSON: dumps(table)}


def stale(root, generated) -> list:
    """The generated paths whose committed file is missing or has other bytes."""
    return [path for path, text in generated.items()
            if not (root / path).is_file() or (root / path).read_bytes() != text.encode('utf-8')]


def retired(root) -> list:
    """The retired output paths (RETIRED) that still exist in the tree."""
    return [path for path in RETIRED if (root / path).exists()]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog=GENERATOR, description='Generate the plugin module graph and the decision.transport '
                                     'table (docs/plugin-protocol.md §12 A4, R13.4), or check that the committed ones are fresh.')
    parser.add_argument('--check', action='store_true', help='write nothing; exit 1 and name each stale file when a '
                        'committed file differs from what the code generates, and each retired output still present')
    parser.add_argument('--root', type=Path, default=ROOT, help='the repository tree (default: this script\'s)')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    generated = generate(root)
    if args.check:
        found = stale(root, generated)
        for path in found:
            print(f'stale: {path}')
        old = retired(root)
        for path in old:
            print(f'retired: {path} (the generator writes {RETIRED[path]}; delete it)')
        if found or old:
            print(STALE)
            return 1
        print(f'fresh: {", ".join(generated)}')
        return 0
    for path, text in generated.items():
        target = root / path
        if not target.is_file() or target.read_bytes() != text.encode('utf-8'):
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(text.encode('utf-8'))
            print(f'wrote {path}')
        else:
            print(f'unchanged {path}')
    for path in retired(root):
        (root / path).unlink()
        print(f'removed {path} (retired: now {RETIRED[path]})')
    return 0


if __name__ == '__main__':
    _root = ROOT
    for _i, _arg in enumerate(sys.argv):
        if _arg == '--root' and _i + 1 < len(sys.argv):
            _root = Path(sys.argv[_i + 1]).resolve()
        elif _arg.startswith('--root='):
            _root = Path(_arg.split('=', 1)[1]).resolve()
    sys.path[:0] = [str(_root / 'python' / name) for name in SOURCE_PACKAGES]
    raise SystemExit(main())
