"""F7b: the stmem model-call helpers live in memory (L6), and no perception module (L3) imports an L6 module or definition.

F7 (#153) cut the L3<->L6 stmem ring with two definitions but left one upward edge: perception's stmem_confirmation,
stmem_semantics and stmem_perception imported the L6 definition memory.spatial_definition (docs/plugin-protocol.md R1.4:
cross-layer dependencies point downward). F7b moved the memory-side work into memory, unchanged:

  ObservationReviews  perception.stmem_confirmation -> memory.stmem_confirmation (the whole module)
  EntityDescriptions  perception.stmem_semantics    -> memory.stmem_semantics (the whole module)
  SemanticClient      perception.stmem_perception   -> memory.stmem_semantic_client (the class; the module keeps the worker:
                      PerceptionWorker, DA3SAM3, SAM3Segmenter, main, which are perception's)
  MemoryLLMContractError, raised by the worker and by memory's LLM contract: memory.spatial_definition ->
                      perception.memory_evidence_definition (the L3 definition; memory.spatial_definition re-exports it)

The perception paths of the two whole modules are sys.modules alias shells (the package-root names reach them through
those shells). The shells hold no code; every other perception module is scanned for imports, top level and lazy. What a
shell is and what a chain of them names is the module graph generator's (scripts/plugins/gen-plugin-graph.py alias_target,
resolved: A6 moved them there, and its R1.4 scan of the whole package uses the same two).
"""
import ast
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

import oeh_policy
from oeh_policy.plugins import registry

PACKAGE = Path(oeh_policy.__file__).parent
PERCEPTION = PACKAGE / 'perception'
ROOT = PACKAGE.parents[2]
_spec = importlib.util.spec_from_file_location('gen_plugin_graph', ROOT / 'scripts' / 'plugins' / 'gen-plugin-graph.py')
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)
L6_NAMESPACES = ('context', 'memory')  # the service namespaces of L6 (scripts/plugins/gen-plugin-graph.py LAYERS)
# the alias shells under perception/ and what each names (nothing else under perception/ may be a shell)
SHELLS = {'stmem_confirmation': 'oeh_policy.memory.stmem_confirmation', 'stmem_semantics': 'oeh_policy.memory.stmem_semantics'}


def _name(path):
    return 'oeh_policy.' + path.relative_to(PACKAGE).with_suffix('').as_posix().replace('/', '.')


def _is_module(name):
    path = PACKAGE.joinpath(*name.split('.')[1:])
    return path.with_suffix('.py').is_file() or (path / '__init__.py').is_file()


def _imported(path, text=None):
    """Every oeh_policy module a file imports, at the top level or lazily inside a function, relative imports resolved."""
    parts = _name(path).split('.')
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8') if text is None else text)):
        if isinstance(node, ast.ImportFrom):
            base = parts[:len(parts) - node.level] if node.level else []
            module = '.'.join(base + ([node.module] if node.module else []))
            found |= {f'{module}.{a.name}' if _is_module(f'{module}.{a.name}') else module for a in node.names}
        elif isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
    return {m for m in found if m == 'oeh_policy' or m.startswith('oeh_policy.')}


def _alias_target(path):
    """The module an alias shell names, or None for a module that is not a shell (the generator's alias_target)."""
    return gen.alias_target(path, _name(path), False)


def _resolved(name):
    """A module name through any chain of alias shells (package root -> perception -> memory; the generator's resolved)."""
    return gen.resolved(ROOT, name)


def _l6(name):
    """Whether an oeh_policy module is L6: a module of the memory or context package (definitions included), a row module or
    definition of an L6 service elsewhere in the package (the root-level budget Providers), or an alias of one."""
    def direct(module):
        if module.startswith(tuple(f'oeh_policy.{p}.' for p in L6_NAMESPACES)) or module in {f'oeh_policy.{p}' for p in L6_NAMESPACES}:
            return True
        return module in _L6_ROWS_AND_DEFINITIONS
    return direct(name) or direct(_resolved(name))


def _l6_rows_and_definitions():
    found = {'oeh_policy.' + row.module for row in registry.BUILTIN
             if any(key.split('.')[0] in L6_NAMESPACES for key in row.provide)}
    for path in PACKAGE.rglob('*.py'):
        for node in ast.parse(path.read_text(encoding='utf-8')).body:
            if (isinstance(node, ast.Assign) and [ast.unparse(t) for t in node.targets] == ['SERVICE']
                    and isinstance(node.value, ast.Constant) and str(node.value.value).split('.')[0] in L6_NAMESPACES):
                found.add(_name(path))
    return found


_L6_ROWS_AND_DEFINITIONS = _l6_rows_and_definitions()


# G4 (R1.4): no perception module imports an L6 module or definition

def test_the_l6_set_is_what_the_scan_needs():
    # the definitions and the root-level Providers the scan must see as L6, and the moved helpers under every path
    for name in ('oeh_policy.memory.spatial_definition', 'oeh_policy.context.budget_service', 'oeh_policy.context.estimate_service',
                 'oeh_policy.llm_budget', 'oeh_policy.input_budget', 'oeh_policy.input_context', 'oeh_policy.stmem_llm_contract',
                 'oeh_policy.stmem_confirmation', 'oeh_policy.perception.stmem_confirmation', 'oeh_policy.stmem_semantics',
                 'oeh_policy.memory.stmem_semantic_client'):
        assert _l6(name), name
    for name in ('oeh_policy.perception.memory_evidence_definition', 'oeh_policy.perception.stmem_perception',
                 'oeh_policy.stmem_perception', 'oeh_policy.perception.stmem_geometry', 'oeh_policy.plugins'):
        assert not _l6(name), name


def test_no_perception_module_imports_an_l6_module_or_definition():
    """The whole perception package (every *.py under perception/, not only the row modules)."""
    files = sorted(PERCEPTION.rglob('*.py'))
    assert len(files) > 50  # the scan covers the package, not a list
    found, shells = set(), {}
    for path in files:
        target = _alias_target(path)
        if target is not None:
            shells[path.stem] = target
            continue
        found |= {(path.relative_to(PERCEPTION).as_posix(), m) for m in _imported(path) if _l6(m)}
    assert not found, sorted(found)
    assert shells == SHELLS


def test_no_perception_module_imports_a_shell_of_the_moved_helpers():
    """Perception code never reaches the moved helpers through their old perception or package-root names either."""
    old = {f'oeh_policy.perception.{name}' for name in SHELLS} | {f'oeh_policy.{name}' for name in SHELLS}
    found = {(path.name, m) for path in sorted(PERCEPTION.rglob('*.py')) if _alias_target(path) is None
             for m in _imported(path) if m in old}
    assert not found, sorted(found)


def test_the_scan_sees_an_upward_import():
    """The scan is not vacuous: F7's edges (top level, lazy, relative) are found in a perception file."""
    path = PERCEPTION / 'stmem_perception.py'
    for text, module in (('from oeh_policy.memory.spatial_definition import authorize', 'oeh_policy.memory.spatial_definition'),
                         ('def f():\n    from oeh_policy.memory import spatial_definition as s', 'oeh_policy.memory.spatial_definition'),
                         ('def f():\n    from ..memory.spatial_definition import ask', 'oeh_policy.memory.spatial_definition'),
                         ('from ..context import budget_service', 'oeh_policy.context.budget_service'),
                         ('import oeh_policy.llm_budget', 'oeh_policy.llm_budget'),
                         ('from .. import stmem_semantics', 'oeh_policy.stmem_semantics')):
        assert [m for m in _imported(path, text) if _l6(m)] == [module], text


@pytest.mark.parametrize('name', sorted(SHELLS))
def test_a_perception_shell_holds_no_code(name):
    """A shell is exactly a docstring and the three alias statements, so no perception code hides behind the exemption."""
    tree = ast.parse((PERCEPTION / f'{name}.py').read_text(encoding='utf-8'))
    body = [ast.unparse(node) for node in tree.body[1:]]
    assert isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant)
    assert body == ['import sys as _sys', f'from ..memory import {name} as _implementation',
                    '_sys.modules[__name__] = _implementation']


def test_the_worker_loads_no_l6_module():
    """In a fresh process the worker's modules (the stmem worker process and the remote-inference server import these) load no
    memory or context module and no decision transport."""
    code = ('import json, sys\n'
            'import oeh_policy.perception.stmem_perception, oeh_policy.perception.stmem_inference\n'
            'import oeh_policy.perception.stmem_evidence, oeh_policy.perception.memory_evidence_definition\n'
            'import oeh_policy.stmem_perception\n'
            'print(json.dumps(sorted(m for m in sys.modules if m.startswith(("oeh_policy.memory", "oeh_policy.context", '
            '"oeh_policy.teacher", "oeh_policy.codex_teacher", "oeh_policy.decision", "oeh_policy.llm_budget", '
            '"oeh_policy.input_budget", "oeh_policy.input_context")))))\n')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == []


# the moves: one implementation under every path

@pytest.mark.parametrize('name', sorted(SHELLS))
@pytest.mark.parametrize('first', ['oeh_policy.{}', 'oeh_policy.perception.{}', 'oeh_policy.memory.{}'])
def test_the_moved_module_is_one_module_under_three_paths(name, first):
    """Whichever path a process imports first, the package-root, perception and memory names are one module in memory/."""
    code = ('import importlib, json\n'
            f'importlib.import_module({first.format(name)!r})\n'
            f'm = [importlib.import_module(p.format({name!r})) for p in ("oeh_policy.{{}}", "oeh_policy.perception.{{}}", '
            '"oeh_policy.memory.{}")]\n'
            'import oeh_policy.perception as perception, oeh_policy.memory as memory\n'
            f'print(json.dumps([m[0] is m[1] is m[2], m[0].__name__, m[0].__file__.split("oeh_policy/")[-1], '
            f'getattr(perception, {name!r}) is m[0], getattr(memory, {name!r}) is m[0]]))\n')
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [True, f'oeh_policy.memory.{name}', f'memory/{name}.py', True, True]


def test_the_helpers_classes_are_memorys():
    from oeh_policy.memory.stmem_confirmation import ObservationReviews
    from oeh_policy.memory.stmem_semantic_client import SemanticClient
    from oeh_policy.memory.stmem_semantics import EntityDescriptions
    from oeh_policy.perception import stmem_confirmation, stmem_semantics
    import oeh_policy.stmem_confirmation as root_confirmation
    import oeh_policy.stmem_semantics as root_semantics
    assert stmem_confirmation.ObservationReviews is root_confirmation.ObservationReviews is ObservationReviews
    assert stmem_semantics.EntityDescriptions is root_semantics.EntityDescriptions is EntityDescriptions
    for cls in (ObservationReviews, EntityDescriptions, SemanticClient):
        assert cls.__module__.startswith('oeh_policy.memory.stmem_'), cls


def test_the_worker_stays_in_perception_and_semantic_client_left_it():
    from oeh_policy.perception import stmem_perception
    import oeh_policy.stmem_perception as root
    assert root is stmem_perception
    for name in ('PerceptionWorker', 'DA3SAM3', 'SAM3Segmenter', 'main'):
        assert getattr(stmem_perception, name).__module__ == 'oeh_policy.perception.stmem_perception', name
    assert not hasattr(stmem_perception, 'SemanticClient')  # its old attribute path is retired: import memory.stmem_semantic_client
    assert not hasattr(stmem_perception, 'authorize')


def test_the_contract_error_is_one_class_in_the_lower_definition(tmp_path):
    from oeh_policy.memory import spatial_definition, stmem_llm_contract
    from oeh_policy.memory.stmem_semantic_client import SemanticClient
    from oeh_policy.perception import memory_evidence_definition, stmem_perception
    import oeh_policy.stmem_llm_contract as root
    error = memory_evidence_definition.MemoryLLMContractError
    assert error.__module__ == 'oeh_policy.perception.memory_evidence_definition' and error.__bases__ == (ValueError,)
    assert spatial_definition.MemoryLLMContractError is stmem_llm_contract.MemoryLLMContractError is error
    assert root.MemoryLLMContractError is stmem_perception.MemoryLLMContractError is error
    with pytest.raises(error, match='undeclared memory LLM purpose'):
        spatial_definition.authorize({'purpose': 'invented', 'request_id': 'x'})
    client = SemanticClient.__new__(SemanticClient)
    with pytest.raises(error, match='named purpose'):
        client.ask('free prompt', [], 0.)
    worker = stmem_perception.PerceptionWorker.__new__(stmem_perception.PerceptionWorker)
    with pytest.raises(error, match='primary LLM corrections'):
        worker.process({'llm_request': {'purpose': 'visual_review', 'request_id': 'r'}})


def test_the_rows_did_not_change():
    rows = {row.id: row for row in registry.BUILTIN}
    assert (rows['perception.stmem'].module, rows['perception.stmem'].provide, rows['perception.stmem'].inject) == \
        ('perception.stmem_evidence', ('scene.memory_evidence',), ())
    assert (rows['memory.spatial'].module, rows['memory.spatial'].provide, rows['memory.spatial'].inject) == \
        ('memory.spatial', ('memory.spatial',), ('scene.memory_evidence',))
