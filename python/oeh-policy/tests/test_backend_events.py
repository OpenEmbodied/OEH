"""Module C3 (plugin/l2-backend-events): the campaign counts a backend's serving events by role, never by name.

The Service Definition oeh_policy.backends names the roles (EVENT_ROLES); the row backend.openwam declares its event-sidecar
kinds by role (oeh_policy.backends.openwam.EVENTS). The policy runtime writes those kinds (runtime.py, frozen until lane G,
so the kinds keep their names). oeh_eval imports nothing of oeh_policy, so oeh_eval.serving spells the same table (EVENTS),
with the names the campaign records for them (EVIDENCE, SESSION_ATTACHMENT: bytes of every sealed attempt). This file
holds the spellings equal, checks that the runtime emits the declared kinds, and that no other evaluator module spells
one: a renamed event on any side turns it red.
"""
import ast
from pathlib import Path

from oeh_eval import serving
from oeh_policy import backends
from oeh_policy.backends import openwam

PYTHON = Path(__file__).resolve().parents[2]
RUNTIME = PYTHON / 'oeh-policy' / 'oeh_policy' / 'runtime.py'
EVALUATOR = PYTHON / 'oeh-eval' / 'oeh_eval'
POLICY = PYTHON / 'oeh-policy' / 'oeh_policy'
# The other shared_openwam_* kinds the runtime writes: the campaign records them as they are and counts none.
PASSED_THROUGH = {'shared_openwam_recovered', 'shared_openwam_recovery_failed', 'shared_openwam_abort_error'}


def test_the_definition_names_the_event_roles():
    assert backends.EVENT_ROLES == ('transport_retry', 'transport_failure')


def test_backend_openwam_declares_its_serving_events_by_role():
    assert openwam.EVENTS == {'transport_retry': 'shared_openwam_retry', 'transport_failure': 'shared_openwam_failure'}
    assert set(openwam.EVENTS) <= set(backends.EVENT_ROLES)
    assert len(set(openwam.EVENTS.values())) == len(openwam.EVENTS)


def test_the_evaluator_spells_the_rows_events_as_the_row_declares_them():
    assert serving.EVENTS == openwam.EVENTS
    assert serving.EVENT_ROLE == {kind: role for role, kind in openwam.EVENTS.items()}
    # what the campaign records: frozen bytes of every sealed attempt, one name per role
    assert serving.EVIDENCE == {'transport_retry': 'shared_openwam_retries', 'transport_failure': 'shared_openwam_failures'}
    assert set(serving.EVIDENCE) == set(backends.EVENT_ROLES)
    assert serving.SESSION_ATTACHMENT == 'openwam_session'


def _emitted_kinds(path):
    """The literal first arguments of every `*.emit("<kind>", ...)` call in the file."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'emit'
                and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str)):
            found.add(node.args[0].value)
    return found


def test_the_runtime_emits_the_declared_kinds_and_no_other_shared_kind_goes_uncounted_unnoticed():
    emitted = _emitted_kinds(RUNTIME)
    assert set(openwam.EVENTS.values()) <= emitted
    # a new shared_openwam_* kind shows up here: decide whether the evaluator counts it (a new role) or passes it through
    assert {kind for kind in emitted if kind.startswith('shared_openwam_')} - set(openwam.EVENTS.values()) == PASSED_THROUGH


def _string_constants(root):
    """{module file relative to its package's parent: {string constants}} over a package, tests left out."""
    found = {}
    for path in sorted(root.rglob('*.py')):
        if 'tests' in path.relative_to(root).parts:
            continue
        found[str(path.relative_to(root.parent))] = {node.value for node in ast.walk(ast.parse(path.read_text(
            encoding='utf-8'))) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
    return found


def test_only_the_evaluators_copy_spells_a_serving_event_or_its_evidence_names():
    """R2.2: the campaign's sidecar loop, its verdict and its attachments name no backend's events; oeh_eval.serving (a
    part of backend.openwam, C1) holds the evaluator's one spelling."""
    names = set(serving.EVENTS.values()) | set(serving.EVIDENCE.values()) | {serving.SESSION_ATTACHMENT}
    spelled = {module: sorted(constants & names | {c for c in constants if c.startswith('shared_openwam_')})
               for module, constants in _string_constants(EVALUATOR).items()}
    assert {module: found for module, found in spelled.items() if found} == {'oeh_eval/serving.py': sorted(names)}


def test_on_the_policy_side_only_the_row_and_the_frozen_emitter_spell_the_kinds():
    kinds = set(openwam.EVENTS.values())
    spelled = {module: sorted(constants & kinds) for module, constants in _string_constants(POLICY).items()}
    assert {module: found for module, found in spelled.items() if found} == {
        'oeh_policy/backends/openwam.py': sorted(kinds), 'oeh_policy/runtime.py': sorted(kinds)}
