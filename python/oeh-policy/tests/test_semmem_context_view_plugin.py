"""Plugin `context.views.semantic_memory` (L6, F11): the semantic planning projection (oeh_policy.context.semmem_context,
model_context and evidence_slot unchanged) is the views `semantic-snapshot` and `observation-evidence` of the Service
Definition `context.views` (oeh_policy.context.views_service), its fourth Provider. The two Consumers ask the host for the
views instead of importing the module: context_controller.BaseContextController.prepare_turn (model_view, under semmem) and
memory.task_tree_runtime.source (views_service.view, given a runtime). Gates G1 (local), G3, G4, G5, G6, G7, G8 of
docs/plugin-gates.md.

The pinned digests were computed on the trunk 5e5770bd4, where the controller imported semmem_context at module level and
source imported evidence_slot through the memory alias: semmem_view_matrix.py runs the same projections, Consumer calls and
frozen compositions on either tree."""
import asyncio
import copy
import inspect
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import oeh_policy
import semmem_view_matrix as matrix
from oeh_policy import plugins
from oeh_policy.context import context_controller
from oeh_policy.context import semmem_context as provider
from oeh_policy.context import views_service as views
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.memory import task_tree_runtime
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_transport_registry import _imports

ROW_ID = 'context.views.semantic_memory'
ROW = {'id': ROW_ID}
SNAPSHOT, EVIDENCE = 'semantic-snapshot', 'observation-evidence'
PACKAGE = Path(oeh_policy.__file__).parent
PROVIDER_NAMES = {'oeh_policy.context.semmem_context', 'oeh_policy.semmem_context', 'oeh_policy.memory.semmem_context'}

# semmem_view_matrix on the trunk before F11 (5e5770bd4): (cases, distinct digests, aggregate)
PROJECTIONS = (2128, 616, '90078ad007ecfdc867f34a5a6a944721de86cc13b5cf8b056939950c3c573cc9')
CONTROLLER = (426, 75, 'c86c51805741728b98941a00e325451a1b9f9c2d3dac6b19d4389e23b44dd025')
# The prompt, the tool, every request body, the review packet, the task tree's committed state and the semmem events
# (semmem_view_matrix.composition_digests).
COMPOSITIONS = {
    'hierarchical': '999e26b5f38661d2a72bc3b5d9b126be7d54b9bb823cd59f2e4667595e98f3f9',
    'hierarchical-codex': '9709562efa43ca98bdb49d5f9cc90adfd728cbb401f00ae867432514efb584e5',
    'hierarchical-bounded': '24aedafa97e243717960f570772c1758246445cfb79f3c1476670dcf5f23bcdd',
    'base': '22f25819cbf2a8ced5c0e7d68a5bcaba6776c49b7864df6e4d98daa9942c8832',
}
SEMMEM = {'mode': 'review-stmem', 'review': {'teacher': {}}, 'semmem': {'policy': 'hierarchical-policy', 'max_depth': 5}}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg):
    return SimpleNamespace(cfg=cfg)


def summary(found):
    return len(found), len(set(found.values())), matrix.aggregate(found)


def prepare(cfg, root, tree=None, delivery='first'):
    """One prepare_turn through the Consumer (semmem_view_matrix's fixture) under `cfg`: what it leaves behind."""
    return asyncio.run(matrix._prepare_cfg(root, cfg, tree, delivery))


def provenance(cfg, packet=None):
    """task_tree_runtime.source with a runtime under `cfg` (no task tree), the slot computed."""
    packet = packet or matrix.SOURCE_PACKETS['full']()
    return task_tree_runtime.source(packet, 'call-9', SimpleNamespace(cfg=cfg, task_tree=None))


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def semantic_packages(body):
    """Every semantic_context a request body carries (Responses or Codex), in order."""
    found = []
    for text in _strings(body):
        if text.startswith('{'):
            try:
                value = json.loads(text)
            except ValueError:
                continue
            if isinstance(value, dict) and 'semantic_context' in value:
                found.append(value['semantic_context'])
    return found


# --- the row, the definition's views and the Provider

def test_the_row_is_appended_once_after_the_earlier_view_rows_and_listens_without_the_key():
    row = plugins.HOST.manifest(ROW_ID)
    assert (row.module, row.kind, row.provide, row.inject, row.enabled, row.validate, row.phase, row.on) == (
        'context.semmem_context', 'method', (), (), 'enabled', 'validate_config', 'backend', {views.EVENT: 'views'})
    assert row.package is None and row.config_schema == registry.NO_CONFIG
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index('context.views.scene_images') < ids.index(ROW_ID)  # append-only
    assert row in views.listeners(plugins.HOST)
    assert views.check_provider(plugins.HOST.module(row), row) is provider
    # the first view row holds the key; a later view row declares its views on the event (R3.2, open question 14)
    assert [p.id for p in plugins.providers(views.SERVICE)] == ['context.views.scene_metadata']
    assert provider.ROW == ROW_ID and provider.NAME == 'semantic_memory'


def test_the_views_are_in_the_table_and_answered_by_the_unchanged_functions():
    found = {view.name: view for view in views.VIEWS}
    assert found[SNAPSHOT] == views.View(
        SNAPSHOT, '(runtime, packet, *, full=False, include_partial=True, evidence=None, fetched=None) -> dict', True)
    assert found[EVIDENCE] == views.View(EVIDENCE, '(runtime, packet, *, fetched=None) -> dict', True)
    assert provider.VIEWS == (SNAPSHOT, EVIDENCE)
    assert provider.views(stub({})) == ((SNAPSHOT, provider.model_context), (EVIDENCE, provider.evidence_slot))
    # the signatures the table states are the functions'
    assert str(inspect.signature(provider.model_context)) == found[SNAPSHOT].signature.split(' -> ')[0]
    assert str(inspect.signature(provider.evidence_slot)) == found[EVIDENCE].signature.split(' -> ')[0]


def test_the_compatibility_aliases_are_the_provider_module():
    from oeh_policy import semmem_context as root
    from oeh_policy.memory import semmem_context as memory
    assert root is memory is provider and Path(provider.__file__).parent.name == 'context'


@pytest.mark.parametrize('cfg', [{}, {'mode': 'fast'}, {'semmem': None}, {'semmem': {'policy': 'base-policy'}}, None])
def test_the_provider_is_active_for_every_configuration(cfg):
    assert provider.enabled(cfg) is True


# --- G1: no row, no change; the row lowers to no key (G3: freeze, reload)

def test_without_the_row_the_configuration_is_what_contracts_made_it(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert plugins.active(cfg, ROW_ID)
    plugins.check(cfg)
    assert plugins.HOST.manifest(ROW_ID) in views.check(plugins.HOST, cfg)
    assert views.view(plugins.HOST, stub(cfg), SNAPSHOT) is provider.model_context
    assert views.view(plugins.HOST, stub(cfg), EVIDENCE) is provider.evidence_slot
    controller = context_controller.BaseContextController(stub(cfg))
    assert controller.model_view(SNAPSHOT) is provider.model_context
    assert controller.model_view(EVIDENCE) is provider.evidence_slot


def test_the_row_lowers_to_no_key_and_survives_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    for cfg in (rowed, again):
        assert views.view(plugins.HOST, stub(cfg), SNAPSHOT) is provider.model_context
        assert views.view(plugins.HOST, stub(cfg), EVIDENCE) is provider.evidence_slot
    # turning the row off records nothing and changes nothing: the switch is not a flat key (as the other view rows)
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert disabled['plugins']['composed'] == []
    assert views.view(plugins.HOST, stub(disabled), SNAPSHOT) is provider.model_context


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
def test_a_row_config_outside_the_schema_is_refused(review_cfg, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {ROW_ID}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'config': config_value}]}})


# --- G6: the model-visible bytes and the task tree's provenance, trunk against this tree

def test_the_projections_are_the_trunks_byte_for_byte(tmp_path):
    """Both views over packets, spatial bundles and task-tree states: every return value (or error), arguments unchanged."""
    assert summary(matrix.projection_digests(tmp_path / 'module')) == PROJECTIONS
    resolved = views.resolve(plugins.HOST, {}, plugins.collect({}, views.EVENT, stub({})))
    assert summary(matrix.projection_digests(tmp_path / 'host', resolved[EVIDENCE], resolved[SNAPSHOT])) == PROJECTIONS


def test_the_consumers_are_the_trunks_byte_for_byte(tmp_path):
    """prepare_turn under two modes, three policy spellings, eight tree states and seven deliveries (packet texts, the kept
    evidence slot, task_tree_context events, the prepared delivery), and task_tree_runtime.source over six runtimes, five
    packets and three evidence slots (the provenance a task-tree update records)."""
    assert summary(matrix.controller_digests(tmp_path)) == CONTROLLER


def test_frozen_compositions_send_the_trunks_prompt_bodies_packet_and_tree(tmp_path):
    """G6 on real compositions: review-stmem configurations with semmem validated, frozen and reloaded through the host; the
    review teacher's prompt, tool, whole request bodies, the review packet, the task tree's committed state (each node's
    source) and the semmem events."""
    assert matrix.composition_digests(tmp_path / 'plain') == COMPOSITIONS
    assert matrix.composition_digests(tmp_path / 'rowed', rows=[ROW]) == COMPOSITIONS


@pytest.mark.parametrize('name', list(matrix.COMPOSITIONS))
def test_the_compositions_carry_the_views_in_every_body_and_the_slot_in_the_tree(tmp_path, name):
    """The digests above are not vacuous: every body carries the semantic plan with the delivered evidence slot; under the
    task-tree policy the two updates commit with the slot's provenance and the recovery body carries the whole tree."""
    cfg = matrix.composition(tmp_path / 'config', **matrix.COMPOSITIONS[name])
    value = asyncio.run(matrix._run(tmp_path / 'run', cfg))
    assert len(value['bodies']) == 4
    latest = [semantic_packages(body)[-1] for body in value['bodies']]
    for context in latest:
        assert context['evidence']['source'] == 'stmem_context_delivery'
        assert context['evidence']['available_refs'] == ['image-1', 'fixture-frame']
        assert 'reference_times_s' not in context['evidence']
    if name == 'base':
        assert {context['schema'] for context in latest} == {'oeh.semmem.base.v2'} and value['tree'] is None
        assert [event[1]['full_tree'] for event in value['events']] == [False, False, False, True]
        return
    assert [context['revision'] for context in latest] == [0, 1, 2, 2]
    assert [context['evidence']['owner_node_id'] for context in latest] == ['task-0', 'task-1', 'task-2', 'task-2']
    assert ['TaskTree' in context for context in latest] == [False, False, False, True]
    tree = value['tree']
    assert tree['revision'] == 2 and tree['last_departure_time'] == 1.0
    assert tree['nodes']['task-1']['status'] == 'achieved'
    source = tree['nodes']['task-3']['source']  # the recorded event: source() over the slot delivered with call 2
    assert (source['call_id'], source['evidence_owner'], source['available_evidence_refs'], source['evidence_time']) == (
        'call-2', 'task-1', ['image-1', 'fixture-frame'], 1.0)
    assert [event[0] for event in value['events']].count('semmem_update') == 2
    assert '"semantic_context"' not in json.dumps(tree)  # the tree keeps provenance, never the model's projection


def test_without_semmem_the_views_are_not_resolved(monkeypatch, tmp_path):
    """As the import was, the controller resolves the views inside the semmem branch: without semmem prepare_turn never asks
    the host for them (it still asks for scene-frame on a full recovery), and source without a runtime never asks at all."""
    asked = []
    model_view = context_controller.ContextRecords.model_view

    def recording(self, name):
        asked.append(name)
        return model_view(self, name)
    monkeypatch.setattr(context_controller.ContextRecords, 'model_view', recording)
    value = prepare({'mode': 'review-stmem', 'review': {'teacher': {}}}, tmp_path / 'none', delivery='recovery')
    assert 'error' not in value and asked == ['scene-frame']
    asked.clear()
    prepare(copy.deepcopy(SEMMEM), tmp_path / 'semmem')
    assert asked == [EVIDENCE, SNAPSHOT]

    def refuse(host, runtime, name):
        raise AssertionError(f'resolved {name}')
    monkeypatch.setattr(views, 'view', refuse)
    assert task_tree_runtime.source(matrix.SOURCE_PACKETS['full'](), 'call-9')['call_id'] == 'call-9'


def test_a_given_slot_still_resolves_where_the_import_was(monkeypatch):
    """source imported evidence_slot whenever it had a runtime, slot given or not: it resolves the view there too, and uses
    the given slot."""
    asked = []
    view = views.view

    def recording(host, runtime, name):
        asked.append(name)
        return view(host, runtime, name)
    monkeypatch.setattr(views, 'view', recording)
    given = copy.deepcopy(matrix.SOURCE_EVIDENCE['given'])
    result = task_tree_runtime.source(matrix.SOURCE_PACKETS['full'](), 'call-9', SimpleNamespace(cfg={}, task_tree=None),
                                      given)
    assert asked == [EVIDENCE] and result['evidence_time'] == 2.0 and result['available_evidence_refs'] == ['image-2']


# Deliberate regressions: each turns the trunk digests above red.

def _answering(monkeypatch, snapshot=None, evidence=None):
    monkeypatch.setattr(provider, 'views', lambda runtime: ((SNAPSHOT, snapshot or provider.model_context),
                                                            (EVIDENCE, evidence or provider.evidence_slot)))


def test_the_consumers_show_what_the_host_answers(monkeypatch, tmp_path):
    """Both Consumers resolve the views through the host: another semantic snapshot changes the controller's packets and
    every composition's bodies, not source's provenance; another evidence slot changes the provenance source computes
    (exactly the cases with a runtime and no slot given) and every composition."""
    sources = matrix.source_digests(tmp_path / 'trunk-source')

    def probing(*arguments, **options):
        return {**provider.model_context(*arguments, **options), 'probe': True}
    _answering(monkeypatch, snapshot=probing)
    found = matrix.controller_digests(tmp_path / 'snapshot')
    assert summary(found)[2] != CONTROLLER[2]
    assert {key[len('source|'):]: digest for key, digest in found.items() if key.startswith('source|')} == sources
    assert all(digest != COMPOSITIONS[name] for name, digest in matrix.composition_digests(tmp_path / 'c1').items())

    def later(runtime, packet, *, fetched=None):
        return {**provider.evidence_slot(runtime, packet, fetched=fetched), 'provided_at': 99.0}
    _answering(monkeypatch, evidence=later)
    computed = matrix.source_digests(tmp_path / 'source-b')
    assert {key for key in sources if computed[key] != sources[key]} == {
        key for key in sources if not key.startswith('none|') and key.endswith('|computed')}
    assert all(digest != COMPOSITIONS[name] for name, digest in matrix.composition_digests(tmp_path / 'c2').items())


def test_a_snapshot_that_leaks_node_sources_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    """Sources and per-action audits stay in the archive: a semantic snapshot showing the raw tree is caught."""
    def leaking(runtime, packet, **options):
        value = provider.model_context(runtime, packet, **options)
        tree = (options.get('fetched') or {}).get('semantic')
        return {**value, 'TaskTree': [copy.deepcopy(list(tree['nodes'].values()))]} if tree else value  # one row, raw
    assert summary(matrix.projection_digests(tmp_path / 'projections', semantic_snapshot=leaking))[2] != PROJECTIONS[2]
    _answering(monkeypatch, snapshot=leaking)
    assert summary(matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]


def test_an_evidence_slot_that_drops_a_reference_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    """The slot offers every supplied reference: one that drops the scene frame is caught in the projections, the controller
    and the compositions (the tree refuses nothing here, but the bodies and the sources show it)."""
    def narrow(runtime, packet, *, fetched=None):
        slot = provider.evidence_slot(runtime, packet, fetched=fetched)
        return {**slot, 'available_refs': [ref for ref in slot['available_refs'] if ref != slot['scene_frame_id']]}
    assert summary(matrix.projection_digests(tmp_path / 'projections', observation_evidence=narrow))[2] != PROJECTIONS[2]
    _answering(monkeypatch, evidence=narrow)
    assert summary(matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]
    found = matrix.composition_digests(tmp_path / 'compositions')
    assert all(found[name] != COMPOSITIONS[name] for name in COMPOSITIONS)


# --- G5: an ambiguous or incomplete set of views is refused before start

def view_row(monkeypatch, row_id, names, answer, *, enabled=True):
    """Another view Provider: a module listening on context/views, appended to BUILTIN."""
    module = ModuleType(f'oeh_test_{row_id.replace(".", "_")}')
    module.enabled = lambda cfg: enabled
    module.validate_config = lambda cfg: None
    module.VIEWS = names
    module.views = lambda runtime: answer
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest(row_id, module.__name__, package='', validate='validate_config', phase='backend',
                   on={views.EVENT: 'views'})
    monkeypatch.setattr(registry, 'BUILTIN', registry.BUILTIN + (row,))
    return module


def probe_snapshot(runtime, packet, **options):
    return {'probe': 'plan', 'instruction': packet.get('instruction')}


def probe_evidence(runtime, packet, *, fetched=None):
    return {'provided_at': 7.0, 'available_refs': ['probe-ref'], 'owner_node_id': 'probe-node', 'observation_time_s': 7.0,
            'reference_times_s': {'probe-ref': 7.0}}


@pytest.mark.parametrize('name,projection', [(SNAPSHOT, probe_snapshot), (EVIDENCE, probe_evidence)])
def test_two_providers_of_a_view_are_refused(review_cfg, monkeypatch, tmp_path, name, projection):
    view_row(monkeypatch, 'context.views.probe', (name,), ((name, projection),))
    message = (rf"^context\.views: view {name} is claimed by 2 active providers "
               r"\['context\.views\.semantic_memory', 'context\.views\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    assert re.search(message[1:], prepare(copy.deepcopy(SEMMEM), tmp_path)['error'][1])
    with pytest.raises(ValueError, match=message):
        provenance(copy.deepcopy(SEMMEM))


def test_the_views_without_an_active_provider_are_refused(review_cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    message = r"^context\.views: no active provider provides the required views \['semantic-snapshot', 'observation-evidence'\]"
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # its validator runs, active or not
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id != ROW_ID))
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # without the row, the other view rows' validators refuse it
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if views.EVENT not in row.on))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no view row registered: nothing validates it ...
    every = [view.name for view in views.VIEWS if view.required]
    assert SNAPSHOT in every and EVIDENCE in every
    with pytest.raises(ValueError, match=re.escape(f'required views {every}')):
        provenance(copy.deepcopy(SEMMEM))  # ... and both Consumers refuse
    assert f'required views {every}' in prepare(copy.deepcopy(SEMMEM), tmp_path)['error'][1]


def test_another_provider_of_the_views_replaces_them_through_the_host(review_cfg, monkeypatch, tmp_path):
    """With this row off and another row answering both views, the composition is accepted and both Consumers use the other
    projections: nothing reaches the module but through the host."""
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    view_row(monkeypatch, 'context.views.probe', (SNAPSHOT, EVIDENCE),
             ((SNAPSHOT, probe_snapshot), (EVIDENCE, probe_evidence)))
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert views.view(plugins.HOST, stub(cfg), SNAPSHOT) is probe_snapshot
    value = prepare(copy.deepcopy(SEMMEM), tmp_path)
    assert value['evidence'] == probe_evidence(None, None)
    shown = [json.loads(text)['semantic_context'] for kind, text, _ in value['texts'] if '"semantic_context"' in text]
    assert shown == [{'probe': 'plan', 'instruction': 'sort the blocks'}]
    result = provenance(copy.deepcopy(SEMMEM))
    assert (result['evidence_time'], result['available_evidence_refs'], result['evidence_owner']) == (
        7.0, ['probe-ref'], 'probe-node')


# --- G4: the Consumers reach the views through the definition only

@pytest.mark.parametrize('path', ['context/context_controller.py', 'memory/task_tree_runtime.py'])
def test_the_consumers_import_the_definition_and_not_the_provider(path):
    imports = _imports(PACKAGE / path, 'oeh_policy.' + path[:-3].replace('/', '.'))
    assert 'oeh_policy.context.views_service' in imports
    assert not {name for name in imports if name in PROVIDER_NAMES or name.rsplit('.', 1)[0] in PROVIDER_NAMES}


def test_importers_of_the_provider_module_are_the_listed_ones():
    """Nothing in the package imports the Provider module but its two compatibility aliases (no frozen file imports it)."""
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        if name != 'oeh_policy.context.semmem_context' and _imports(path, name) & PROVIDER_NAMES:
            importers.append(rel)
    assert importers == ['memory/semmem_context.py', 'semmem_context.py']


def test_the_provider_imports_definitions_and_nothing_of_perception():
    """The views read only what packet and fetched carry: no perception import and no Memory read (no memory.spatial, no
    stmem); the tree projection is memory's pure function over the detached snapshot (memory.facade.semantic_context), the
    leaf residence context's (leaf_dwell)."""
    found = {name for name in _imports(PACKAGE / 'context' / 'semmem_context.py', 'oeh_policy.context.semmem_context')
             if name.startswith('oeh_policy')}
    assert found == {'oeh_policy', 'oeh_policy.plugins', 'oeh_policy.contracts', 'oeh_policy.contracts.plain',
                     'oeh_policy.memory.task_tree', 'oeh_policy.memory.task_tree.policy_name',
                     'oeh_policy.memory.facade', 'oeh_policy.memory.facade.semantic_context',
                     'oeh_policy.context.leaf_dwell', 'oeh_policy.context.leaf_dwell.model_view',
                     'oeh_policy.context.views_service', 'oeh_policy.context.views_service.ROW_PREFIX',
                     'oeh_policy.context.views_service.check'}


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert ROW_ID in activation.registrations()['plugins']
    assert activation.registrations()['listeners'][views.EVENT][:4] == [
        'context.views.scene_metadata', 'context.views.spatial_memory', 'context.views.scene_images', ROW_ID]
    runtime = stub(cfg)
    answers = activation.collect(views.EVENT, runtime)
    assert answers == plugins.collect(cfg, views.EVENT, runtime) and provider.views(runtime) in answers
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.collect(views.EVENT, runtime)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'context' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID, 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
