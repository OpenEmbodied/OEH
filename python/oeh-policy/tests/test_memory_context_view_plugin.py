"""Plugin `context.views.spatial_memory` (L6, F9): the bounded spatial memory snapshot (oeh_policy.context.memory_context,
spatial_context unchanged) is the view `spatial-snapshot` of the Service Definition `context.views`
(oeh_policy.context.views_service), its second Provider. The Consumer, context_controller.BaseContextController's
add_legacy_query_reply, asks the host for the view (model_view) instead of importing the module. Gates G1 (local), G3, G4, G5,
G6, G7, G8 of docs/plugin-gates.md.

The pinned digests were computed on the trunk dd54d703a, where the controller imported memory_context directly:
memory_view_matrix.py runs the same projections, controller replies and frozen compositions on either tree."""
import asyncio
import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import memory_view_matrix as matrix
import oeh_policy
from oeh_policy import plugins
from oeh_policy.context import context_controller
from oeh_policy.context import memory_context as provider
from oeh_policy.context import views_service as views
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_transport_registry import _imports

ROW_ID = 'context.views.spatial_memory'
ROW = {'id': ROW_ID}
VIEW = 'spatial-snapshot'
PACKAGE = Path(oeh_policy.__file__).parent
PROVIDER_NAMES = {'oeh_policy.context.memory_context', 'oeh_policy.memory_context', 'oeh_policy.memory.memory_context'}

# memory_view_matrix on the trunk before F9 (dd54d703a): (cases, distinct digests, aggregate)
PROJECTIONS = (60, 28, 'c183f19931907accd65291e0762ffbab9628f5b473ffae0be38948d83859c079')
CONTROLLER = (32, 19, '46f8df932d39caa30cff74186f91a3314f5a95c59cabb1ca9fac447e7d343da6')
# The prompt, the tool, every request body and the review packet (memory_view_matrix.composition_digests).
COMPOSITIONS = {
    'bound-12': 'af1e42f4553bf8b8bec4584a5b14711c6c1ebf9cc40d912b6f32e6b63ebd456f',
    'bound-2-tight': '0ed78ea20023b1a87eea86a9c1a6c4f38fa214979ea589d5c751a54a5769c6c3',
    'bound-3-codex': '5e5a4fc57dcf7dacf41e4b86df8dc7902210bf588634e46a0c34de787854e835',
    'unbounded': 'e0fa8f01cebc02b42c4e9228bbb1a69894d22766d322fdfebb6eb00acfd5c661',
}
PROJECTION = {'max_query_calls': 4, 'context_max_entities': 3, 'context_max_chars': 3000}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg):
    return SimpleNamespace(cfg=cfg)


def summary(found):
    return len(found), len(set(found.values())), matrix.aggregate(found)


def reply(cfg, projection=PROJECTION, root=None):
    """One legacy memory_query reply through the Consumer: the conversation's texts and the review packet afterwards."""
    controller = matrix._controller(root or Path('/nonexistent-f9'), cfg)
    brain = SimpleNamespace(conversation=matrix._Conversation(), cfg={})
    result = matrix.RESULTS['snapshot']()
    packet = {'request_id': 'r', 'spatial_context': result['spatial_context']}
    controller.add_legacy_query_reply(brain, packet, result, [], projection)
    return brain.conversation.texts, packet


# --- the row, the definition's view and the Provider

def test_the_row_is_appended_once_after_the_first_view_row_and_listens_without_the_key():
    row = plugins.HOST.manifest(ROW_ID)
    assert (row.module, row.kind, row.provide, row.inject, row.enabled, row.validate, row.phase, row.on) == (
        'context.memory_context', 'method', (), (), 'enabled', 'validate_config', 'backend', {views.EVENT: 'views'})
    assert row.package is None and row.config_schema == registry.NO_CONFIG
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index('context.views.scene_metadata') < ids.index(ROW_ID)  # append-only
    assert row in views.listeners(plugins.HOST)
    assert views.check_provider(plugins.HOST.module(row), row) is provider
    # the first view row holds the key; a later view row declares its views on the event (R3.2, open question 14)
    assert [p.id for p in plugins.providers(views.SERVICE)] == ['context.views.scene_metadata']
    assert provider.ROW == ROW_ID and provider.NAME == 'spatial_memory'


def test_the_view_is_in_the_table_and_answered_by_the_unchanged_function():
    found = {view.name: view for view in views.VIEWS}
    assert found[VIEW] == views.View(VIEW, '(snapshot, *, max_entities=12, max_chars=24000, entity_ids=()) -> dict', True)
    assert provider.VIEWS == (VIEW,)
    assert provider.views(stub({})) == ((VIEW, provider.spatial_context),)
    # the two compatibility aliases are this module object, so the Provider is one implementation
    from oeh_policy import memory_context as root_alias
    from oeh_policy.memory import memory_context as memory_alias
    assert root_alias is provider and memory_alias is provider


@pytest.mark.parametrize('cfg', [{}, {'mode': 'fast'}, {'stmem': None}, None])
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
    assert views.view(plugins.HOST, stub(cfg), VIEW) is provider.spatial_context
    assert context_controller.BaseContextController(stub(cfg)).model_view(VIEW) is provider.spatial_context


def test_the_row_lowers_to_no_key_and_survives_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    for cfg in (rowed, again):
        assert views.view(plugins.HOST, stub(cfg), VIEW) is provider.spatial_context
    # turning the row off records nothing and changes nothing: the switch is not a flat key (as the scene metadata row)
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert disabled['plugins']['composed'] == []
    assert views.view(plugins.HOST, stub(disabled), VIEW) is provider.spatial_context


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
def test_a_row_config_outside_the_schema_is_refused(review_cfg, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {ROW_ID}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'config': config_value}]}})


# --- G6: the model-visible bytes, trunk against this tree

def test_the_projection_is_the_trunks_byte_for_byte():
    assert summary(matrix.projection_digests()) == PROJECTIONS
    resolved = views.resolve(plugins.HOST, {}, plugins.collect({}, views.EVENT, stub({})))
    assert summary(matrix.projection_digests(resolved[VIEW])) == PROJECTIONS


def test_the_controllers_replies_are_the_trunks_byte_for_byte(tmp_path):
    """The Consumer's memory_query replies, projection off and under three bounds: texts, review packet, result."""
    assert summary(matrix.controller_digests(tmp_path)) == CONTROLLER


def test_frozen_compositions_send_the_trunks_prompt_bodies_and_packet(tmp_path):
    """G6 on real compositions: review-stmem configurations validated, frozen and reloaded through the host; the review
    teacher's prompt, tool, whole request bodies (two memory_query answers) and the review packet afterwards."""
    assert matrix.composition_digests(tmp_path / 'plain') == COMPOSITIONS
    assert matrix.composition_digests(tmp_path / 'rowed', rows=[ROW]) == COMPOSITIONS


@pytest.mark.parametrize('name,count', [('bound-12', 12), ('bound-2-tight', 2), ('bound-3-codex', 3), ('unbounded', None)])
def test_the_compositions_carry_the_view_in_the_packet(tmp_path, name, count):
    """The digests above are not vacuous: the review packet holds the view's bounded snapshot when a bound is set (the raw
    one when not), and both query replies reach the model."""
    cfg = matrix.composition(tmp_path / 'config', **matrix.COMPOSITIONS[name])
    value = asyncio.run(matrix._run(tmp_path / 'run', cfg))
    snapshot = value['packet']['spatial_context']
    assert len(value['bodies']) == 3
    assert sum(json.dumps(body).count('memory_result') for body in value['bodies'][1:]) >= 2
    if count is None:
        assert len(snapshot['entities']) == 30 and 'schema' not in snapshot
        return
    assert snapshot['schema'] == 'oeh.stmem.compact.v1' and len(snapshot['entities']) == count
    assert snapshot['total_entities'] == 30 and snapshot['omitted_entities'] == 30 - count
    assert 'geometry_provenance' not in json.dumps(snapshot) and 'truth_pose' not in json.dumps(snapshot)


def test_without_a_projection_the_view_is_not_resolved(monkeypatch):
    """As the import was, the resolution is inside the projection branch: an unbounded reply never asks the host."""
    def refuse(self, name):
        raise AssertionError(f'resolved {name}')
    monkeypatch.setattr(context_controller.ContextRecords, 'model_view', refuse)
    texts, packet = reply({'mode': 'review-stmem'}, projection=None)
    assert len(packet['spatial_context']['entities']) == 30 and 'spatial_context' in json.loads(texts[0][1])


# Deliberate regressions: each turns the trunk digests above red.

def _answering(monkeypatch, projection):
    monkeypatch.setattr(provider, 'views', lambda runtime: ((VIEW, projection),))


def test_the_controller_shows_what_the_host_answers(monkeypatch, tmp_path):
    """The Consumer resolves the view through the host: another answer on context/views changes its replies and packets."""
    _answering(monkeypatch, lambda snapshot, **bounds: {**provider.spatial_context(snapshot, **bounds), 'probe': True})
    assert summary(matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]
    found = matrix.composition_digests(tmp_path / 'compositions')
    assert {name for name in found if found[name] != COMPOSITIONS[name]} == {'bound-12', 'bound-2-tight', 'bound-3-codex'}


def test_a_view_that_leaks_private_fields_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    def leaking(snapshot, **bounds):
        value = provider.spatial_context(snapshot, **bounds)
        return {**value, 'entities': copy.deepcopy(snapshot.get('entities', [])[:len(value['entities'])])}
    assert summary(matrix.projection_digests(leaking))[2] != PROJECTIONS[2]
    _answering(monkeypatch, leaking)
    assert summary(matrix.controller_digests(tmp_path))[2] != CONTROLLER[2]


def test_a_view_that_ignores_the_bounds_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    def unbounded(snapshot, **bounds):
        return provider.spatial_context(snapshot)
    assert summary(matrix.projection_digests(unbounded))[2] != PROJECTIONS[2]
    _answering(monkeypatch, unbounded)
    assert summary(matrix.controller_digests(tmp_path))[2] != CONTROLLER[2]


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


def probe(snapshot, **bounds):
    return {'probe': len(snapshot.get('entities', []))}


def test_two_providers_of_the_view_are_refused(review_cfg, monkeypatch):
    view_row(monkeypatch, 'context.views.probe', (VIEW,), ((VIEW, probe),))
    message = (r"^context\.views: view spatial-snapshot is claimed by 2 active providers "
               r"\['context\.views\.spatial_memory', 'context\.views\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=message):
        reply({'mode': 'review-stmem', 'review': {'teacher': {}}})


def test_the_view_without_an_active_provider_is_refused(review_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    message = r"^context\.views: no active provider provides the required views \['spatial-snapshot'\]"
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # its validator runs, active or not
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id != ROW_ID))
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # without the row, the scene metadata row's validator refuses it
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if views.EVENT not in row.on))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no view row registered: nothing validates it ...
    every = (r"required views \['scene-frame', 'frames-query', 'spatial-snapshot', 'frame-manifest', 'semantic-snapshot', "
             r"'observation-evidence'\]")  # F8, F9, F10, F11
    with pytest.raises(ValueError, match=every):
        reply(cfg)  # ... and the Consumer refuses


def test_another_provider_of_the_view_replaces_it_through_the_host(review_cfg, monkeypatch):
    """With this row off and another row answering the view, the composition is accepted and the Consumer shows the other
    projection: nothing reaches the module but through the host."""
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    view_row(monkeypatch, 'context.views.probe', (VIEW,), ((VIEW, probe),))
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert views.view(plugins.HOST, stub(cfg), VIEW) is probe
    texts, packet = reply(cfg)
    assert packet['spatial_context'] == {'probe': 30}


# --- G4: the Consumer reaches the view through the definition only

def test_the_consumer_imports_the_definition_and_not_the_provider():
    imports = _imports(PACKAGE / 'context' / 'context_controller.py', 'oeh_policy.context.context_controller')
    assert 'oeh_policy.context.views_service' in imports
    assert not {name for name in imports if name in PROVIDER_NAMES or name.rsplit('.', 1)[0] in PROVIDER_NAMES}


def test_importers_of_the_provider_module_are_the_listed_ones():
    """Nothing in the package imports the Provider module but these: the two compatibility aliases, and the runtime's review
    packet (runtime.py, frozen until lane G), which still projects every packet's spatial_context directly."""
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        if name != 'oeh_policy.context.memory_context' and _imports(path, name) & PROVIDER_NAMES:
            importers.append(rel)
    assert importers == ['memory/memory_context.py', 'memory_context.py', 'runtime.py']


def test_the_provider_imports_the_definition_and_nothing_of_perception():
    """Memory's projection reads no stmem geometry: no perception import (F7's rule for the context.views Providers)."""
    found = {name for name in _imports(PACKAGE / 'context' / 'memory_context.py', 'oeh_policy.context.memory_context')
             if name.startswith('oeh_policy')}
    assert found == {'oeh_policy', 'oeh_policy.plugins', 'oeh_policy.context.views_service',
                     'oeh_policy.context.views_service.ROW_PREFIX', 'oeh_policy.context.views_service.check'}


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert ROW_ID in activation.registrations()['plugins']
    assert activation.registrations()['listeners'][views.EVENT][:2] == ['context.views.scene_metadata', ROW_ID]  # then F10's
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
