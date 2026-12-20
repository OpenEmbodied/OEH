"""Plugin `context.views.scene_metadata` (L6, F8): the model views of context are one collect event (`context/views`) of the
new Service Definition `context.views` (oeh_policy.context.views_service), whose view table names each view and its signature.
The scene metadata projections (oeh_policy.context.context_views, unchanged) are its first Provider. The Consumer,
context_controller.BaseContextController, asks the host for the `scene-frame` view (model_view) instead of importing the
module. Gates G1 (local), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md.

The pinned digests were computed on the trunk 1aac2f7a1, where the controller imported context_views directly: views_matrix.py
runs the same projections, controller packets and frozen compositions on either tree."""
import copy
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import oeh_policy
import views_matrix
from oeh_policy import plugins
from oeh_policy.context import context_controller
from oeh_policy.context import context_views as provider
from oeh_policy.context import views_service as views
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_transport_registry import _imports

ROW_ID = 'context.views.scene_metadata'
ROW = {'id': ROW_ID}
PACKAGE = Path(oeh_policy.__file__).parent

# views_matrix on the trunk before F8 (1aac2f7a1, again on ad046ffaf): (cases, distinct digests, aggregate)
PROJECTIONS = (120, 64, '5ddf6c92ef6822fe078ce95658588cba18cd35ed074262ba1525d5443e849470')
CONTROLLER = (48, 16, '506214c42ea0fae045ac4414594ba44293acc6be7245661709e977f7ee95b517')
# The request bodies with each PNG as its pixels (views_matrix.body_text); with the encoded PNG bytes as well, the trunk and
# F8 trees gave the same digests under one Pillow (12.3.0, zlib-ng 2.3.3).
COMPOSITIONS = {
    'k4-three': '448e20976e9b17d5b6e9cd87ba2edca605d8ee27631817842ea0813556f129cb',
    'k4-one': 'ad576c12d52da3efbc30c01f1a0d3e41666cb5a5e6f860a78fa0d5cb6d014a8e',
    'k1-three': 'e6f7a9d6497201c2313ed427832ea5b05eda5abeaf57fd760f59ee4aaa6ebee5',
    'codex-three': 'a0bc65fb350adb6b1254609919db51ec37b3bcfb867479e7ae92418192f715fd',
}


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg):
    return SimpleNamespace(cfg=cfg)


def summary(found):
    return len(found), len(set(found.values())), views_matrix.aggregate(found)


# --- the row, the definition and the Provider

def test_the_row_is_appended_and_provides_the_service():
    row = plugins.HOST.manifest(ROW_ID)
    assert row.provide == (views.SERVICE,) and row.kind == 'method' and row.inject == ()
    assert row.module == 'context.context_views' and row.package is None and row.on == {views.EVENT: 'views'}
    assert row.config_schema == registry.NO_CONFIG and row.phase == 'backend' and row.validate == 'validate_config'
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index(ROW_ID) > ids.index('tool.schema.review_rescue_cell')  # append-only
    assert plugins.EVENTS[views.EVENT] == plugins.COLLECT
    assert views.listeners(plugins.HOST)[0] == row  # the first view Provider; later view rows listen without the key (F9)
    assert views.check_provider(plugins.HOST.module(row), row) is provider
    assert [p.id for p in plugins.providers(views.SERVICE)] == [ROW_ID]
    assert provider.ROW == ROW_ID and provider.NAME == 'scene_metadata'


def test_the_provider_answers_every_view_of_the_table_with_its_own_functions():
    assert views.VIEW_NAMES[:2] == provider.VIEWS == ('scene-frame', 'frames-query')  # a later view row adds its own (F9)
    assert [(view.signature, view.required) for view in views.VIEWS[:2]] == [('(frame) -> dict', True), ('(result) -> dict', True)]
    assert provider.views(stub({})) == (('scene-frame', provider.scene_frame_model_view),
                                        ('frames-query', provider.frames_query_model_view))
    # the root alias is the same module object, so the Provider is one implementation
    from oeh_policy import context_views as alias
    assert alias is provider


@pytest.mark.parametrize('cfg', [{}, {'mode': 'fast'}, {'review': None}, None])
def test_the_provider_is_active_for_every_configuration(cfg):
    assert provider.enabled(cfg) is True


def test_the_definition_imports_nothing_of_the_package():
    found = _imports(PACKAGE / 'context' / 'views_service.py', 'oeh_policy.context.views_service')
    assert not {name for name in found if name.startswith('oeh_policy')}


# --- G1: no row, no change; the row lowers to no key (G3: freeze, reload)

def test_without_the_row_the_configuration_is_what_contracts_made_it(review_cfg):
    before = json.dumps(review_cfg, sort_keys=True)
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert json.dumps(review_cfg, sort_keys=True) == before and 'plugins' not in cfg
    assert plugins.active(cfg, ROW_ID) and plugins.service(cfg, views.SERVICE) is provider
    plugins.check(cfg)
    assert views.check(plugins.HOST, cfg)[0] == plugins.HOST.manifest(ROW_ID)
    assert views.view(plugins.HOST, stub(cfg), 'scene-frame') is provider.scene_frame_model_view


def test_the_row_lowers_to_no_key_and_survives_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    for cfg in (rowed, again):
        assert views.view(plugins.HOST, stub(cfg), 'scene-frame') is provider.scene_frame_model_view
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert disabled['plugins']['composed'] == []
    assert views.view(plugins.HOST, stub(disabled), 'frames-query') is provider.frames_query_model_view


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
def test_a_row_config_outside_the_schema_is_refused(review_cfg, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {ROW_ID}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'config': config_value}]}})


def test_an_unknown_view_row_is_refused(review_cfg):
    with pytest.raises(ValueError, match=r'unknown plugin context\.views\.nope'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{'id': 'context.views.nope'}]}})


# --- G6: the model-visible bytes, trunk against this tree

def test_the_projections_are_the_trunks_byte_for_byte():
    assert summary(views_matrix.projection_digests()) == PROJECTIONS
    resolved = views.resolve(plugins.HOST, {}, plugins.collect({}, views.EVENT, stub({})))
    assert summary(views_matrix.projection_digests(resolved['scene-frame'], resolved['frames-query'])) == PROJECTIONS


def test_the_controllers_packets_are_the_trunks_byte_for_byte(tmp_path):
    """The Consumer's observation and full-recovery packets over every image set, in both modes that run stmem."""
    assert summary(views_matrix.controller_digests(tmp_path)) == CONTROLLER


def test_frozen_compositions_send_the_trunks_request_bodies(tmp_path):
    """G6 on real compositions: review-stmem configurations validated, frozen and reloaded through the host; the review
    teacher's whole request bodies (observation, call, full recovery, recovery with the images gone) with real scene images."""
    assert views_matrix.composition_digests(tmp_path / 'plain') == COMPOSITIONS
    assert views_matrix.composition_digests(tmp_path / 'rowed', rows=[ROW]) == COMPOSITIONS


def test_the_composition_digests_hold_for_any_png_encoder(monkeypatch, tmp_path):
    """The pinned composition digests read each scene image's pixels, not Pillow's PNG bytes (views_matrix.body_text): with
    every PNG compressed another way the encoded bytes change and the digests do not, so nothing else in a body depends on
    them. (CI's Pillow and a Mac's encode the same 4x4 image differently.)"""
    from PIL import Image
    default = views_matrix.composition_digests(tmp_path / 'default', encoded_png=True)
    save = Image.Image.save

    def recompressed(self, fp, format=None, **params):
        if (format or '').upper() == 'PNG':
            params['compress_level'] = 1
        return save(self, fp, format, **params)

    monkeypatch.setattr(Image.Image, 'save', recompressed)
    other = views_matrix.composition_digests(tmp_path / 'level-1-encoded', encoded_png=True)
    assert all(other[name] != default[name] for name in default)
    assert views_matrix.composition_digests(tmp_path / 'level-1') == COMPOSITIONS


def test_the_compositions_carry_the_view_in_every_body(tmp_path):
    """The digests above are not vacuous: every view the Consumer adds is in the bodies, the last with its missing images."""
    import asyncio
    cfg = views_matrix.composition(tmp_path / 'config')
    bodies = asyncio.run(views_matrix._bodies(tmp_path / 'run', cfg, 3))
    assert len(bodies) == 3 and all('stmem_scene_frame' in json.dumps(body) for body in bodies)
    texts = [json.loads(part['text']) for item in bodies[-1]['input'] for part in item.get('content', item.get('output', []))
             if isinstance(part, dict) and part.get('type') == 'input_text' and part['text'].startswith('{')]
    frames = [text['stmem_scene_frame'] for text in texts if 'stmem_scene_frame' in text]
    # the observation (add_observation), then two full recoveries (prepare_turn): the second after the image files went
    assert [(len(frame['images']), len(frame.get('missing_images', []))) for frame in frames] == [(3, 0), (3, 0), (0, 3)]
    frame = frames[-1]
    assert 'sha256' not in json.dumps(frame) and 'artifact' not in json.dumps(frame)


# Deliberate regressions: each turns the trunk digests above red.

def _answering(monkeypatch, scene_frame):
    monkeypatch.setattr(provider, 'views', lambda runtime: (('scene-frame', scene_frame),
                                                            ('frames-query', provider.frames_query_model_view)))


def test_the_controller_shows_what_the_host_answers(monkeypatch, tmp_path):
    """The Consumer resolves the view through the host: another answer on context/views changes its packets."""
    _answering(monkeypatch, lambda frame: {**provider.scene_frame_model_view(frame), 'probe': True})
    assert summary(views_matrix.controller_digests(tmp_path))[2] != CONTROLLER[2]


def test_a_view_that_leaks_a_private_field_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    monkeypatch.setattr(provider, 'IMAGE_FIELDS', provider.IMAGE_FIELDS + ('sha256',))
    assert summary(views_matrix.projection_digests())[2] != PROJECTIONS[2]
    assert summary(views_matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]
    assert views_matrix.composition_digests(tmp_path / 'compositions')['k4-three'] != COMPOSITIONS['k4-three']


def test_swapped_views_turn_the_trunk_digests_red(monkeypatch, tmp_path):
    _answering(monkeypatch, provider.frames_query_model_view)
    assert summary(views_matrix.controller_digests(tmp_path))[2] != CONTROLLER[2]


# --- G5: an ambiguous or incomplete set of views is refused before start

def view_row(monkeypatch, row_id, names, answer, *, provide=(), enabled=True, extra=None, position=None):
    """A view Provider of the kind a later F PR adds: a module listening on context/views, registered in BUILTIN."""
    module = ModuleType(f'oeh_test_{row_id.replace(".", "_")}')
    module.enabled = lambda cfg: enabled
    module.validate_config = lambda cfg: None
    if names is not None:
        module.VIEWS = names
    module.views = lambda runtime: answer
    for name, value in (extra or {}).items():
        setattr(module, name, value)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    row = Manifest(row_id, module.__name__, package='', provide=provide, validate='validate_config', phase='backend',
                   on={views.EVENT: 'views'})
    rows = list(registry.BUILTIN)
    rows.insert(len(rows) if position is None else position, row)
    monkeypatch.setattr(registry, 'BUILTIN', tuple(rows))
    return module


def optional_view(monkeypatch, name):
    table = views.VIEWS + (views.View(name, '(value) -> dict', False),)
    monkeypatch.setattr(views, 'VIEWS', table)
    monkeypatch.setattr(views, 'VIEW_NAMES', tuple(view.name for view in table))


def probe(value):
    return {'probe': value}


@pytest.mark.parametrize('position', [0, None])  # first in the registry, or last
def test_a_second_provider_resolves_the_same_whatever_its_registry_place(review_cfg, monkeypatch, position):
    optional_view(monkeypatch, 'probe')
    view_row(monkeypatch, 'context.views.probe', ('probe',), (('probe', probe),), position=position)
    cfg = validate_config(copy.deepcopy(review_cfg))  # a composition with an optional view of its own: accepted
    found = views.resolve(plugins.HOST, cfg, plugins.collect(cfg, views.EVENT, stub(cfg)))
    assert {name: found[name] for name in ('scene-frame', 'frames-query', 'probe')} == {
        'scene-frame': provider.scene_frame_model_view, 'frames-query': provider.frames_query_model_view, 'probe': probe}
    assert set(found) == set(views.VIEW_NAMES)
    assert views.view(plugins.HOST, stub(cfg), 'probe') is probe


def test_an_optional_view_without_a_provider_is_a_lookup_error(review_cfg, monkeypatch):
    optional_view(monkeypatch, 'probe')
    cfg = validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(LookupError, match=r'no active provider provides the view probe'):
        views.view(plugins.HOST, stub(cfg), 'probe')


def test_two_providers_of_one_view_are_refused(review_cfg, monkeypatch):
    view_row(monkeypatch, 'context.views.probe', ('scene-frame',), (('scene-frame', probe),))
    message = (r"^context\.views: view scene-frame is claimed by 2 active providers "
               r"\['context\.views\.scene_metadata', 'context\.views\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=message):
        context_controller.BaseContextController(stub({'mode': 'review-stmem', 'review': {'teacher': {}}})).model_view(
            'scene-frame')


def test_a_required_view_without_an_active_provider_is_refused(review_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    message = r"^context\.views: no active provider provides the required views \['scene-frame', 'frames-query'"
    with pytest.raises(ValueError, match=message + r"\]"):
        validate_config(copy.deepcopy(review_cfg))  # its validator runs, active or not
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if views.EVENT not in row.on))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no view row registered: nothing validates it ...
    with pytest.raises(ValueError, match=message):
        context_controller.BaseContextController(stub(cfg)).model_view('scene-frame')  # ... and the Consumer refuses


def test_a_partial_replacement_that_leaves_a_view_out_is_refused(review_cfg, monkeypatch):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    view_row(monkeypatch, 'context.views.partial', ('scene-frame',), (('scene-frame', probe),), provide=(views.SERVICE,))
    with pytest.raises(ValueError, match=r"required views \['frames-query'\]"):
        validate_config(copy.deepcopy(review_cfg))


@pytest.mark.parametrize('names,extra,message', [
    (('nope',), None, r"declares views \['nope'\] that context\.views does not define"),
    (None, None, r"listens on context/views but .* does not provide context\.views: missing \['VIEWS'\]"),
    ((), None, r"VIEWS is a non-empty tuple of view names"),
    (['probe'], None, r"VIEWS is a non-empty tuple of view names"),
    (('probe', 'probe'), None, r"declares a view twice"),
    (('probe',), {'VIEW': type('View', (), {})}, r"exports both a view class \(VIEW\) and the function form"),
])
def test_a_listener_that_is_no_view_provider_is_refused(review_cfg, monkeypatch, names, extra, message):
    optional_view(monkeypatch, 'probe')
    view_row(monkeypatch, 'context.views.probe', names, (), extra=extra)
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))


@pytest.mark.parametrize('answer,message', [
    ((90, probe), r"answers \(view, projection\) pairs, not 90"),
    ('probe', r"answers a sequence of \(view, projection\) pairs, not str"),
    ((('scene-frame', probe),), r"answered view 'scene-frame', which it does not declare"),
    ((('probe', 'not callable'),), r"the projection of view probe is callable, not str"),
    ((('probe', probe), ('probe', probe)), r"view probe answered twice"),
    ((), r"declares views \['probe'\] but did not answer them"),
])
def test_an_answer_outside_the_contract_is_refused_at_resolve(review_cfg, monkeypatch, answer, message):
    optional_view(monkeypatch, 'probe')
    view_row(monkeypatch, 'context.views.probe', ('probe',), answer)
    cfg = validate_config(copy.deepcopy(review_cfg))  # the declarations are fine
    with pytest.raises(ValueError, match=message):
        views.view(plugins.HOST, stub(cfg), 'scene-frame')


def test_the_answers_must_match_the_active_providers_and_a_view_must_be_defined(review_cfg):
    cfg = validate_config(copy.deepcopy(review_cfg))
    rows = len(views.active(plugins.HOST, cfg))
    with pytest.raises(ValueError, match=rf"{rows + 1} answers for {rows} active view providers"):
        views.resolve(plugins.HOST, cfg, [()] * (rows + 1))
    with pytest.raises(ValueError, match=r"context\.views defines no view 'nope'"):
        views.view(plugins.HOST, stub(cfg), 'nope')


# --- G4: the Consumer reaches the view through the definition only

def test_the_consumer_imports_the_definition_and_not_the_provider():
    imports = _imports(PACKAGE / 'context' / 'context_controller.py', 'oeh_policy.context.context_controller')
    assert 'oeh_policy.context.views_service' in imports
    assert not {name for name in imports if name.startswith('oeh_policy.context.context_views')}
    assert not {name for name in imports if name == 'oeh_policy.context_views' or name.startswith('oeh_policy.context_views.')}


def test_importers_of_the_provider_module_are_the_listed_ones():
    """Nothing in the package imports the Provider module but these: the root alias (a compatibility name), and the runtime's
    stmem wiring (package root, lane G), whose memory_query replies still call frames_query_model_view directly."""
    targets = {'oeh_policy.context.context_views', 'oeh_policy.context_views'}
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        if name != 'oeh_policy.context.context_views' and _imports(path, name) & targets:
            importers.append(rel)
    assert importers == ['context_views.py', 'stmem_runtime.py']


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert activation.service(views.SERVICE) is provider
    assert activation.registrations()['listeners'][views.EVENT][0] == ROW_ID  # then the later view rows (F9)
    runtime = stub(cfg)
    answers = activation.collect(views.EVENT, runtime)
    assert answers == plugins.collect(cfg, views.EVENT, runtime) and answers[0] == provider.views(runtime)
    activation.dispose()
    assert activation.registrations() == {'plugins': [], 'services': {}, 'listeners': {}, 'effects': {}, 'held': []}
    assert plugins.HOST.activations() == () and plugins.HOST.plugins() == before
    with pytest.raises(RuntimeError):
        activation.service(views.SERVICE)


# --- G8

def test_the_readme_carries_the_contract_sections():
    text = (PACKAGE / 'context' / 'README.md').read_text(encoding='utf-8')
    section = text.split('## ' + ROW_ID, 1)[1].split('\n## ', 1)[0]
    for heading in ('### Purpose', '### Configuration', '### Extension points', '### Model Experience',
                    '#### What the model sees', '#### Token effect', '#### Cache effect', '### Known Limitations and Deferred Work'):
        assert heading in section, heading
