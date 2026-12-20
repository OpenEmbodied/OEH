"""Plugin `context.views.scene_images` (L6, F10): the scene images materialized from Memory's frame manifest
(oeh_policy.context.scene_images, materialize_scene_frame unchanged) are the view `frame-manifest` of the Service Definition
`context.views` (oeh_policy.context.views_service), its third Provider. The Consumer, context_controller.BaseContextController's
_scene_images (behind add_observation, prepare_turn and the reset seeds), asks the host for the view (model_view) instead of
importing the module. Gates G1 (local), G3, G4, G5, G6, G7, G8 of docs/plugin-gates.md.

The pinned digests were computed on the trunk 59aaf0a90, where the controller imported scene_images directly:
scene_images_matrix.py runs the same materializations, controller deliveries and frozen compositions on either tree. Every
image is compared by its decoded pixels, never by Pillow's PNG bytes (scene_images_matrix's docstring)."""
import asyncio
import copy
import io
import json
import re
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import oeh_policy
import scene_images_matrix as matrix
from oeh_policy import plugins
from oeh_policy.context import context_controller
from oeh_policy.context import scene_images as provider
from oeh_policy.context import views_service as views
from oeh_policy.contracts import encoded, validate_config
from oeh_policy.plugins import registry
from oeh_plugins import Manifest
from test_review_mode import review_config
from test_transport_registry import _imports

ROW_ID = 'context.views.scene_images'
ROW = {'id': ROW_ID}
VIEW = 'frame-manifest'
PACKAGE = Path(oeh_policy.__file__).parent
PROVIDER_NAMES = {'oeh_policy.context.scene_images'}

# scene_images_matrix on the trunk before F10 (59aaf0a90): (cases, distinct digests, aggregate)
PROJECTIONS = (192, 57, '450c1e538180116d96f0a0aed97a18ca68848ac0b2653a5bf3dd894b3c123164')
CONTROLLER = (32, 25, 'c6062fd20110ec8ecdf1b142cf1b843ec15f2dedd28cd04c7a0a7a74efece5df')
# The prompt, the tool and every request body (scene_images_matrix.composition_digests).
COMPOSITIONS = {
    'k4-three': '56399d3fda0a7b0d58b6ddeeccca37b98c4d5f7c5acb3990be2f778eee241dce',
    'k2-two': '4dd05ed1e3803e16fcfcac8fd77a1b3020734ea2e89ffc4d94b7936f8ccff5d6',
    'k1-one': '9a24a9873862376aff0d300788a1e0122f0cb97414f3e67a13dc15de8c93c77b',
    'k3-modes': 'e51691a4409e0cee2ba277d4045c358b2ab5b7437458328d7a1204f080055b60',
    'codex-k4-three': 'ad009d85f8b39605c6d5b363669d8ff233f16aa169d07b2996902cf2c76f1063',
}
IMAGE = re.compile(r'data:image/png;([^"\\]+)')


@pytest.fixture
def review_cfg(config, tmp_path):
    return review_config(config, tmp_path, 'http://127.0.0.1:9/v1')


def stub(cfg):
    return SimpleNamespace(cfg=cfg)


def summary(found):
    return len(found), len(set(found.values())), matrix.aggregate(found)


def scene_images(cfg, root, manifest='three'):
    """The Consumer's _scene_images on one manifest of the matrix, its PNGs named (scene_images_matrix.Names)."""
    root = Path(root)
    names = matrix.Names(root / 'originals')
    controller, _ = matrix._controller(root / 'run', cfg, matrix.MANIFESTS[manifest](root / 'originals'))
    items, meta, missing = controller._scene_images(asyncio.run(controller.fetcher.fetch('r')))
    return [names.url(item['image_url']) for item in items], meta, missing


# --- the row, the definition's view and the Provider

def test_the_row_is_appended_once_after_the_earlier_view_rows_and_listens_without_the_key():
    row = plugins.HOST.manifest(ROW_ID)
    assert (row.module, row.kind, row.provide, row.inject, row.enabled, row.validate, row.phase, row.on) == (
        'context.scene_images', 'method', (), (), 'enabled', 'validate_config', 'backend', {views.EVENT: 'views'})
    assert row.package is None and row.config_schema == registry.NO_CONFIG
    ids = [m.id for m in registry.BUILTIN]
    assert ids.count(ROW_ID) == 1 and ids.index('context.views.spatial_memory') < ids.index(ROW_ID)  # append-only
    assert row in views.listeners(plugins.HOST)
    assert views.check_provider(plugins.HOST.module(row), row) is provider
    # the first view row holds the key; a later view row declares its views on the event (R3.2, open question 14)
    assert [p.id for p in plugins.providers(views.SERVICE)] == ['context.views.scene_metadata']
    assert provider.ROW == ROW_ID and provider.NAME == 'scene_images'


def test_the_view_is_in_the_table_and_answered_by_the_unchanged_function():
    found = {view.name: view for view in views.VIEWS}
    assert found[VIEW] == views.View(VIEW, '(manifest, *, output_directory, k=4, limit=3, max_bytes=8388608) -> dict', True)
    assert provider.VIEWS == (VIEW,)
    assert provider.views(stub({})) == ((VIEW, provider.materialize_scene_frame),)
    # the signature the table states is the function's
    import inspect
    assert str(inspect.signature(provider.materialize_scene_frame)) == found[VIEW].signature.split(' -> ')[0]
    # no compatibility alias: the module has one name
    assert not (PACKAGE / 'scene_images.py').exists() and not (PACKAGE / 'memory' / 'scene_images.py').exists()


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
    assert views.view(plugins.HOST, stub(cfg), VIEW) is provider.materialize_scene_frame
    assert context_controller.BaseContextController(stub(cfg)).model_view(VIEW) is provider.materialize_scene_frame


def test_the_row_lowers_to_no_key_and_survives_freeze_and_reload(review_cfg):
    plain = validate_config(copy.deepcopy(review_cfg))
    rowed = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    assert rowed['plugins'] == {'rows': [ROW], 'composed': [ROW_ID]}
    assert {k: v for k, v in rowed.items() if k != 'plugins'} == plain
    again = validate_config(json.loads(json.dumps(rowed)))  # G3
    assert encoded(again) == encoded(rowed)
    for cfg in (rowed, again):
        assert views.view(plugins.HOST, stub(cfg), VIEW) is provider.materialize_scene_frame
    # turning the row off records nothing and changes nothing: the switch is not a flat key (as the other view rows)
    disabled = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'disabled': True}]}})
    assert disabled['plugins']['composed'] == []
    assert views.view(plugins.HOST, stub(disabled), VIEW) is provider.materialize_scene_frame


@pytest.mark.parametrize('config_value', [{'x': 1}, [], 'x', 1])
def test_a_row_config_outside_the_schema_is_refused(review_cfg, config_value):
    with pytest.raises(ValueError, match=rf'^plugin {ROW_ID}: config'):
        validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [{**ROW, 'config': config_value}]}})


# --- G6: the model-visible bytes and pixels, trunk against this tree

def test_the_materializations_are_the_trunks(tmp_path):
    """The view over 12 manifests and 16 argument sets: the page, its image items' pixels and the archive, or the error."""
    assert summary(matrix.projection_digests(tmp_path / 'module')) == PROJECTIONS
    resolved = views.resolve(plugins.HOST, {}, plugins.collect({}, views.EVENT, stub({})))
    assert summary(matrix.projection_digests(tmp_path / 'host', resolved[VIEW])) == PROJECTIONS


def test_the_controllers_packets_and_images_are_the_trunks(tmp_path):
    """The Consumer under four configurations and eight manifests: _scene_images, and the packets and images of
    add_observation (with and without images) and of a full recovery."""
    assert summary(matrix.controller_digests(tmp_path)) == CONTROLLER


def test_frozen_compositions_send_the_trunks_prompt_and_bodies(tmp_path):
    """G6 on real compositions: review-stmem configurations validated, frozen and reloaded through the host; the review
    teacher's prompt, tool and whole request bodies, every image item by its pixels."""
    assert matrix.composition_digests(tmp_path / 'plain') == COMPOSITIONS
    assert matrix.composition_digests(tmp_path / 'rowed', rows=[ROW]) == COMPOSITIONS


def test_the_digests_hold_for_any_png_encoder(monkeypatch, tmp_path):
    """The pinned digests name each image by its pixels, not by Pillow's PNG bytes: with every PNG compressed another way
    the encoded bytes (and every hash of them) change and the digests do not. (CI's Pillow and a Mac's encode the same pixels
    differently.)"""
    from PIL import Image
    default = matrix.projection_digests(tmp_path / 'default', mode='encoded')
    save = Image.Image.save

    def recompressed(self, fp, format=None, **params):
        if (format or '').upper() == 'PNG':
            params['compress_level'] = 1
        return save(self, fp, format, **params)

    monkeypatch.setattr(Image.Image, 'save', recompressed)
    other = matrix.projection_digests(tmp_path / 'level-1-encoded', mode='encoded')
    assert matrix.aggregate(other) != matrix.aggregate(default)
    assert summary(matrix.projection_digests(tmp_path / 'level-1')) == PROJECTIONS
    assert summary(matrix.controller_digests(tmp_path / 'level-1-controller')) == CONTROLLER
    assert matrix.composition_digests(tmp_path / 'level-1-compositions') == COMPOSITIONS


@pytest.mark.parametrize('name', list(matrix.COMPOSITIONS))
def test_the_compositions_carry_the_images_in_every_body(tmp_path, name):
    """The digests above are not vacuous: each body carries every camera's image, reduced by the configured k, and the last
    reports the head image missing instead of showing it."""
    import views_matrix
    spec = matrix.COMPOSITIONS[name]
    cfg = views_matrix.composition(tmp_path / 'config', k=spec.get('k'), api=spec.get('api'))
    value = asyncio.run(matrix._run(tmp_path / 'run', cfg, spec['labels']))
    names = matrix.Names(tmp_path / 'names')
    bodies = [matrix.body_text(body, tmp_path, names) for body in value['bodies']]
    shown = [f"{label}/k{spec.get('k', 4)}" for label in spec['labels']]
    # the observation; a full recovery; a recovery without the head image (the Responses transport resends the history,
    # the Codex thread holds it)
    if spec.get('api') == 'codex_app_server':
        expected = [shown, shown, shown[1:]]
    else:
        expected = [shown, shown * 2, shown * 2 + shown[1:]]
    assert [IMAGE.findall(body) for body in bodies] == expected
    assert all('stmem_scene_frame' in body for body in bodies)
    head = '"missing_images":[{"camera":"cam_head"'
    assert [body.replace('\\', '').count(head) for body in bodies] == [0, 0, 1]


def test_without_a_snapshot_the_view_is_not_resolved(monkeypatch, tmp_path):
    """As the import was, the resolution follows the early return: a turn without a Memory scene frame snapshot never asks
    the host."""
    def refuse(self, name):
        raise AssertionError(f'resolved {name}')
    monkeypatch.setattr(context_controller.ContextRecords, 'model_view', refuse)
    controller, _ = matrix._controller(tmp_path, {'mode': 'review-stmem', 'review': {'teacher': {}}}, None)
    for fetched in ({'scene_frame': None}, {}, {'scene_frame': matrix.MANIFESTS['none'](tmp_path / 'originals')}):
        assert controller._scene_images(fetched) == ([], [], [])


def test_the_consumer_passes_its_archive_k_and_camera_limit(monkeypatch, tmp_path):
    """Where the images go and how they are reduced are the Consumer's: Context's teacher/scene-images, the configured k
    (4 by default), three cameras."""
    calls = []

    def recording(manifest, **arguments):
        calls.append(arguments)
        return provider.materialize_scene_frame(manifest, **arguments)
    monkeypatch.setattr(provider, 'views', lambda runtime: ((VIEW, recording),))
    for k in (None, 2):
        teacher = {} if k is None else {'image_downsample_k': k}
        images, meta, missing = scene_images({'mode': 'review-stmem', 'review': {'teacher': teacher}}, tmp_path / str(k))
        assert images == [f'data:image/png;{label}/k{k or 4}' for label in ('head', 'left', 'right')] and missing == []
    assert calls == [{'output_directory': tmp_path / 'None' / 'run' / 'teacher' / 'scene-images', 'k': 4, 'limit': 3},
                     {'output_directory': tmp_path / '2' / 'run' / 'teacher' / 'scene-images', 'k': 2, 'limit': 3}]


# Deliberate regressions: each turns the trunk digests above red.

def _answering(monkeypatch, projection):
    monkeypatch.setattr(provider, 'views', lambda runtime: ((VIEW, projection),))


def test_the_controller_shows_what_the_host_answers(monkeypatch, tmp_path):
    """The Consumer resolves the view through the host: another answer on context/views (here one that ignores k) changes
    its packets and every composition but the one already at k 1."""
    def full_size(manifest, **arguments):
        return provider.materialize_scene_frame(manifest, **{**arguments, 'k': 1})
    assert summary(matrix.projection_digests(tmp_path / 'projections', full_size))[2] != PROJECTIONS[2]
    _answering(monkeypatch, full_size)
    assert summary(matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]
    found = matrix.composition_digests(tmp_path / 'compositions')
    assert {name for name in found if found[name] != COMPOSITIONS[name]} == set(COMPOSITIONS) - {'k1-one'}


def _flipped(manifest, **arguments):
    """The page of the view with every image item's pixels mirrored (same size, same metadata)."""
    import base64
    from PIL import Image, ImageOps
    result = provider.materialize_scene_frame(manifest, **arguments)
    for item in result.get('_image_items', []):
        with Image.open(io.BytesIO(base64.b64decode(item['image_url'].split(',', 1)[1]))) as image:
            buffer = io.BytesIO()
            ImageOps.mirror(image).save(buffer, format='PNG')
        item['image_url'] = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')
    return result


def test_a_view_with_other_pixels_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    """The digests compare pixels: a view whose images keep their size and metadata but not their pixels is caught (the
    matrix refuses an item that is not the archive file its metadata names, and the composition bodies name other pixels)."""
    with pytest.raises(ValueError, match='not the archive file its metadata names'):
        matrix.projection_digests(tmp_path / 'projections', _flipped)
    _answering(monkeypatch, _flipped)
    found = matrix.composition_digests(tmp_path / 'compositions')
    assert all(found[name] != COMPOSITIONS[name] for name in COMPOSITIONS)


def test_a_view_that_substitutes_a_missing_image_turns_the_trunk_digests_red(monkeypatch, tmp_path):
    """A missing original is reported, never replaced: a view that shows another camera's original instead is caught."""
    def substituting(manifest, **arguments):
        manifest = copy.deepcopy(manifest)
        cameras = (manifest.get('snapshot') or {}).get('cameras', {})
        present = [source for source in cameras.values() if source.get('status') == 'ok']
        for camera in matrix.CAMERAS:
            if cameras and cameras.get(camera, {}).get('status') != 'ok':
                cameras[camera] = copy.deepcopy(present[0])
        return provider.materialize_scene_frame(manifest, **arguments)
    assert summary(matrix.projection_digests(tmp_path / 'projections', substituting))[2] != PROJECTIONS[2]
    _answering(monkeypatch, substituting)
    assert summary(matrix.controller_digests(tmp_path / 'controller'))[2] != CONTROLLER[2]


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


def probe(manifest, **arguments):
    return {'_image_items': [], 'images': [{'probe': manifest['snapshot']['frame_id'], **arguments}], 'missing_images': []}


def test_two_providers_of_the_view_are_refused(review_cfg, monkeypatch, tmp_path):
    view_row(monkeypatch, 'context.views.probe', (VIEW,), ((VIEW, probe),))
    message = (r"^context\.views: view frame-manifest is claimed by 2 active providers "
               r"\['context\.views\.scene_images', 'context\.views\.probe'\]")
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))
    with pytest.raises(ValueError, match=message):
        scene_images({'mode': 'review-stmem', 'review': {'teacher': {}}}, tmp_path)


def test_the_view_without_an_active_provider_is_refused(review_cfg, monkeypatch, tmp_path):
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    message = r"^context\.views: no active provider provides the required views \['frame-manifest'\]"
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # its validator runs, active or not
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if row.id != ROW_ID))
    with pytest.raises(ValueError, match=message):
        validate_config(copy.deepcopy(review_cfg))  # without the row, the other view rows' validators refuse it
    monkeypatch.setattr(registry, 'BUILTIN', tuple(row for row in registry.BUILTIN if views.EVENT not in row.on))
    cfg = validate_config(copy.deepcopy(review_cfg))  # no view row registered: nothing validates it ...
    every = [view.name for view in views.VIEWS if view.required]
    assert VIEW in every
    with pytest.raises(ValueError, match=re.escape(f'required views {every}')):
        scene_images(cfg, tmp_path)  # ... and the Consumer refuses


def test_another_provider_of_the_view_replaces_it_through_the_host(review_cfg, monkeypatch, tmp_path):
    """With this row off and another row answering the view, the composition is accepted and the Consumer shows the other
    materialization: nothing reaches the module but through the host."""
    monkeypatch.setattr(provider, 'enabled', lambda cfg: False)
    view_row(monkeypatch, 'context.views.probe', (VIEW,), ((VIEW, probe),))
    cfg = validate_config(copy.deepcopy(review_cfg))
    assert views.view(plugins.HOST, stub(cfg), VIEW) is probe
    images, meta, missing = scene_images(cfg, tmp_path)
    assert images == [] and missing == []
    assert meta == [{'probe': matrix.FRAME, 'output_directory': tmp_path / 'run' / 'teacher' / 'scene-images', 'k': 4,
                     'limit': 3}]


# --- G4: the Consumer reaches the view through the definition only

def test_the_consumer_imports_the_definition_and_not_the_provider():
    imports = _imports(PACKAGE / 'context' / 'context_controller.py', 'oeh_policy.context.context_controller')
    assert 'oeh_policy.context.views_service' in imports
    assert not {name for name in imports if name in PROVIDER_NAMES or name.rsplit('.', 1)[0] in PROVIDER_NAMES}


def test_importers_of_the_provider_module_are_the_listed_ones():
    """Nothing in the package imports the Provider module but the runtime's review wake packet (runtime.py, frozen until
    lane G), which still materializes its scene images directly. The reset seeds (stage_reset, reset_seed, reset_policy,
    provider_reconstruction) reach it through the Consumer's _scene_images."""
    importers = []
    for path in sorted(PACKAGE.rglob('*.py')):
        rel = path.relative_to(PACKAGE).as_posix()
        name = 'oeh_policy.' + rel[:-3].replace('/', '.')
        found = _imports(path, name)
        if name not in PROVIDER_NAMES and {item for item in found if item in PROVIDER_NAMES or
                                           item.rsplit('.', 1)[0] in PROVIDER_NAMES}:
            importers.append(rel)
    assert importers == ['runtime.py']


def test_the_provider_imports_definitions_and_nothing_of_perception():
    """The view reads only the originals the manifest names: no perception import, no memory Provider (F7's rule for the
    context.views Providers). The time domain is memory.clock's definition's; the camera order is memory's constant."""
    found = {name for name in _imports(PACKAGE / 'context' / 'scene_images.py', 'oeh_policy.context.scene_images')
             if name.startswith('oeh_policy')}
    assert found == {'oeh_policy', 'oeh_policy.plugins', 'oeh_policy.context.views_service',
                     'oeh_policy.context.views_service.ROW_PREFIX', 'oeh_policy.context.views_service.check',
                     'oeh_policy.memory.clock_service', 'oeh_policy.memory.clock_service.TIME_DOMAIN',
                     'oeh_policy.memory.stmem_frames', 'oeh_policy.memory.stmem_frames.CAMERAS'}
    from oeh_policy.memory import memory_time
    assert provider.TIME_DOMAIN is memory_time.TIME_DOMAIN  # the same string the module imported before


# --- G7

def test_disposing_an_activation_leaves_no_registration(review_cfg):
    before = plugins.HOST.plugins()
    cfg = validate_config({**copy.deepcopy(review_cfg), 'plugins': {'rows': [ROW]}})
    activation = plugins.activate(cfg)
    assert ROW_ID in activation.registrations()['plugins']
    assert activation.registrations()['listeners'][views.EVENT][:3] == [
        'context.views.scene_metadata', 'context.views.spatial_memory', ROW_ID]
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
