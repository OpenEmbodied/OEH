"""The context.views matrix (F8): the model-visible bytes of the scene metadata views, three ways.

1. projections: the two views (scene-frame, frames-query) over synthetic frames and query pages that hit every branch of
   oeh_policy.context.context_views (each image field present or not, private fields beside them, missing images absent,
   empty or given, entity references shared, differing, absent or partial);
2. controller: the Consumer, oeh_policy.context.context_controller.BaseContextController, over the same image sets, through
   add_observation (every observation) and prepare_turn with a full recovery: the text of every packet it appends;
3. compositions: the review teacher's whole request bodies (TeacherBrain, the observation, a call, a full recovery, a recovery
   whose images went missing) on review-stmem configurations that were validated, frozen and loaded again through the host,
   with real scene images materialized from a frame manifest.

Imports nothing the trunk before F8 (1aac2f7a1) lacks, so the same matrix runs on both trees: the digests pinned in
test_context_views_plugin.py were computed on the trunk (1aac2f7a1; the compositions again on ad046ffaf), where the
controller imported context_views directly. A composition digest reads each scene image as its pixels (body_text).

    PYTHONPATH=<tree>/python/oeh-*:<tree>/python/oeh-policy/tests python -c 'import views_matrix; print(views_matrix.summary("<empty dir>"))'
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
SHARED = [{'entity_id': 'block-1', 'state_ref': 's-1'}, {'entity_id': 'mat-1', 'state_ref': 's-2'}]
OTHER = [{'entity_id': 'block-1', 'state_ref': 's-3'}]


def _image(camera, index, *, refs='shared', fields='all', private=True):
    """One image's metadata as memory records it: the public fields, private ones beside them, its entity references."""
    image = {'camera': camera, 'frame_id': f'frame-{index}', 'sim_time': 1.25 + index, 'k': 4, 'size': [120, 160],
             'original_size': [480, 640], 'status': 'ok'}
    if fields == 'sparse':
        image = {key: image[key] for key in ('camera', 'frame_id', 'size')}
    if private:
        image.update(artifact=f'scene_frames/{camera}-{index}.png', sha256='c' * 64, path=f'/private/{camera}.png',
                     calibration={'K': [[100, 0, 8], [0, 100, 6], [0, 0, 1]]}, encoded_bytes=812)
    if refs == 'shared':
        image['entity_state_refs'] = copy.deepcopy(SHARED)
    elif refs == 'other':
        image['entity_state_refs'] = copy.deepcopy(OTHER)
    elif refs == 'empty':
        image['entity_state_refs'] = []
    return image


IMAGE_SETS = {
    'none': lambda: [],
    'one': lambda: [_image(CAMERAS[0], 0)],
    'three-shared': lambda: [_image(camera, 0) for camera in CAMERAS],
    'three-differ': lambda: [_image(CAMERAS[0], 0), _image(CAMERAS[1], 0, refs='other'), _image(CAMERAS[2], 0, refs='empty')],
    'three-absent': lambda: [_image(camera, 0, refs=None) for camera in CAMERAS],
    'partly-absent': lambda: [_image(CAMERAS[0], 0), _image(CAMERAS[1], 0, refs=None), _image(CAMERAS[2], 0)],
    'sparse-public': lambda: [_image(camera, 0, fields='sparse', private=False) for camera in CAMERAS],
    'history': lambda: [_image(camera, index) for index in (0, 1) for camera in CAMERAS[:2]],
}
MISSING_SETS = {
    'absent': None,
    'empty': lambda: [],
    'given': lambda: [{**_image(CAMERAS[1], 0, refs=None), 'status': 'missing'}, {'camera': CAMERAS[2], 'status': 'missing'}],
}
HEADS = {
    'plain': {'frame_id': 'frame-0', 'sim_time': 1.25},
    'no-time': {'frame_id': 'frame-0'},
    'private': {'frame_id': 'frame-0', 'sim_time': 1.25, 'manifest': '/private/manifest.json', 'calibration': {'K': 'x'}},
}
PAGES = {
    'page': {'status': 'ok', 'frame_ids': ['frame-0', 'frame-1'], 'next_offset': None, 'next_image_offset': 4},
    'private': {'status': 'ok', 'frame_ids': ['frame-0'], 'artifact_root': '/private', 'calibration': {'K': 'x'},
                '_image_items': [{'type': 'input_image', 'image_url': 'data:image/png;base64,AAAA'}]},
}


def _encoded(value) -> str:
    return json.dumps(value, separators=(',', ':'))


def _sha(text) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def frames():
    """(key, scene frame) for every head, image set and missing set."""
    for head, images, missing in product(HEADS, IMAGE_SETS, MISSING_SETS):
        frame = {**copy.deepcopy(HEADS[head]), 'images': IMAGE_SETS[images]()}
        if MISSING_SETS[missing] is not None:
            frame['missing_images'] = MISSING_SETS[missing]()
        yield f'{head}|{images}|{missing}', frame


def pages():
    """(key, frames query page) for every page head, image set and missing set (a page always has both lists or neither)."""
    for page, images, missing in product(PAGES, IMAGE_SETS, MISSING_SETS):
        result = {**copy.deepcopy(PAGES[page]), 'images': IMAGE_SETS[images]()}
        if MISSING_SETS[missing] is not None:
            result['missing_images'] = MISSING_SETS[missing]()
        yield f'{page}|{images}|{missing}', result


def projection_digests(scene_frame=None, frames_query=None) -> dict:
    """key -> sha256 of the compact JSON each view returns; the projections default to the module's own functions. Each
    argument is checked unchanged afterwards (ValueError otherwise): the views never change what they are given."""
    if scene_frame is None or frames_query is None:
        from oeh_policy.context import context_views
        scene_frame = scene_frame or context_views.scene_frame_model_view
        frames_query = frames_query or context_views.frames_query_model_view
    found = {}
    for kind, view, cases in (('scene-frame', scene_frame, frames()), ('frames-query', frames_query, pages())):
        for key, value in cases:
            before = copy.deepcopy(value)
            found[f'{kind}|{key}'] = _sha(_encoded(view(value)))
            if value != before:
                raise ValueError(f'{kind} changed its argument ({key})')
    return found


# --- 2. the Consumer: BaseContextController's packets

class _Conversation:
    def __init__(self):
        self.texts = []

    def add_packet(self, text, references, intro=None):
        self.texts.append((text, intro))

    def add_error(self, text):
        self.texts.append((text, 'error'))


class _Fetcher:
    def __init__(self, fetched):
        self.fetched = fetched

    async def fetch(self, request_id):
        return copy.deepcopy(self.fetched)


def _controller(root, cfg, images, missing):
    from oeh_policy.context.context_controller import BaseContextController
    runtime = SimpleNamespace(cfg=cfg, output=Path(root), episode_id='synthetic-context-views', final_home_steps=None,
                              contract=SimpleNamespace(benchmark='robodojo'), emit=lambda *args: None,
                              method=SimpleNamespace(limits={'student_max_steps': 3}), context_recovery_pending=False)
    controller = BaseContextController(runtime)
    packet = {'request_id': 'r', 'decision': 1, 'sim_time_s': 1.25, 'observation_id': 'image-1', 'instruction': 'task',
              'student_proposal': {'rows': 3}, 'images': [{'camera': 'cam_head', 'status': 'ok'}]}
    controller.fetcher = _Fetcher({'packet': packet, 'scene_frame': {'snapshot': copy.deepcopy(HEADS['plain'])},
                                   'semantic': None, 'semantic_restored': False, 'spatial': {}, 'task_background': {},
                                   'machine_state': {'left_ee_pose': [0.2, 0.1, 0.5]}, 'modules': {}})
    controller._scene_images = lambda fetched: ([], copy.deepcopy(images), copy.deepcopy(missing or []))
    return controller, packet


async def _deliver(root, cfg, images, missing):
    controller, packet = _controller(root, cfg, images, missing)
    brain = SimpleNamespace(conversation=_Conversation(), cfg={}, working_set=None)
    await controller.add_observation(brain, packet, [], 'intro')
    controller.requires_recovery = True
    await controller.prepare_turn(brain, packet)
    return brain.conversation.texts


CONTROLLER_MODES = ('review-stmem', 'planner')


def controller_cases():
    """(key, mode, images, missing) for every image set and missing set, in both modes that run stmem."""
    for mode, images, missing in product(CONTROLLER_MODES, IMAGE_SETS, MISSING_SETS):
        yield (f'{mode}|{images}|{missing}', mode, IMAGE_SETS[images](),
               None if MISSING_SETS[missing] is None else MISSING_SETS[missing]())


def controller_digests(root, cfg_for=None) -> dict:
    """key -> sha256 of every packet text (and its intro) the controller appends: the observation, then a full recovery."""
    cfg_for = cfg_for or (lambda mode: {'mode': mode, 'review': {'teacher': {}}})
    found = {}
    for key, mode, images, missing in controller_cases():
        texts = asyncio.run(_deliver(Path(root) / key.replace('|', '-'), cfg_for(mode), images, missing))
        found[key] = _sha(_encoded(texts))
    return found


# --- 3. frozen compositions: whole request bodies

def composition(root, *, k=None, rows=None, api=None):
    """A review-stmem configuration (prompt_matrix's base, the review-stmem template's review and stmem blocks), validated,
    frozen as a file is and loaded again through the host. `rows`: a plugins.rows list to compose (candidate tree only)."""
    import numpy as np
    import prompt_matrix
    from oeh_policy.contracts import validate_config
    root = Path(root)
    raw = prompt_matrix._base(root)
    template = json.loads((Path(prompt_matrix.__file__).parents[1] / 'examples/openwam-review-stmem.template.json').read_text())
    calibration = root / 'calibration.json'
    calibration.write_text(json.dumps({'cam_head': {'K': [[100, 0, 8], [0, 100, 6], [0, 0, 1]],
        'world_from_camera': np.eye(4).tolist(), 'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}}))
    kernel = root / 'kernel'
    kernel.write_text('fixture')
    raw.update(mode='review-stmem', stmem=copy.deepcopy(template['stmem']), kernel=str(kernel))
    raw['review'].update({key: value for key, value in template['review'].items() if key != 'teacher'})
    raw['stmem']['calibration_file'] = str(calibration)
    if k is not None:
        raw['review']['teacher']['image_downsample_k'] = k
    if api is not None:
        prompt_matrix._codex(raw) if api == 'codex_app_server' else prompt_matrix._api(raw, api)
    if rows is not None:
        raw['plugins'] = {'rows': copy.deepcopy(rows)}
    frozen = json.dumps(validate_config(raw), sort_keys=True)
    return validate_config(json.loads(frozen))


COMPOSITIONS = {
    'k4-three': dict(count=3),
    'k4-one': dict(count=1),
    'k1-three': dict(count=3, k=1),
    'codex-three': dict(count=3, api='codex_app_server'),
}


async def _bodies(root, cfg, count):
    from oeh_policy.memory.task_tree_runtime import ensure_tree
    from oeh_policy.teacher import TeacherBrain, first_intro
    from test_task_tree_runtime import RecordingClient, make_runtime, packet, seed_scene
    runtime = make_runtime(root)
    runtime.cfg = cfg
    current, items = seed_scene(runtime, packet(), count=count)
    if cfg.get('semmem'):
        ensure_tree(runtime, current)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain.context_controller.add_observation(brain, current, items, first_intro(brain.views))
    await brain._call(current)
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    (root / 'fixture-images' / 'original.png').unlink()  # the recorded image is gone: the recovery says so
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    return client.bodies


PNG_URL = re.compile(r'data:image/png;base64,([A-Za-z0-9+/=]+)')


def _pixels(match) -> str:
    """A PNG data URL as its decoded pixels: mode, size and the sha256 of the raw pixel bytes."""
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(match.group(1)))) as image:
        image.load()
        return (f'data:image/png;pixels,{image.mode},{image.size[0]}x{image.size[1]},'
                f'{hashlib.sha256(image.tobytes()).hexdigest()}')


def body_text(bodies, root, *, encoded_png=False) -> str:
    """The bodies as compact JSON, the fixture root written <ROOT> (it differs per run, and no view emits it), each PNG data
    URL written as its decoded pixels. The PNG bytes are Pillow's encoder output (context.scene_images re-encodes every
    scene image), which differs between Pillow builds (zlib against zlib-ng, the release) for the same pixels; the pixels do
    not, and nothing else in a body depends on the encoded bytes (test_the_composition_digests_hold_for_any_png_encoder).
    encoded_png=True keeps the encoded bytes: for comparing two trees under one Pillow."""
    text = json.dumps(bodies, sort_keys=True, separators=(',', ':')).replace(str(Path(root).resolve()), '<ROOT>').replace(
        str(root), '<ROOT>')
    return text if encoded_png else PNG_URL.sub(_pixels, text)


def composition_digests(root, rows=None, *, encoded_png=False) -> dict:
    """name -> sha256 of the request bodies of each composition (COMPOSITIONS) with real scene images (body_text)."""
    found = {}
    for name, spec in COMPOSITIONS.items():
        base = Path(root) / name
        cfg = composition(base / 'config', k=spec.get('k'), rows=rows, api=spec.get('api'))
        bodies = asyncio.run(_bodies(base / 'run', cfg, spec['count']))
        found[name] = _sha(body_text(bodies, base, encoded_png=encoded_png))
    return found


def aggregate(found: dict) -> str:
    """One sha256 over every case's key and digest, in key order."""
    return _sha(''.join(f'{key}={found[key]}\n' for key in sorted(found)))


def summary(root):
    root = Path(root)
    projections = projection_digests()
    controller = controller_digests(root / 'controller')
    return {'projections': (len(projections), len(set(projections.values())), aggregate(projections)),
            'controller': (len(controller), len(set(controller.values())), aggregate(controller)),
            'compositions': composition_digests(root / 'compositions')}
