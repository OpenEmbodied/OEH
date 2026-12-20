"""The context.views matrix of the view `frame-manifest` (F10): the scene images the model is shown, materialized from a
frame manifest, three ways.

1. projections: the view (oeh_policy.context.scene_images.materialize_scene_frame) over synthetic frame manifests and
   arguments that hit every branch: no snapshot; three cameras, a camera reported missing or absent from the row, an
   original that is gone; RGB, RGBA, grayscale, palette and odd-sized originals, one original for three cameras; with and
   without calibration and entity references; k 1, 2, 3, 4, 8 and the default; limit 1, 2, 3 and the default; the byte
   budget refusing the first image or ending the page; the references it refuses (schema, outside the archive, checksum,
   size) and the arguments it refuses (k, limit, max_bytes): the page it returns with its image items, and the archive
   files it writes, or the error and what it wrote before it;
2. controller: the Consumer, oeh_policy.context.context_controller.BaseContextController, over the same manifests and four
   configurations (review-stmem with the default k, k 1 and k 2, planner with k 3): _scene_images (the items, the
   metadata, the missing images) and, through it, add_observation with and without images and prepare_turn with a full
   recovery: every packet text, its intro and its image references, and the archive;
3. compositions: the review teacher (TeacherBrain: the observation, a call, a full recovery, a recovery whose head image
   went missing) on review-stmem configurations that were validated, frozen and loaded again through the host, with a
   distinct noise image per camera: the prompt, the tool and every request body.

Pixels, not PNG bytes (the F8 lesson): the view re-encodes every image with Pillow, whose encoder output differs between
builds for the same pixels. So every hash or length of encoded bytes (an image's sha256 and artifact, encoded_image_bytes,
required_next_image_bytes, an original's sha256) is first checked against the bytes it names and then written as what it
names; every PNG (an image item, an archive file, a materialized image reference, a data URL in a request body) is written
as its decoded pixels, named after the fixture original and the k it is the rendition of (`<original>/k<k>`: the original
converted to RGB and, for k > 1, reduced by k with Pillow's LANCZOS, computed here) or, when it is none of them, as its
mode, size and pixel sha256. The originals are made from fixed pixels. The names make the digests independent of the PNG
encoder and of the resampler's build; mode='pixels' writes every PNG as its mode, size and pixel sha256 and mode='encoded'
keeps the encoded bytes and hashes (both for comparing two trees under one Pillow).

Imports nothing the trunk before F10 (59aaf0a90) lacks, so the same matrix runs on both trees: the digests pinned in
test_scene_images_view_plugin.py were computed on the trunk 59aaf0a90, where the controller imported scene_images directly.

    PYTHONPATH=<tree>/python/oeh-*:<tree>/python/oeh-policy/tests python -c \
        'import scene_images_matrix; print(scene_images_matrix.summary("<empty dir>"))'
"""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import io
import json
import random
import re
from itertools import product
from pathlib import Path
from types import SimpleNamespace

CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
SCHEMA = 'oeh.stmem.frame_manifest.v1'
FRAME = 'scene_fixture'
KS = (1, 2, 3, 4, 8)
MODES = ('names', 'pixels', 'encoded')
CALIBRATION = {'K': [[20.0, 0, 32.0], [0, 20.0, 24.0], [0, 0, 1]], 'frame_id': 'world', 'convention': 'opencv', 'units': 'm'}
REFS = [{'entity_id': 'block-1', 'state_ref': 's-1', 'state_time': 0.5}, {'entity_id': 'mat-1', 'state_ref': 's-2'}]

# label -> (mode, size, seed): the fixture originals, fixed pixels.
ORIGINALS = {
    'head': ('RGB', (64, 48), 1), 'left': ('RGB', (64, 48), 2), 'right': ('RGB', (64, 48), 3),
    'rgba': ('RGBA', (30, 20), 4), 'gray': ('L', (30, 20), 5), 'palette': ('P', (30, 20), 6),
    'odd': ('RGB', (11, 3), 7), 'solid': ('solid', (8, 6), 8),
}
# Every original's renditions at KS have distinct sizes, so no two renditions of one original can share their pixels (Names
# refuses a fixture where two renditions do: the name would depend on the resampler's build).


def _sha(text) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _encoded(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'))


def _original(mode, size, seed):
    from PIL import Image
    rng = random.Random(seed)
    if mode == 'solid':
        return Image.new('RGB', size, (34, 88, 144))
    if mode == 'P':
        image = Image.frombytes('P', size, rng.randbytes(size[0] * size[1]))
        image.putpalette(list(rng.randbytes(768)))
        return image
    return Image.frombytes(mode, size, rng.randbytes(size[0] * size[1] * {'RGB': 3, 'RGBA': 4, 'L': 1}[mode]))


def originals(root) -> dict:
    """label -> (path, sha256, size): every fixture original written as a PNG under root (once)."""
    root = Path(root)
    found = {}
    for label, (mode, size, seed) in ORIGINALS.items():
        path = root / f'{label}.png'
        if not path.exists():
            root.mkdir(parents=True, exist_ok=True)
            buffer = io.BytesIO()
            _original(mode, size, seed).save(buffer, format='PNG')
            path.write_bytes(buffer.getvalue())
        found[label] = (path, hashlib.sha256(path.read_bytes()).hexdigest(), list(size))
    return found


def _identity(image):
    return image.mode, tuple(image.size), hashlib.sha256(image.tobytes()).hexdigest()


class Names:
    """PNG bytes and encoded-byte hashes, named by what they hold (module docstring); `mode` one of MODES."""

    def __init__(self, root, mode='names'):
        from PIL import Image
        if mode not in MODES:
            raise ValueError(mode)
        self.mode = mode
        self.renditions = {}
        self.labels = {}
        for label, (path, sha, _) in originals(root).items():
            self.labels[sha] = label
            with Image.open(path) as source:
                rgb = source.convert('RGB')
            for k in KS:
                image = rgb if k == 1 else rgb.resize(tuple(max(1, n // k) for n in rgb.size), Image.Resampling.LANCZOS)
                name = self.renditions.setdefault(_identity(image), f'{label}/k{k}')
                if name != f'{label}/k{k}':
                    raise ValueError(f'renditions {name} and {label}/k{k} have the same pixels: an ambiguous fixture')

    def png(self, data: bytes) -> str:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as image:
            image.load()
            if image.format != 'PNG':
                raise ValueError('an image item is not a PNG')
            key = _identity(image)
        if self.mode == 'names' and key in self.renditions:
            return self.renditions[key]
        return f'pixels:{key[0]},{key[1][0]}x{key[1][1]},{key[2]}'

    def url(self, url: str) -> str:
        header, encoded = url.split(',', 1)
        if self.mode == 'encoded':
            return url
        if header != 'data:image/png;base64':
            raise ValueError(f'unexpected image header {header}')
        return 'data:image/png;' + self.png(base64.b64decode(encoded, validate=True))

    def original(self, sha: str) -> str:
        return sha if self.mode == 'encoded' else 'original:' + self.labels.get(sha, sha)


def archive(directory, names) -> list | None:
    """The archive files the view wrote (None: no directory), each checked to be named by its own sha256."""
    directory = Path(directory)
    if not directory.is_dir():
        return None
    found = []
    for path in sorted(directory.iterdir()):
        data = path.read_bytes()
        if path.name != hashlib.sha256(data).hexdigest() + '.png':
            raise ValueError(f'archive file {path.name} is not named by its content')
        found.append(path.name if names.mode == 'encoded' else names.png(data))
    return sorted(found)


def page(result, output, names, max_bytes):
    """A page the view returned, checked and named: each image item is the archive file its metadata names, the byte
    counts are the items' encoded lengths, nothing private beside the missing images."""
    page = copy.deepcopy(result)
    items = page.pop('_image_items', [])
    if len(items) != len(page['images']):
        raise ValueError('image items and images differ in number')
    payloads = []
    for item, image in zip(items, page['images']):
        if set(item) != {'type', 'image_url'} or item['type'] != 'input_image':
            raise ValueError(f'unexpected image item {set(item)}')
        header, encoded = item['image_url'].split(',', 1)
        data = base64.b64decode(encoded, validate=True)
        sha = hashlib.sha256(data).hexdigest()
        if (image['sha256'] != sha or image['artifact'] != f'scene-images/{sha}.png'
                or (Path(output) / f'{sha}.png').read_bytes() != data):
            raise ValueError('an image item is not the archive file its metadata names')
        payloads.append(encoded)
    if page['encoded_image_bytes'] != sum(len(encoded) for encoded in payloads):
        raise ValueError('encoded_image_bytes is not the image items encoded length')
    if 'required_next_image_bytes' in page and not page['encoded_image_bytes'] + page['required_next_image_bytes'] > max_bytes:
        raise ValueError('required_next_image_bytes fits the budget')
    if any(key in missing for missing in page['missing_images'] for key in ('sha256', 'artifact', 'original_sha256')):
        raise ValueError('a missing image carries a hash')
    page['_image_items'] = [{**item, 'image_url': names.url(item['image_url'])} for item in items]
    for image in page['images']:
        image['original_sha256'] = names.original(image['original_sha256'])
        if names.mode != 'encoded':
            name = names.png((Path(output) / f"{image['sha256']}.png").read_bytes())
            image['sha256'] = f'sha256 of {name}'
            image['artifact'] = f'scene-images/<{name}>.png'
    if names.mode != 'encoded':
        page['encoded_image_bytes'] = 'the encoded length of the image items'
        if 'required_next_image_bytes' in page:
            page['required_next_image_bytes'] = 'over the budget'
    return page


# --- 1. the view over manifests and arguments

def _camera(original, *, calibration=True, **change):
    path, sha, size = original
    source = {'status': 'ok', 'artifact': path.name, 'sha256': sha, 'size': list(size)}
    if calibration:
        source['calibration'] = copy.deepcopy(CALIBRATION)
    source.update(change)
    return source


def _manifest(root, cameras, *, refs=True, unknown=None, schema=SCHEMA, sim_time=1.25, frame=FRAME):
    """A frame manifest as SceneFrames.read_manifest returns it, over the originals under root."""
    from oeh_policy.memory.clock_service import TIME_DOMAIN
    row = {'frame_id': frame, 'sim_time': sim_time, 'time_domain': TIME_DOMAIN, 'entity_ids': ['block-1'],
           'cameras': cameras}
    if refs:
        row['entity_state_refs'] = copy.deepcopy(REFS)
    manifest = {'schema': schema, 'status': 'ok', 'snapshot': row, 'artifact_root': str(Path(root).resolve()),
                'availability': {'status': 'available'}}
    if unknown is not None:
        manifest['unknown_time_count'] = unknown
    return manifest


def _cameras(found, labels, **per_camera):
    return {camera: _camera(found[label], **per_camera.get(camera, {})) for camera, label in zip(CAMERAS, labels)}


def _manifests():
    """name -> (root -> manifest)."""
    def build(labels=('head', 'left', 'right'), drop=(), **options):
        cameras = options.pop('cameras', {})
        refs = options.pop('refs', True)
        calibration = options.pop('calibration', True)

        def make(root):
            found = originals(root)
            per = {camera: {'calibration': calibration, **cameras.get(camera, {})} for camera in CAMERAS}
            value = _cameras(found, labels, **per)
            for camera in drop:
                value.pop(camera)
            return _manifest(root, value, refs=refs, **options)
        return make

    def none(root):
        manifest = _manifest(root, {}, unknown=2)
        manifest['snapshot'] = None
        return manifest
    return {
        'three': build(),
        'modes': build(('rgba', 'gray', 'palette')),
        'odd': build(('odd', 'odd', 'odd')),
        'partial': build(cameras={'cam_left_wrist': {'status': 'missing'}}, drop=('cam_right_wrist',)),
        'gone': build(cameras={'cam_left_wrist': {'artifact': f'{FRAME}/nowhere.png'}}),
        'bare': build(refs=False, calibration=False, unknown=3),
        'none': none,
        'page': build(('solid', 'left', 'right')),
        'schema': build(schema='oeh.stmem.frame_manifest.v0'),
        'outside': build(cameras={'cam_head': {'artifact': '../../outside.png'}}),
        'checksum': build(cameras={'cam_left_wrist': {'sha256': '0' * 64}}),
        'size': build(cameras={'cam_right_wrist': {'size': [1, 1]}}),
    }


MANIFESTS = _manifests()
PARAMS = {
    'defaults': {}, 'k1': {'k': 1}, 'k2-limit2': {'k': 2, 'limit': 2}, 'k3': {'k': 3}, 'k4-limit1': {'k': 4, 'limit': 1},
    'k8-max': {'k': 8, 'limit': 3, 'max_bytes': 16 * 1024 * 1024}, 'k1-1024': {'k': 1, 'max_bytes': 1024},
    'k1-2048': {'k': 1, 'max_bytes': 2048},
    'k0': {'k': 0}, 'k-true': {'k': True}, 'k-float': {'k': 2.0}, 'limit0': {'limit': 0}, 'limit4': {'limit': 4},
    'bytes-1023': {'max_bytes': 1023}, 'bytes-over': {'max_bytes': 16 * 1024 * 1024 + 1}, 'bytes-true': {'max_bytes': True},
}


def projection_digests(root, materialize=None, *, mode='names') -> dict:
    """key -> sha256 of what the view does for each manifest and arguments (PARAMS): the named page and the archive it
    wrote, or the error and the archive. `materialize` defaults to the module's function. The manifest is checked unchanged
    afterwards (ValueError otherwise): the view never changes its argument."""
    if materialize is None:
        from oeh_policy.context.scene_images import materialize_scene_frame as materialize
    root = Path(root)
    names = Names(root / 'originals', mode)
    found = {}
    for manifest_name, param_name in product(MANIFESTS, PARAMS):
        key = f'{manifest_name}|{param_name}'
        manifest = MANIFESTS[manifest_name](root / 'originals')
        before = copy.deepcopy(manifest)
        output = root / key.replace('|', '-') / 'teacher' / 'scene-images'
        params = PARAMS[param_name]
        try:
            result = materialize(manifest, output_directory=output, **params)
        except ValueError as exc:
            value = {'error': f'{type(exc).__name__}: {exc}'}
        else:  # a page that fails page()'s checks raises here
            value = {'page': page(result, output, names, params.get('max_bytes', 8 * 1024 * 1024))}
        if manifest != before:
            raise ValueError(f'the view changed its manifest ({key})')
        value['archive'] = archive(output, names)
        found[key] = _sha(_encoded(value))
    return found


# --- 2. the Consumer: BaseContextController

class _Conversation:
    def __init__(self):
        self.items = []

    def add_packet(self, text, references, intro=None):
        self.items.append({'text': text, 'images': copy.deepcopy(references), 'intro': intro})

    def add_error(self, text):
        self.items.append({'error': text})


class _Fetcher:
    def __init__(self, fetched):
        self.fetched = fetched

    async def fetch(self, request_id):
        return copy.deepcopy(self.fetched)


CONTROLLER_CFGS = {
    'review-stmem': {'mode': 'review-stmem', 'review': {'teacher': {}}},
    'review-stmem-k1': {'mode': 'review-stmem', 'review': {'teacher': {'image_downsample_k': 1}}},
    'review-stmem-k2': {'mode': 'review-stmem', 'review': {'teacher': {'image_downsample_k': 2}}},
    'planner-k3': {'mode': 'planner', 'review': {'teacher': {'image_downsample_k': 3}}},
}
CONTROLLER_MANIFESTS = ('three', 'modes', 'odd', 'partial', 'gone', 'none', 'absent', 'checksum')


def _controller(root, cfg, manifest):
    from oeh_policy.context.context_controller import BaseContextController
    runtime = SimpleNamespace(cfg=copy.deepcopy(cfg), output=Path(root), episode_id='synthetic-scene-images',
                              final_home_steps=None, contract=SimpleNamespace(benchmark='robodojo'),
                              emit=lambda *args: None, method=SimpleNamespace(limits={'student_max_steps': 3}),
                              context_recovery_pending=False)
    controller = BaseContextController(runtime)
    packet = {'request_id': 'r', 'decision': 1, 'sim_time_s': 1.25, 'observation_id': 'image-1', 'instruction': 'task',
              'student_proposal': {'rows': 3}, 'images': [{'camera': 'cam_head', 'status': 'ok'}]}
    controller.fetcher = _Fetcher({'packet': packet, 'scene_frame': manifest, 'semantic': None,
                                   'semantic_restored': False, 'spatial': {}, 'task_background': {},
                                   'machine_state': {'left_ee_pose': [0.2, 0.1, 0.5]}, 'modules': {}})
    return controller, packet


def _texts(controller, conversation, names):
    found = []
    for item in conversation.items:
        item = copy.deepcopy(item)
        for image in item.get('images', []):
            url = image['image_url']
            image['image_url'] = names.url(controller.image_refs.materialize_url(url)) if names.mode != 'encoded' else url
        found.append(item)
    return found


async def _consumer(root, cfg, manifest, names):
    """What the Consumer does with one manifest: _scene_images, then add_observation with images and a full recovery,
    then add_observation without images; each on a controller of its own."""
    root = Path(root)
    value = {}
    stages = (('scene_images', None), ('deliver', True), ('deliver-without-images', False))
    for stage, include in stages:
        controller, packet = _controller(root / stage, cfg, copy.deepcopy(manifest))
        output = root / stage / 'teacher' / 'scene-images'
        brain = SimpleNamespace(conversation=_Conversation(), cfg={}, working_set=None)
        try:
            if include is None:
                items, meta, missing = controller._scene_images(await controller.fetcher.fetch('r'))
            else:
                await controller.add_observation(brain, packet, [], 'intro', include_images=include)
                if include:
                    controller.requires_recovery = True
                    await controller.prepare_turn(brain, packet)
        except ValueError as exc:
            result = {'error': f'{type(exc).__name__}: {exc}'}
        else:  # what fails page()'s checks raises here
            if include is None:
                result = page({'_image_items': items, 'images': meta, 'missing_images': missing,
                               'encoded_image_bytes': sum(len(item['image_url'].split(',', 1)[1]) for item in items)},
                              output, names, 8 * 1024 * 1024)
            else:
                result = _texts(controller, brain.conversation, names)
        value[stage] = {'result': result, 'archive': archive(output, names)}
    return value


def controller_digests(root, *, mode='names') -> dict:
    """key -> sha256 of what the Consumer does (_consumer) for every configuration and manifest."""
    root = Path(root)
    names = Names(root / 'originals', mode)
    found = {}
    for cfg_name, manifest_name in product(CONTROLLER_CFGS, CONTROLLER_MANIFESTS):
        key = f'{cfg_name}|{manifest_name}'
        manifest = None if manifest_name == 'absent' else MANIFESTS[manifest_name](root / 'originals')
        value = asyncio.run(_consumer(root / key.replace('|', '-'), CONTROLLER_CFGS[cfg_name], manifest, names))
        found[key] = _sha(_encoded(value))
    return found


# --- 3. frozen compositions: the prompt, the tool and every request body

COMPOSITIONS = {
    'k4-three': dict(labels=('head', 'left', 'right')),
    'k2-two': dict(labels=('head', 'left'), k=2),
    'k1-one': dict(labels=('head',), k=1),
    'k3-modes': dict(labels=('rgba', 'gray', 'palette'), k=3),
    'codex-k4-three': dict(labels=('head', 'left', 'right'), api='codex_app_server'),
}
PNG_URL = re.compile(r'data:image/png;base64,[A-Za-z0-9+/=]+')


async def _run(root, cfg, labels):
    """The teacher on one packet with a scene frame: the observation, a call, a full recovery, and a recovery after the
    head camera's original went missing (test_task_tree_runtime's runtime; the frame as seed_scene archives it)."""
    from unittest.mock import AsyncMock
    from oeh_policy.memory.task_tree_runtime import ensure_tree
    from oeh_policy.teacher import TeacherBrain, first_intro
    from test_task_tree_runtime import RecordingClient, make_runtime, packet
    root = Path(root)
    runtime = make_runtime(root)
    runtime.cfg = cfg
    found = originals(root / 'originals')
    manifest = _manifest(root / 'originals', _cameras(found, labels), sim_time=1.0, frame='fixture-frame')
    runtime.stmem.read_scene_frame = AsyncMock(return_value=manifest)
    current = packet()
    current['scene_frame'] = {'frame_id': 'fixture-frame', 'sim_time': 1.0, 'images': []}
    runtime.memory.observe(current, {})
    if cfg.get('semmem'):
        ensure_tree(runtime, current)
    client = RecordingClient()
    brain = TeacherBrain(runtime, client=client)
    await brain.context_controller.add_observation(brain, current, [], first_intro(brain.views))
    await brain._call(current)
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    found[labels[0]][0].unlink()  # the head camera's original is gone: the recovery says so
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    return {'prompt': brain.prompt, 'tool': brain.tool, 'bodies': client.bodies}


def body_text(value, root, names) -> str:
    """The value as compact JSON, the fixture root written <ROOT> (it differs per run; no view emits it), each PNG data URL
    named (Names.url)."""
    text = json.dumps(value, sort_keys=True, separators=(',', ':'))
    text = text.replace(str(Path(root).resolve()), '<ROOT>').replace(str(root), '<ROOT>')
    return PNG_URL.sub(lambda match: names.url(match.group(0)), text)


def composition_digests(root, rows=None, *, mode='names') -> dict:
    """name -> sha256 of each composition's prompt, tool and request bodies (body_text), on views_matrix.composition's
    configuration (validated, frozen, loaded again) with review.teacher.image_downsample_k and the transport of the
    composition; `rows`: a plugins.rows list to compose (candidate tree only)."""
    import views_matrix
    root = Path(root)
    found = {}
    for name, spec in COMPOSITIONS.items():
        base = root / name
        cfg = views_matrix.composition(base / 'config', k=spec.get('k'), rows=rows, api=spec.get('api'))
        value = asyncio.run(_run(base / 'run', cfg, spec['labels']))
        found[name] = _sha(body_text(value, base, Names(base / 'run' / 'names', mode)))
    return found


def aggregate(found: dict) -> str:
    """One sha256 over every case's key and digest, in key order."""
    return _sha(''.join(f'{key}={found[key]}\n' for key in sorted(found)))


def summary(root, *, mode='names'):
    root = Path(root)
    projections = projection_digests(root / 'projections', mode=mode)
    controller = controller_digests(root / 'controller', mode=mode)
    return {'projections': (len(projections), len(set(projections.values())), aggregate(projections)),
            'controller': (len(controller), len(set(controller.values())), aggregate(controller)),
            'compositions': composition_digests(root / 'compositions', mode=mode)}
