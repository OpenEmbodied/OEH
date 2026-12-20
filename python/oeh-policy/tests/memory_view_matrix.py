"""The context.views matrix of the view `spatial-snapshot` (F9): the model-visible bytes of the spatial memory projection,
three ways.

1. projections: the view (oeh_policy.context.memory_context.spatial_context) over synthetic stmem snapshots that hit every
   branch: preferred entity ids, visibility, age and id order, each public field present or not, private fields beside them,
   labels and descriptions over their bounds (and not strings, and not ASCII), label validations, the entity bound, the
   character bound and the defaults;
2. controller: the Consumer, oeh_policy.context.context_controller.BaseContextController.add_legacy_query_reply, over
   memory_query results (a snapshot, an empty one, none, a reply over the character bound), with images or none, with the
   projection off and under three bounds: the text of every packet and error it appends, and the review packet and the result
   afterwards;
3. compositions: the review teacher (TeacherBrain._decide) on review-stmem configurations that were validated, frozen and
   loaded again through the host, whose model answers two memory_query actions (a snapshot, then a current entity with an
   image): the prompt, the tool, every request body and the review packet afterwards.

Imports nothing the trunk before F9 (dd54d703a) lacks, so the same matrix runs on both trees: the digests pinned in
test_memory_context_view_plugin.py were computed on the trunk dd54d703a, where the controller imported memory_context
directly.

    PYTHONPATH=<tree>/python/oeh-*:<tree>/python/oeh-policy/tests python -c \
        'import memory_view_matrix; print(memory_view_matrix.summary("<empty dir>"))'
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

# A 1x1 RGBA PNG, fixed bytes (no encoder runs: the controller registers image items as given).
PNG = ('data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJ'
       'ggg==')
CAMERAS = ('cam_head', 'cam_left_wrist', 'cam_right_wrist')
VISIBILITY = ('visible', 'out_of_view', 'occluded')
PRIVATE = {'geometry_provenance': {'large': 'x' * 300}, 'mask_path': '/private/mask.png', 'truth_pose': [0.1, 0.2, 0.3],
           'embedding': [0.25] * 6}


def _sha(text) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _encoded(value) -> str:
    return json.dumps(value, separators=(',', ':'))


def _entity(index, *, fields='all', visibility=None, age=None, label=None, description=None, validation='absent',
            private=True):
    """One stmem entity as the worker reports it: every public field the projection copies, private fields beside them."""
    entity = {'entity_id': f'e{index}', 'label': f'block {index}', 'camera': CAMERAS[index % 3],
              'detector_label': 'block', 'description_status': 'described', 'identity_status': 'confirmed',
              'lifecycle': 'tracked', 'instruction_mentioned': index % 2 == 0, 'interactable': True,
              'avoid_interaction': index % 5 == 0, 'time': 2.0 + index / 4, 'frame_id': f'frame-{index}',
              'box': {'center': [0.1 * index, 0.2, 0.75], 'size': [0.04, 0.04, 0.04], 'quaternion_wxyz': [1, 0, 0, 0]},
              'model_dimensions': [0.04, 0.04, 0.04],
              'visibility': visibility or VISIBILITY[index % 3], 'motion': 'static',
              'age_s': index * 0.5 if age is None else age, 'velocity_m_s': [0.0, 0.0, 0.0],
              'angular_velocity_rad_s': [0.0, 0.0, 0.0], 'position_uncertainty_m': 0.01 * (index % 4),
              'orientation_ambiguous': index % 3 == 1, 'observed_or_predicted': 'observed', 'evidence': f'frame-{index}',
              'description': f'A red block number {index} on the table.'}
    if fields == 'sparse':
        entity = {key: entity[key] for key in ('entity_id', 'visibility', 'age_s')}
    elif fields == 'no-id':
        entity = {key: value for key, value in entity.items() if key not in ('entity_id', 'age_s')}
    if label is not None:
        entity['label'] = label() if callable(label) else label
    if description is not None:
        entity['description'] = description
    if validation != 'absent':
        entity['label_validation'] = copy.deepcopy(validation)
    if private:
        entity.update(copy.deepcopy(PRIVATE))
    return entity


HEADER = {'snapshot_time': 4.5, 'status': 'ok', 'description_states': {'e0': 'described', 'e1': 'pending'},
          'pending_observations': 2, 'initial_review_status': 'complete', 'perception': {'status': 'ok'}}

SNAPSHOTS = {
    'empty': lambda: {},
    'header-only': lambda: {**copy.deepcopy(HEADER), 'status': 'stale_worker_unavailable'},
    'one': lambda: {**copy.deepcopy(HEADER), 'entities': [_entity(0)]},
    'many': lambda: {**copy.deepcopy(HEADER), 'entities': [_entity(i) for i in range(30)]},
    'sparse': lambda: {'snapshot_time': 1.0, 'entities': [_entity(i, fields='sparse', private=False) for i in range(6)]},
    'no-ids': lambda: {'entities': [_entity(i, fields='no-id') for i in range(4)] + [_entity(9)]},
    'same-order': lambda: {'entities': [_entity(i, visibility='visible', age=1.0) for i in (5, 3, 8, 1)]},
    'long-text': lambda: {**copy.deepcopy(HEADER), 'entities': [
        _entity(0, label='L' * 300, description='D' * 1000), _entity(1, label=7, description=12.5),
        _entity(2, label=None), _entity(3, label='方块 café ' * 30, description='é' * 400),
        {key: value for key, value in _entity(4).items() if key not in ('label', 'description')}]},
    'validation': lambda: {'entities': [
        _entity(0, validation={'valid': True, 'label': 'block', 'reason': 'private reason'}),
        _entity(1, validation={'valid': False}), _entity(2, validation=None), _entity(3, validation={})]},
    'big': lambda: {**copy.deepcopy(HEADER), 'entities': [_entity(i, description='x' * 2000) for i in range(300)]},
}
BOUNDS = {
    'default': {},
    'twelve': {'max_entities': 12, 'max_chars': 24000},
    'two': {'max_entities': 2, 'max_chars': 24000},
    'tight': {'max_entities': 12, 'max_chars': 2000},
    'prefer': {'max_entities': 3, 'max_chars': 24000, 'entity_ids': ['e5', 'e17', 'missing']},
    'prefer-tight': {'max_entities': 8, 'max_chars': 4000, 'entity_ids': ('e0',)},
}


def projection_digests(projection=None) -> dict:
    """key -> sha256 of the compact JSON the view returns; the projection defaults to the module's own function. Each
    snapshot is checked unchanged afterwards (ValueError otherwise): the view never changes what it is given."""
    if projection is None:
        from oeh_policy.context.memory_context import spatial_context as projection
    found = {}
    for snapshot, bound in product(SNAPSHOTS, BOUNDS):
        value = SNAPSHOTS[snapshot]()
        before = copy.deepcopy(value)
        found[f'{snapshot}|{bound}'] = _sha(_encoded(projection(value, **copy.deepcopy(BOUNDS[bound]))))
        if value != before:
            raise ValueError(f'spatial-snapshot changed its argument ({snapshot}|{bound})')
    return found


# --- 2. the Consumer: BaseContextController.add_legacy_query_reply

class _Conversation:
    def __init__(self):
        self.texts = []

    def add_packet(self, text, references, intro=None):
        self.texts.append(('packet', text, references, intro))

    def add_error(self, text):
        self.texts.append(('error', text))


PROJECTIONS = {
    'off': None,
    'twelve': {'max_query_calls': 4, 'context_max_entities': 12, 'context_max_chars': 24000},
    'two-tight': {'max_query_calls': 4, 'context_max_entities': 2, 'context_max_chars': 2000},
    'three': {'max_query_calls': 4, 'context_max_entities': 3, 'context_max_chars': 3000},
}
RESULTS = {
    'snapshot': lambda: {'status': 'ok', 'operation': 'snapshot', 'next_offset': None,
                         'spatial_context': SNAPSHOTS['many']()},
    'snapshot-empty': lambda: {'status': 'ok', 'operation': 'snapshot', 'spatial_context': {}},
    'current': lambda: {'status': 'ok', 'operation': 'current', 'entity': _entity(1, private=False)},
    'oversized': lambda: {'status': 'ok', 'operation': 'trajectory', 'text': 'y' * 30000,
                          'spatial_context': SNAPSHOTS['one']()},
}
IMAGES = {
    'none': lambda: [],
    'one': lambda: [{'type': 'input_image', 'image_url': PNG}],
}


def _controller(root, cfg):
    from oeh_policy.context.context_controller import BaseContextController
    runtime = SimpleNamespace(cfg=cfg, output=Path(root), episode_id='synthetic-memory-view', final_home_steps=None,
                              contract=SimpleNamespace(benchmark='robodojo'), emit=lambda *args: None,
                              method=SimpleNamespace(limits={'student_max_steps': 3}), context_recovery_pending=False)
    return BaseContextController(runtime)


def controller_cases():
    """(key, projection, result, images) for every projection, result and image set."""
    for projection, result, images in product(PROJECTIONS, RESULTS, IMAGES):
        yield (f'{projection}|{result}|{images}', copy.deepcopy(PROJECTIONS[projection]), RESULTS[result](),
               IMAGES[images]())


def controller_digests(root, cfg=None) -> dict:
    """key -> sha256 of what the reply leaves behind: the texts (and image references) appended to the conversation, the
    review packet and the query result."""
    cfg = cfg or {'mode': 'review-stmem', 'review': {'teacher': {}}, 'stmem': {'max_query_calls': 4}}
    found = {}
    for key, projection, result, images in controller_cases():
        controller = _controller(Path(root) / key.replace('|', '-'), copy.deepcopy(cfg))
        brain = SimpleNamespace(conversation=_Conversation(), cfg={})
        packet = {'request_id': 'r', 'decision': 1, 'sim_time_s': 1.25, 'spatial_context': SNAPSHOTS['sparse']()}
        if 'spatial_context' in result:
            packet['spatial_context'] = result['spatial_context']  # as action_executor.dispatch does before the reply
        controller.add_legacy_query_reply(brain, packet, result, images, projection)
        found[key] = _sha(_encoded({'texts': brain.conversation.texts, 'packet': packet, 'result': result}))
    return found


# --- 3. frozen compositions: the teacher's prompt, tool, request bodies and review packet

def composition(root, *, bound=None, api=None, rows=None):
    """A review-stmem configuration (views_matrix's: prompt_matrix's base, the review-stmem template's review and stmem
    blocks) with stmem.context_max_entities / context_max_chars set to `bound` (absent: no projection), validated, frozen
    as a file is and loaded again through the host. `rows`: a plugins.rows list to compose (candidate tree only)."""
    import numpy as np
    import prompt_matrix
    from oeh_policy.contracts import validate_config
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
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
    if bound is not None:
        raw['stmem'].update(context_max_entities=bound[0], context_max_chars=bound[1])
    if api is not None:
        prompt_matrix._codex(raw) if api == 'codex_app_server' else prompt_matrix._api(raw, api)
    if rows is not None:
        raw['plugins'] = {'rows': copy.deepcopy(rows)}
    frozen = json.dumps(validate_config(raw), sort_keys=True)
    return validate_config(json.loads(frozen))


COMPOSITIONS = {
    'bound-12': dict(bound=(12, 24000)),
    'bound-2-tight': dict(bound=(2, 2000)),
    'bound-3-codex': dict(bound=(3, 3000), api='codex_app_server'),
    'unbounded': dict(bound=None),
}


def _answer(index, query):
    return {'output': [{'type': 'function_call', 'name': 'robodojo_execute', 'call_id': f'call-{index}',
                        'arguments': json.dumps({'action': query, 'stmem_working_set': None, 'memory_update': None,
                                                 'memory_query': [], 'semmem_update': None, 'task_binding': None})}]}


QUERIES = ({'kind': 'memory_query', 'operation': 'snapshot', 'entity_id': None, 'text': None, 'start': None, 'end': None},
           {'kind': 'memory_query', 'operation': 'current', 'entity_id': 'e1', 'text': None, 'start': None, 'end': None,
            'include_images': True})


async def _run(root, cfg):
    """The teacher's decision loop on one packet: the observation, a call answered by a snapshot memory_query, a call
    answered by a current memory_query with an image, a third call after which the request is closed."""
    from test_task_tree_runtime import RecordingClient, make_runtime, packet
    from oeh_policy.memory.task_tree_runtime import ensure_tree
    from oeh_policy.teacher import TeacherBrain
    runtime = make_runtime(root)
    runtime.cfg = cfg
    results = [{'status': 'ok', 'operation': 'snapshot', 'next_offset': None, 'spatial_context': SNAPSHOTS['many']()},
               {'status': 'ok', 'operation': 'current', 'entity': _entity(1, private=False),
                '_image_items': [{'type': 'input_image', 'image_url': PNG}]}]

    async def query(request, now):
        return copy.deepcopy(results.pop(0))
    runtime.stmem.query = query
    closed = {'value': False}
    runtime.review.closed = lambda _: closed['value']

    class Client(RecordingClient):
        def create(self, body):
            data, extra = super().create(body)
            if len(self.bodies) >= 3:
                closed['value'] = True
            return data, extra

    client = Client([_answer(1, QUERIES[0]), _answer(2, QUERIES[1])])
    current = packet()
    current['spatial_context'] = SNAPSHOTS['sparse']()
    if cfg.get('semmem'):
        ensure_tree(runtime, current)
    brain = TeacherBrain(runtime, client=client)
    await brain._decide(None, current, [])
    return {'prompt': brain.prompt, 'tool': brain.tool, 'bodies': client.bodies, 'packet': current}


def composition_digests(root, rows=None) -> dict:
    """name -> sha256 of each composition's prompt, tool, request bodies and review packet (views_matrix.body_text: the
    fixture root as <ROOT>, a PNG data URL as its pixels)."""
    import views_matrix
    found = {}
    for name, spec in COMPOSITIONS.items():
        base = Path(root) / name
        cfg = composition(base / 'config', rows=rows, **spec)
        value = asyncio.run(_run(base / 'run', cfg))
        found[name] = _sha(views_matrix.body_text(value, base))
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
