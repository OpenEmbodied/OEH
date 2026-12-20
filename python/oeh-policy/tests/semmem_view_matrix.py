"""The context.views matrix of the semantic memory views (F11): the model-visible bytes of the semantic planning projection
(oeh_policy.context.semmem_context) and the task-tree provenance it feeds, three ways.

1. projections: both functions over synthetic packets, spatial bundles and real TaskTree snapshots that hit every branch.
   evidence_slot (the view `observation-evidence`): an observation id or none, a scene frame with or without its id and its
   time, the spatial bundle given by Memory, by the packet or by neither, entity evidence references that repeat, are empty,
   are not strings or carry no time, integer and missing times, a task tree with or without queues, departed before or
   after the slot. model_context (the view `semantic-snapshot`): the four policy spellings (hierarchical, its task-tree
   alias, base, none), seven tree states (none, fresh, decomposed, prepared, an event recorded, one leaf departed, a
   failed replan, finished), full or not, the partial tree or not, an evidence slot given, empty or computed;
2. consumers: BaseContextController.prepare_turn (two modes, three policies, seven tree states, seven deliveries: the first,
   a restored tree, a requested recovery, an unchanged and a changed revision, a pruned history and a stage-reset seed):
   the text of every packet it appends, the evidence slot it keeps, the task_tree_context events and the prepared delivery;
   and oeh_policy.memory.task_tree_runtime.source (no runtime, a runtime without and with a task tree at four states, an
   evidence slot given or not, five packets): the provenance a task-tree update records;
3. compositions: the review teacher (TeacherBrain._decide) on review-stmem configurations with semmem that were validated,
   frozen and loaded again through the host, whose model decomposes the task, prepares and cites the current leaf, completes
   it and queries the tree, followed by a full recovery: the prompt, the tool, every request body, the review packet, the
   task tree's committed state (every update's source) and the semmem events.

Imports nothing the trunk before F11 (5e5770bd4) lacks, so the same matrix runs on both trees: the digests pinned in
test_semmem_context_view_plugin.py were computed on the trunk 5e5770bd4, where the controller imported semmem_context
directly and task_tree_runtime.source imported it through the memory alias.

    PYTHONPATH=<tree>/python/oeh-*:<tree>/python/oeh-policy/tests python -c \
        'import semmem_view_matrix; print(semmem_view_matrix.summary("<empty dir>"))'
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace


def _sha(text) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _encoded(value) -> str:
    return json.dumps(value, separators=(',', ':'))


def _outcome(call):
    """The value a call returns, or the error it raises (type and text): either is part of what a Consumer sees."""
    try:
        return {'value': call()}
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        return {'error': type(exc).__name__, 'text': str(exc)}


# --- fixtures: spatial bundles, packets, task-tree snapshots

def _entity(index, evidence, time, **fields):
    entity = {'entity_id': f'e{index}', 'label': f'block {index}', 'visibility': 'visible', 'time': time,
              'geometry_provenance': {'private': True}}
    if evidence is not ...:
        entity['evidence'] = evidence
    entity.update(fields)
    return entity


SPATIALS = {
    'absent': None,
    'empty': lambda: {},
    'entities': lambda: {'status': 'ok', 'snapshot_time': 4.0, 'entities': [
        _entity(0, 'frame-1', 1.0), _entity(1, 'frame-2', 2), _entity(2, '', 2.5), _entity(3, 7, 3.0),
        _entity(4, ..., 3.5), _entity(5, 'frame-1', 3.75), _entity(6, 'frame-9', None), _entity(7, 'frame-8', 'late'),
        _entity(8, 'image-3', 4.0)]},
    'stale': lambda: {'status': 'stale_worker_unavailable', 'entities': []},
    'no-status': lambda: {'entities': [_entity(0, 'frame-5', 0.5)]},
}

PACKETS = {
    'full': lambda: {'request_id': 'r', 'decision': 3, 'observation_id': 'image-3', 'sim_time_s': 4.5, 'native_step': 12,
                     'instruction': 'sort the blocks', 'scene_frame': {'frame_id': 'frame-3', 'sim_time': 4.25}},
    'no-observation': lambda: {'request_id': 'r', 'sim_time_s': 4.5, 'instruction': 'sort the blocks',
                               'scene_frame': {'frame_id': 'frame-3', 'sim_time': 4.25}},
    'no-frame': lambda: {'request_id': 'r', 'observation_id': 'image-3', 'sim_time_s': 4.5, 'native_step': 12,
                         'instruction': 'sort the blocks'},
    'frame-no-time': lambda: {'request_id': 'r', 'observation_id': 'image-3', 'sim_time_s': 4.5,
                              'instruction': 'sort the blocks', 'scene_frame': {'frame_id': 'frame-3'}},
    'frame-no-id': lambda: {'request_id': 'r', 'observation_id': 'image-3', 'sim_time_s': 4.5,
                            'instruction': 'sort the blocks', 'scene_frame': {'sim_time': 4.25}},
    'no-times': lambda: {'request_id': 'r', 'observation_id': 'image-3', 'instruction': 'sort the blocks',
                         'scene_frame': {'frame_id': 'frame-3'}},
    'integer-times': lambda: {'request_id': 'r', 'observation_id': 'image-3', 'sim_time_s': 5, 'native_step': 0,
                              'instruction': 'sort the blocks', 'scene_frame': {'frame_id': 'frame-3', 'sim_time': 5}},
    'repeated-refs': lambda: {'request_id': 'r', 'observation_id': 'frame-1', 'sim_time_s': 4.5,
                              'instruction': 'sort the blocks', 'scene_frame': {'frame_id': 'frame-1', 'sim_time': 1.5}},
}


def _goal(text, leaf=None):
    return {'subgoal': text, 'is_leaf': leaf, 'achievement_condition': 'visible result' if leaf else None,
            'required_evidence': ['current vision'] if leaf else [], 'spec_refs': []}


# Each state is the previous one plus one update (operations, sim time, native step); its source supplies one current
# observation (image-<time>) owned by the current node, as task_tree_runtime.source would.
UPDATES = (
    ('decomposed', [{'operation': 'decompose', 'node_id': 'current', 'children': [_goal('pick A'), _goal('place B', True)]}],
     1, 3),
    ('prepared', [{'operation': 'prepare', 'node_id': 'current', 'achievement_condition': 'A is held',
                   'required_evidence': ['wrist view']}], 2, 6),
    ('event', [{'operation': 'record_event', 'node_id': 'current', 'summary': 'gripper closed on A',
                'evidence_refs': ['image-3']}], 3, 9),
    ('departed', [{'operation': 'complete', 'node_id': 'current', 'reason': 'A is held', 'evidence_refs': ['image-5']}],
     5, 12),
    ('replanned', [{'operation': 'replan', 'node_id': 'current', 'levels': 1,
                    'histories': [{'history': 'B fell', 'reason': 'occluded'}], 'children': [_goal('retry B', True)]}],
     5.5, 15),
    ('finished', [{'operation': 'complete', 'node_id': 'current', 'reason': 'done', 'evidence_refs': ['image-6']}], 6, 18),
)
TREE_STATES = ('fresh',) + tuple(name for name, *_ in UPDATES)


def _source(tree, time, step):
    ref = f'image-{time:g}'
    return {'call_id': f'call-{time:g}', 'observation_id': ref, 'request_id': f'r-{time:g}', 'sim_time_s': float(time),
            'native_step': step, 'evidence_time': float(time), 'available_evidence_refs': [ref],
            'evidence_reference_times': {ref: float(time)}, 'evidence_owner': tree.current_id,
            'observation_time_s': float(time)}


def task_trees(root, upto=None):
    """name -> a live TaskTree at each planning state (TREE_STATES), each in its own directory under `root`."""
    from oeh_policy.memory.task_tree import TaskTree
    found = {}
    for index, name in enumerate(TREE_STATES):
        tree = TaskTree(Path(root) / name, episode_id='episode-f11', instruction='sort the blocks', start_time_s=0.5,
                        start_native_step=0)
        for update_id, (_, operations, time, step) in enumerate(UPDATES[:index]):
            tree.update({'update_id': f'u{update_id}', 'expected_revision': tree.revision,
                         'operations': copy.deepcopy(operations)}, source=_source(tree, time, step))
        found[name] = tree
        if name == upto:
            break
    return found


def snapshots(root) -> dict:
    """name -> the committed snapshot of each tree state (what Memory's fetch hands Context as `semantic`)."""
    return {name: tree.read_snapshot()['snapshot'] for name, tree in task_trees(root).items()}


# Synthetic tree fragments: evidence_slot reads only last_departure_time and the queues.
FRAGMENTS = {
    'departed-before': {'last_departure_time': 3.0, 'queues': [{'node_ids': ['task-7', 'task-8']}]},
    'departed-after': {'last_departure_time': 9.0, 'queues': [{'node_ids': ['task-7']}]},
    'no-queues': {'last_departure_time': None, 'queues': []},
}


# --- 1. the projections

FETCHES = ('none', 'packet-spatial', 'fetched-spatial', 'fetched-empty-spatial')
POLICIES = {
    'hierarchical': {'policy': 'hierarchical-policy', 'max_depth': 5},
    'task-tree': {'policy': 'task-tree'},
    'base': {'policy': 'base-policy'},
    'none': None,
}
OPTIONS = {
    'default': {},
    'full': {'full': True},
    'no-partial': {'include_partial': False},
    'full-no-partial': {'full': True, 'include_partial': False},
    'evidence': {'evidence': {'source': 'stmem_context_delivery', 'provided_at': 2.0, 'available_refs': ['image-2'],
                              'owner_node_id': 'task-1', 'reference_times_s': {'image-2': 2.0}, 'status': 'ok'}},
    'evidence-empty': {'evidence': {}},
}


def _runtime(policy):
    cfg = {'mode': 'review-stmem'}
    if policy is not None:
        cfg['semmem'] = copy.deepcopy(policy)
    return SimpleNamespace(cfg=cfg, episode_id='episode-f11')


def _fetched(kind, packet, spatial, tree):
    if kind == 'none':
        return None
    fetched = {'semantic': copy.deepcopy(tree)}
    if kind == 'packet-spatial':
        packet['spatial_context'] = spatial
    elif kind == 'fetched-spatial':
        packet['spatial_context'] = SPATIALS['no-status']()
        fetched['spatial'] = spatial
    else:
        packet['spatial_context'] = spatial
        fetched['spatial'] = {}
    return fetched


def projection_digests(root, observation_evidence=None, semantic_snapshot=None) -> dict:
    """key -> sha256 of the compact JSON each view returns (or the error it raises); the projections default to the module's
    own functions. Each argument is checked unchanged afterwards (ValueError otherwise): the views never change what they
    are given."""
    if observation_evidence is None or semantic_snapshot is None:
        from oeh_policy.context import semmem_context
        observation_evidence = observation_evidence or semmem_context.evidence_slot
        semantic_snapshot = semantic_snapshot or semmem_context.model_context
    trees = {'no-tree': None, **snapshots(Path(root) / 'trees'), **FRAGMENTS}
    found = {}

    def run(key, call, *arguments):
        before = copy.deepcopy(arguments)
        found[key] = _sha(_encoded(_outcome(call)))
        if arguments != before:
            raise ValueError(f'{key} changed its argument')

    for packet, spatial, fetch, tree in product(PACKETS, SPATIALS, FETCHES, trees):
        if fetch == 'none' and (spatial != 'entities' or tree != 'no-tree'):
            continue  # without a fetched bundle neither the spatial source nor the tree is read
        value = PACKETS[packet]()
        bundle = None if SPATIALS[spatial] is None else SPATIALS[spatial]()
        fetched = _fetched(fetch, value, bundle, trees[tree])
        runtime = _runtime(POLICIES['hierarchical'])
        run(f'observation-evidence|{packet}|{spatial}|{fetch}|{tree}',
            lambda: observation_evidence(runtime, value, fetched=fetched), value, fetched)
    model_trees = ['no-tree', *TREE_STATES]
    for policy, packet, tree, option in product(POLICIES, ('full', 'no-frame', 'no-times', 'integer-times'), model_trees,
                                                OPTIONS):
        value = PACKETS[packet]()
        fetched = _fetched('fetched-spatial', value, SPATIALS['entities'](), trees[tree])
        runtime = _runtime(POLICIES[policy])
        options = copy.deepcopy(OPTIONS[option])
        run(f'semantic-snapshot|{policy}|{packet}|{tree}|{option}',
            lambda: semantic_snapshot(runtime, value, fetched=fetched, **options), value, fetched, options)
    # Without `fetched` (None): the view computes the slot from the packet alone and shows no tree.
    for policy, packet in product(POLICIES, PACKETS):
        value = {**PACKETS[packet](), 'spatial_context': SPATIALS['entities']()}
        runtime = _runtime(POLICIES[policy])
        run(f'semantic-snapshot|{policy}|{packet}|unfetched', lambda: semantic_snapshot(runtime, value), value)
    return found


# --- 2. the Consumers: BaseContextController.prepare_turn and task_tree_runtime.source

class _Conversation:
    def __init__(self):
        self.texts = []

    def add_packet(self, text, references, intro=None):
        self.texts.append(('packet', text, intro))

    def add_error(self, text):
        self.texts.append(('error', text))


class _Fetcher:
    def __init__(self, fetched):
        self.fetched = fetched

    async def fetch(self, request_id):
        return copy.deepcopy(self.fetched)


CONTROLLER_MODES = ('review-stmem', 'planner')
CONTROLLER_POLICIES = ('hierarchical', 'task-tree', 'base')
DELIVERIES = ('first', 'restored', 'recovery', 'unchanged', 'changed', 'pruned', 'seed')


def _turn(packet, tree, *, restored=False):
    """What Memory's fetch hands the controller for one decision: the framework packet, its scene frame, the spatial and
    semantic snapshots."""
    framework = {key: value for key, value in packet.items() if key != 'scene_frame'}
    framework['spatial_context'] = SPATIALS['no-status']()
    scene = packet.get('scene_frame')
    return {'packet': framework, 'scene_frame': {'snapshot': copy.deepcopy(scene)} if scene else None,
            'semantic': copy.deepcopy(tree), 'semantic_restored': restored, 'spatial': SPATIALS['entities'](),
            'task_background': {'task_context': {'task': 'sort'}}, 'machine_state': {'left_ee_pose': [0.2, 0.1, 0.5]},
            'modules': {}}


def _controller(root, cfg, fetched, events):
    from oeh_policy.context.context_controller import BaseContextController
    runtime = SimpleNamespace(cfg=cfg, output=Path(root), episode_id='synthetic-semmem-view', final_home_steps=None,
                              contract=SimpleNamespace(benchmark='robodojo'), emit=lambda *args: events.append(args),
                              method=SimpleNamespace(limits={'student_max_steps': 3}), context_recovery_pending=False)
    controller = BaseContextController(runtime)
    controller.fetcher = _Fetcher(fetched)
    controller._scene_images = lambda fetched: ([], [], [])  # frame-manifest is F10's: no images here
    return controller


async def _prepare_cfg(root, cfg, tree, delivery):
    """One prepare_turn under `cfg` on the packet PACKETS['full'] with the semantic snapshot `tree`, delivered as `delivery`
    says: the packet texts, the evidence slot kept, the prepared delivery, the events, the recovery gate, or the error."""
    events = []
    packet = PACKETS['full']()
    fetched = _turn(packet, tree, restored=delivery == 'restored')
    controller = _controller(root, cfg, fetched, events)
    revision = tree['revision'] if tree else None
    if delivery == 'recovery':
        controller.requires_recovery = True
    elif delivery == 'unchanged':
        controller.delivered_revision = revision
    elif delivery == 'changed':
        controller.delivered_revision = -1 if revision is None else revision - 1
    elif delivery == 'seed':
        controller.requires_recovery = True
        controller._seed_plan_snapshot = copy.deepcopy(tree)
    brain = SimpleNamespace(conversation=_Conversation(), cfg={}, working_set=None)
    outcome = {}
    try:
        await controller.prepare_turn(brain, packet, pruned=delivery == 'pruned' or None)
    except (ValueError, TypeError, KeyError) as exc:
        outcome['error'] = [type(exc).__name__, str(exc)]
    return {'texts': brain.conversation.texts, 'evidence': controller.evidence, 'prepared': controller.prepared_delivery,
            'events': [list(event) for event in events], 'recovery_pending': controller.runtime.context_recovery_pending,
            **outcome}


async def _prepare(root, mode, policy, tree, delivery):
    cfg = {'mode': mode, 'review': {'teacher': {}}, 'semmem': copy.deepcopy(POLICIES[policy])}
    return await _prepare_cfg(root, cfg, tree, delivery)


def controller_cases():
    """(key, mode, policy, tree state, delivery) for both modes, three policy spellings, every tree state and delivery."""
    for mode, policy, tree, delivery in product(CONTROLLER_MODES, CONTROLLER_POLICIES, ('no-tree', *TREE_STATES),
                                                DELIVERIES):
        yield f'{mode}|{policy}|{tree}|{delivery}', mode, policy, tree, delivery


SOURCE_PACKETS = {
    'full': lambda: {**PACKETS['full'](), 'spatial_context': SPATIALS['entities']()},
    'no-spatial': lambda: PACKETS['full'](),
    'no-observation': lambda: {**PACKETS['no-observation'](), 'native_step': 4, 'spatial_context': SPATIALS['stale']()},
    'negative-step': lambda: {**PACKETS['full'](), 'native_step': -1},
    'bool-step': lambda: {**PACKETS['full'](), 'native_step': True},
}
SOURCE_RUNTIMES = ('none', 'no-tree', 'fresh', 'prepared', 'departed', 'finished')
SOURCE_EVIDENCE = {
    'computed': None,
    'given': {'provided_at': 2.0, 'available_refs': ['image-2'], 'owner_node_id': 'task-1', 'observation_time_s': 2.0,
              'reference_times_s': {'image-2': 2.0}},
    'given-without-times': {'provided_at': None, 'available_refs': [], 'owner_node_id': None},
}


def source_digests(root, cfg=None) -> dict:
    """key -> sha256 of the provenance task_tree_runtime.source returns (or the error it raises)."""
    from oeh_policy.memory.task_tree_runtime import source
    cfg = cfg or {'mode': 'review-stmem', 'review': {'teacher': {}}, 'semmem': {'policy': 'hierarchical-policy'}}
    trees = task_trees(Path(root) / 'trees')
    found = {}
    for kind, packet, evidence in product(SOURCE_RUNTIMES, SOURCE_PACKETS, SOURCE_EVIDENCE):
        runtime = None
        if kind != 'none':
            runtime = SimpleNamespace(cfg=copy.deepcopy(cfg), task_tree=None if kind == 'no-tree' else trees[kind])
        value = SOURCE_PACKETS[packet]()
        given = copy.deepcopy(SOURCE_EVIDENCE[evidence])
        before = copy.deepcopy((value, given))
        found[f'{kind}|{packet}|{evidence}'] = _sha(_encoded(_outcome(lambda: source(value, 'call-9', runtime, given))))
        if (value, given) != before:
            raise ValueError(f'source changed its argument ({kind}|{packet}|{evidence})')
    return found


def controller_digests(root) -> dict:
    """key -> sha256 of what prepare_turn leaves behind (controller_cases), and `source|...` for every source case."""
    trees = {'no-tree': None, **snapshots(Path(root) / 'trees')}
    found = {}
    for key, mode, policy, tree, delivery in controller_cases():
        value = asyncio.run(_prepare(Path(root) / key.replace('|', '-'), mode, policy, trees[tree], delivery))
        found[key] = _sha(_encoded(value))
    for key, digest in source_digests(Path(root) / 'source').items():
        found[f'source|{key}'] = digest
    return found


# --- 3. frozen compositions: the teacher's prompt, tool, request bodies, review packet and task tree

def composition(root, *, policy='hierarchical', api=None, bounded=False, rows=None):
    """A review-stmem configuration with semmem (views_matrix's: prompt_matrix's base, the review-stmem template's review
    and stmem blocks), validated, frozen as a file is and loaded again through the host. `rows`: a plugins.rows list to
    compose (candidate tree only). `bounded`: the teacher's input_context bounds (the compact delivery)."""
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
    raw.update(mode='review-stmem', stmem=copy.deepcopy(template['stmem']), kernel=str(kernel),
               semmem=copy.deepcopy(POLICIES[policy]))
    if bounded:
        raw['review']['teacher']['input_context'] = {'main_call_input_limit': 50000, 'main_call_limit': 40}
    raw['review'].update({key: value for key, value in template['review'].items() if key != 'teacher'})
    raw['stmem']['calibration_file'] = str(calibration)
    if api is not None:
        prompt_matrix._codex(raw) if api == 'codex_app_server' else prompt_matrix._api(raw, api)
    if rows is not None:
        raw['plugins'] = {'rows': copy.deepcopy(rows)}
    frozen = json.dumps(validate_config(raw), sort_keys=True)
    return validate_config(json.loads(frozen))


COMPOSITIONS = {
    'hierarchical': dict(policy='hierarchical'),
    'hierarchical-codex': dict(policy='hierarchical', api='codex_app_server'),
    'hierarchical-bounded': dict(policy='hierarchical', bounded=True),
    'base': dict(policy='base'),
}


def _answer(index, *, update=None, query=None):
    envelope = {'action': None, 'stmem_working_set': None, 'memory_update': None,
                'memory_query': [{'query_id': f'tree-{index}', 'query': query}] if query else [],
                'semmem_update': update, 'task_binding': None}
    return {'output': [{'type': 'function_call', 'name': 'robodojo_execute', 'call_id': f'call-{index}',
                        'arguments': json.dumps(envelope)}]}


def _update(update_id, revision, *operations):
    return {'update_id': update_id, 'expected_revision': revision, 'operations': list(operations)}


# The model's answers (two adjunct-only rounds, the most the review allows before an action): decompose the task and ask
# for the root's children; then, in one update on the new current leaf, prepare it, record an event citing the supplied
# observation and complete it citing the same observation. Each update's source is task_tree_runtime.source over the
# evidence slot the controller delivered with that call (the tree keeps it on the nodes it creates or changes). The third
# call gets the recording client's default answer (a subtree query), refused: the adjunct rounds are spent.
ANSWERS = (
    lambda: _answer(1, update=_update('u1', 0, {'operation': 'decompose', 'node_id': 'current', 'children': [
        _goal('pick A'), _goal('place B', True)]}), query={'kind': 'task_tree_query', 'operation': 'children',
                                                          'node_id': 'task-0'}),
    lambda: _answer(2, update=_update(
        'u2', 1, {'operation': 'prepare', 'node_id': 'current', 'achievement_condition': 'A is held',
                  'required_evidence': ['head view']},
        {'operation': 'record_event', 'node_id': 'current', 'summary': 'gripper closed on A', 'evidence_refs': ['image-1']},
        {'operation': 'complete', 'node_id': 'current', 'reason': 'A is held', 'evidence_refs': ['image-1']}),
        query={'kind': 'task_tree_query', 'operation': 'chain', 'node_id': 'task-2'}),
)
SEMMEM_EVENTS = ('task_tree_context', 'semmem_update')


async def _run(root, cfg):
    """The teacher's decision loop on one packet (the observation, two calls answered by ANSWERS, the request closed after
    the third), then a full recovery call."""
    from test_task_tree_runtime import RecordingClient, make_runtime, packet, seed_scene
    from oeh_policy.teacher import TeacherBrain
    runtime = make_runtime(root)
    runtime.cfg = cfg
    current, _ = seed_scene(runtime, packet(), count=1)
    closed = {'value': False}
    runtime.review.closed = lambda _: closed['value']

    class Client(RecordingClient):
        def create(self, body):
            data, extra = super().create(body)
            if len(self.bodies) >= len(ANSWERS) + 1:
                closed['value'] = True
            return data, extra

    client = Client([answer() for answer in ANSWERS])
    brain = TeacherBrain(runtime, client=client)
    await brain._decide(None, current, [])
    brain.context_controller.requires_recovery = True
    await brain._call(current)
    tree = getattr(runtime, 'task_tree', None)
    return {'prompt': brain.prompt, 'tool': brain.tool, 'bodies': client.bodies, 'packet': current,
            'tree': tree.read_snapshot()['snapshot'] if tree is not None else None,
            'events': [list(event) for event in runtime.events if event[0] in SEMMEM_EVENTS]}


def composition_values(root, rows=None) -> dict:
    found = {}
    for name, spec in COMPOSITIONS.items():
        base = Path(root) / name
        cfg = composition(base / 'config', rows=rows, **spec)
        found[name] = (base, asyncio.run(_run(base / 'run', cfg)))
    return found


def composition_digests(root, rows=None) -> dict:
    """name -> sha256 of each composition's prompt, tool, request bodies, review packet, task tree and semmem events
    (views_matrix.body_text: the fixture root as <ROOT>, a PNG data URL as its pixels)."""
    import views_matrix
    return {name: _sha(views_matrix.body_text(value, base)) for name, (base, value) in composition_values(root, rows).items()}


def aggregate(found: dict) -> str:
    """One sha256 over every case's key and digest, in key order."""
    return _sha(''.join(f'{key}={found[key]}\n' for key in sorted(found)))


def summary(root):
    root = Path(root)
    projections = projection_digests(root / 'projections')
    controller = controller_digests(root / 'controller')
    return {'projections': (len(projections), len(set(projections.values())), aggregate(projections)),
            'controller': (len(controller), len(set(controller.values())), aggregate(controller)),
            'compositions': composition_digests(root / 'compositions')}
