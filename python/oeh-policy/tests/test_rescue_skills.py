"""Review ladder L3: the skill surface's primitives on the rescue cell's api (oeh_policy.rescue_skills, L3/skill-merge.md)."""
import ast
import copy
import json
import math
import os
from pathlib import Path
import resource
import time
import types

import numpy as np
import pytest

from oeh_policy import rescue_locate, rescue_skills, review_rescue_cell as rescue_cell
from oeh_policy.code_execution import planner_cells
from oeh_policy.code_execution.planner_cells import PlannerCells, RESCUE_LOCATE_METHODS, RESCUE_METHODS
from oeh_policy.contracts import digest, validate_review
from oeh_policy.review import quat_mul, _unit
from oeh_policy.rescue_skills import SkillMethods, geom
from oeh_policy.runtime import Runtime
from oeh_policy.sim_truth import SimTruthProbe, tool_center, validate_sim_truth

from test_review_replay import REFERENCE, REFERENCE_DIGEST
from test_review_mode import ChunkBackend, FakeTeacher, review_config
from test_review_rescue_cell import GUARD, events_of, payloads, rescue, student
from test_rescue_auto import run_with_truth

KERNEL = pytest.mark.skipif(not os.environ.get('OEH_TEST_KERNEL'), reason='real kernel must be built explicitly')
LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
SKILLS_ON = {'enabled': True, 'primitives': ['move_to', 'regrasp', 'box_approach'], 'truth_in_cell': False,
             'model_cells': False}
TRUTH = {'objects': ['car', 'box'], 'scene': True}
VALID = {**REFERENCE, 'rescue_cell': True, 'judgement': True, 'guard': GUARD, 'sim_truth': TRUTH, 'rescue_skills': SKILLS_ON}
NEW_NAMES = ('move_to', 'truth', 'regrasp', 'box_approach')


def cfg(**skills):
    return {'review': {'rescue_skills': {**SKILLS_ON, **skills}}}


# -- the key absent: nothing differs -----------------------------------------------------------------------------------

def test_without_the_key_the_review_block_and_its_hash_are_unchanged():
    assert digest(validate_review(REFERENCE)) == REFERENCE_DIGEST
    assert 'rescue_skills' not in validate_review(REFERENCE)


def test_without_the_key_the_api_namespace_is_todays():
    public = {name for name in dir(planner_cells._RescueApi) if not name.startswith('_')}
    assert public == {'public_state', 'state', 'eef_target', 'hold', 'locate'}
    assert RESCUE_METHODS == frozenset(('state', 'eef_target', 'hold'))
    assert RESCUE_LOCATE_METHODS == frozenset(('state', 'eef_target', 'hold', 'locate'))
    for review in ({}, {'rescue_skills': {'enabled': False}}):
        config = {'review': review}
        assert rescue_cell._model_methods(config) is RESCUE_METHODS and not rescue_skills.for_model(config)
        assert rescue_skills.config(config) is None
    for name in NEW_NAMES:
        with pytest.raises(ValueError, match='unsupported cell attribute'):
            rescue_cell.check_source(f'def rescue(api):\n    return api.{name}\n', rescue_cell._methods({'review': {}}))


@KERNEL  # the worker's RLIMIT_AS is refused on macOS
def test_without_the_key_a_worker_is_built_as_it_was(tmp_path):
    cells = PlannerCells(tmp_path / 'worker', enabled=True, methods=RESCUE_METHODS)
    try:
        assert cells.methods is RESCUE_METHODS and cells.source_methods is RESCUE_METHODS
        cells.submit('c', 'result = robot.state()\n')
        assert wait_message(cells)['method'] == 'state'
    finally:
        cells.close()


def test_without_scene_the_truth_spec_and_the_read_are_todays():
    assert validate_sim_truth({'objects': ['a']}) == {'objects': ['a']}
    assert validate_sim_truth({'objects': ['a'], 'scene': False}) == {'objects': ['a']}
    with pytest.raises(ValueError, match='takes exactly'):
        validate_sim_truth({'objects': ['a'], 'other': 1})
    with pytest.raises(ValueError, match='scene must be boolean'):
        validate_sim_truth({'objects': ['a'], 'scene': 1})


def test_program_cells_without_skills_keep_their_templates():
    from oeh_policy.rescue_auto import RescueAuto
    auto = RescueAuto.__new__(RescueAuto)
    auto.skills = frozenset()
    assert auto._program('regrasp') == 'regrasp' and auto._program('prerelease') == 'prerelease'
    auto.skills = frozenset(('regrasp',))
    assert auto._program('regrasp') == 'skill_regrasp' and auto._program('prerelease') == 'prerelease'
    auto.skills = frozenset(('box_approach',))
    assert auto._program('prerelease') == 'skill_box_approach' and auto._program('regrip') == 'regrip'


# -- configuration -----------------------------------------------------------------------------------------------------

def test_validate_rescue_skills_and_its_needs():
    assert validate_review(VALID)['rescue_skills'] == SKILLS_ON
    assert validate_review({**VALID, 'rescue_skills': {'enabled': False}})['rescue_skills']['enabled'] is False
    for review, message in (
            ({**VALID, 'rescue_skills': {'primitives': []}}, 'with enabled'),
            ({**VALID, 'rescue_skills': {'enabled': 1}}, 'enabled must be boolean'),
            ({**VALID, 'rescue_skills': {'enabled': True, 'x': 1}}, 'takes'),
            ({**VALID, 'rescue_skills': {'enabled': True}}, 'must not be empty'),
            ({**VALID, 'rescue_skills': {**SKILLS_ON, 'primitives': ['push_to']}}, 'distinct names'),
            ({**VALID, 'rescue_skills': {**SKILLS_ON, 'model_cells': 1}}, 'model_cells must be boolean'),
            ({**VALID, 'rescue_skills': {**SKILLS_ON, 'pose_provider': 'perception'}}, 'pose_provider must be one of'),
            ({**VALID, 'rescue_cell': False}, 'rescue_cell'),
            ({**VALID, 'sim_truth': {'objects': ['car']}}, 'scene: true'),
            ({**VALID, 'guard': {'enforce': True, 'hold_grip': True, 'grip_note': True}}, 'even_eef')):
        with pytest.raises(ValueError, match=message):
            validate_review(review)


def test_pose_provider_is_copied_only_when_written():
    assert 'pose_provider' not in validate_review(VALID)['rescue_skills']
    written = {**VALID, 'rescue_skills': {**SKILLS_ON, 'pose_provider': 'truth'}}
    assert validate_review(written)['rescue_skills']['pose_provider'] == 'truth'


def test_grip_drag_is_there_only_when_listed():
    assert 'grip_drag' not in rescue_cell._model_methods(cfg(model_cells=True))
    assert 'grip_drag' in rescue_cell._model_methods(cfg(model_cells=True, primitives=['move_to', 'grip_drag']))
    assert rescue_skills.tool_text(cfg(model_cells=True)) == rescue_skills.TOOL_TEXT
    assert 'api.grip_drag' in rescue_skills.tool_text(cfg(model_cells=True, primitives=['grip_drag']))
    assert rescue_skills.cell_row_limit(cfg(model_cells=True, primitives=['grip_drag']), 32) == (300, 400)


def test_a_skill_reads_only_through_poses():
    tree = ast.parse(Path(rescue_skills.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == 'SkillMethods':
            for item in node.body:
                if not (isinstance(item, ast.FunctionDef) and item.name == 'truth'):
                    assert not [sub for sub in ast.walk(item) if isinstance(sub, ast.Attribute) and sub.attr == 'truth']
        elif isinstance(node, ast.FunctionDef) and node.name.startswith(('_regrasp', '_box', '_gd')):
            assert not [sub for sub in ast.walk(node) if isinstance(sub, ast.Attribute) and sub.attr == 'truth'], node.name


def test_rows_widen_only_when_a_model_cell_can_call_the_primitives():
    assert rescue_skills.cell_row_limit({'review': {}}, 32) == (1, 32)
    assert rescue_skills.cell_row_limit(cfg(), 32) == (1, 32)
    assert rescue_skills.cell_row_limit(cfg(model_cells=True), 32) == (80, 400)
    assert rescue_skills.cell_row_limit(cfg(model_cells=True, primitives=['move_to']), 32) == (1, 400)
    good = {'mode': 'review', 'review': {'rescue_cell': True, 'judgement': True, 'guard': GUARD,
                                         'rescue_skills': {**SKILLS_ON, 'model_cells': True}, 'rescue_cell_rows': 80}}
    rescue_cell.validate_config(good)
    with pytest.raises(ValueError, match=r'80\.\.400'):
        rescue_cell.validate_config({**good, 'review': {**good['review'], 'rescue_cell_rows': 32}})
    with pytest.raises(ValueError, match=r'1\.\.32'):
        rescue_cell.validate_config({**good, 'review': {**good['review'], 'rescue_cell_rows': 80,
                                                        'rescue_skills': SKILLS_ON}})


def test_the_model_sees_the_names_only_when_opened():
    assert rescue_cell._model_methods(cfg()) is RESCUE_METHODS
    opened = rescue_cell._model_methods(cfg(model_cells=True))
    assert {'move_to', 'regrasp', 'box_approach'} <= opened and 'truth' not in opened
    assert 'truth' in rescue_cell._model_methods(cfg(model_cells=True, truth_in_cell=True))
    assert 'regrasp' not in rescue_cell._model_methods(cfg(model_cells=True, primitives=['move_to']))
    assert 'truth' in rescue_skills.source_methods(cfg(), False)  # a program cell's code is the harness's own
    for name in ('_eef', '_chain', '_call'):
        with pytest.raises(ValueError, match='private'):
            rescue_cell.check_source(f'def rescue(api):\n    return api.{name}\n', opened)
    for name in ('skill_eef', 'templates', 'limits'):
        with pytest.raises(ValueError, match='unsupported cell attribute'):
            rescue_cell.check_source(f'def rescue(api):\n    return api.{name}\n', opened)


def test_the_tool_text_appears_only_when_opened():
    def tool():
        return {'parameters': {'properties': {
            'mode': {'enum': ['student']}, 'steps': {}, 'judgement': {}}, 'required': []}}
    base = {'review': {'rescue_cell': True}}
    closed = rescue_cell.decorate_tool(tool(), {**base})
    assert 'move_to' not in json.dumps(closed)
    closed = rescue_cell.decorate_tool(tool(), {'review': {**base['review'], 'rescue_skills': SKILLS_ON}})
    assert 'move_to' not in json.dumps(closed)
    opened = rescue_cell.decorate_tool(tool(), {'review': {**base['review'], 'rescue_skills': {**SKILLS_ON, 'model_cells': True}}})
    assert 'move_to' in json.dumps(opened)


# -- the primitives over a scripted host -------------------------------------------------------------------------------

class World:
    """An ideal tracker and a car that lies still until the gripper closes on it, then follows the link."""

    def __init__(self, car_rest=None, held=False, budget=400):
        self.pose = {'left': [0.2, 0.1, 0.5, 1.0, 0.0, 0.0, 0.0], 'right': [0.2, -0.1, 0.5, 1.0, 0.0, 0.0, 0.0]}
        self.grip = {'left': 1.0, 'right': 0.5 if held else 1.0}
        self.car_rest = car_rest or {'pos': [0.45, -0.1, 0.3], 'quat': [1.0, 0.0, 0.0, 0.0]}
        self.car = copy.deepcopy(self.car_rest)
        self.attached = None
        self.step, self.budget, self.used = 0, budget, 0
        self.calls = []
        self.records = []
        self.box_center = [0.3, -0.1, 0.35]
        self.inside = False
        self.refuse = None
        self.blocked = ()  # arms that do not move (skill_eef2)

    def _tick(self, rows):
        self.step += rows
        self.used += rows
        link, quat = self.pose['right'][:3], self.pose['right'][3:]
        if self.grip['right'] <= 0.75:
            if self.attached is None and math.dist(self.car['pos'], tool_center({'pos': link, 'quat': quat})) < 0.12:
                self.attached = np.linalg.inv(geom.rot(quat)) @ (np.asarray(self.car['pos']) - np.asarray(link))
            if self.attached is not None:
                self.car['pos'] = (geom.rot(quat) @ self.attached + np.asarray(link)).tolist()
        else:
            if self.attached is not None:
                self.inside = math.dist(self.car['pos'][:2], self.box_center[:2]) < 0.05
            self.attached = None

    def truth(self):
        tcp = 'is_pointA_in_B_functional_bbox(label_A=car, label_B=box, B_functional_tag=box_bottom)'
        return {'native_step': self.step,
                'objects': {'car': {**copy.deepcopy(self.car), 'qualifies': self.inside, 'checks': {tcp: self.inside}},
                            'box': {'pos': self.box_center, 'quat': [1.0, 0.0, 0.0, 0.0]}},
                'arms': {arm: {'pos': self.pose[arm][:3], 'quat': self.pose[arm][3:], 'opening': self.grip[arm]}
                         for arm in self.pose},
                'scene': {'rest': {'car': self.car_rest, 'box': {'pos': self.box_center, 'quat': [1.0, 0.0, 0.0, 0.0]}},
                          'box': {'center': self.box_center, 'bottom_z': self.box_center[2], 'top_z': self.box_center[2] + 0.18,
                                  'lid_dir': None}}}

    def state(self):
        return {'native_step': self.step, 'remaining_rows': self.budget - self.used,
                'eef': {arm: {'position': self.pose[arm][:3], 'quaternion_wxyz': self.pose[arm][3:],
                              'gripper_command': self.grip[arm], 'gripper_opening': self.grip[arm]} for arm in self.pose}}

    def rpc(self, method, params):
        self.calls.append((method, copy.deepcopy(params)))
        if method in ('truth', 'poses'):
            return self.truth()
        if method == 'state':
            return self.state()
        if method == 'skill_record':
            self.records.append(params)
            return {'recorded': True}
        if self.refuse and self.refuse(method, params):
            raise RuntimeError('primitive not completed: refused')
        if method == 'skill_eef':
            distance = math.dist(self.pose[params['arm']][:3], params['position'])
            assert distance <= 0.05 + 1e-6 and params['steps'] <= 5 and distance / params['steps'] <= 0.02 + 1e-6
            self.pose[params['arm']] = [*params['position'], *params['quaternion_wxyz']]
        if method == 'skill_eef2':
            for arm_, pose in params['targets'].items():
                distance = math.dist(self.pose[arm_][:3], pose['position'])
                assert distance <= 0.05 + 1e-6 and params['steps'] <= 5 and distance / params['steps'] <= 0.02 + 1e-6
                if not (self.blocked and arm_ in self.blocked):
                    self.pose[arm_] = [*pose['position'], *pose['quaternion_wxyz']]
                if pose['gripper'] in ('open', 'closed'):
                    self.grip[arm_] = 1.0 if pose['gripper'] == 'open' else 0.0
        arm, gripper = params.get('arm'), params.get('gripper')
        if gripper in ('open', 'closed'):
            self.grip[arm] = 1.0 if gripper == 'open' else 0.0
        self._tick(params['steps'])
        return {'status': 'known_receipt', 'executed_rows': params['steps'], 'native_step': self.step, 'state': self.state()}


class Scripted(SkillMethods):
    def __init__(self, world):
        self.world = world
        self.templates = rescue_skills.load_templates()
        self.limits = LIMITS

    def _call(self, method, params):
        return self.world.rpc(method, json.loads(json.dumps(params)))


def test_move_to_is_a_chain_on_the_tool_centre_and_reports_how_it_ended():
    world = World()
    api = Scripted(world)
    q = world.pose['right'][3:]
    goal = [0.6, 0.1, 0.55]
    out = api.move_to('right', {'position': goal, 'quaternion_wxyz': q}, gripper='open')
    assert out['reached'] and not out['blocked'] and out['refused'] is None
    assert math.dist(tool_center({'pos': world.pose['right'][:3], 'quat': q}), goal) <= 0.004
    assert out['rows'] == world.used and out['primitives'] > 1 and out['ik_error']['position_m'] <= 0.004
    assert world.grip['right'] == 1.0


def test_move_to_passes_waypoints_and_stops_when_the_arm_does_not_move():
    world = World()
    api = Scripted(world)
    q = world.pose['right'][3:]
    out = api.move_to('right', {'position': [0.35, -0.1, 0.5], 'quaternion_wxyz': q},
                      path=[[0.35, -0.1, 0.6], [0.45, -0.1, 0.6]], max_primitives=12)
    assert out['reached']
    assert max(params['position'][2] for method, params in world.calls if method == 'skill_eef') >= 0.59

    stuck = World()
    api = Scripted(stuck)
    original = stuck.rpc

    def no_motion(method, params):
        if method != 'skill_eef':
            return original(method, params)
        stuck.calls.append((method, params))
        stuck._tick(params['steps'])
        return {'executed_rows': params['steps'], 'state': stuck.state()}
    stuck.rpc = no_motion
    out = api.move_to('right', {'position': [0.6, 0.1, 0.5], 'quaternion_wxyz': q})
    assert out['blocked'] and not out['reached'] and out['primitives'] == rescue_skills.BLOCKED_AFTER
    assert out['ik_error']['position_m'] > 0.1


def test_move_to_turns_a_refusal_into_a_value():
    world = World()
    world.refuse = lambda method, params: method == 'skill_eef'
    out = Scripted(world).move_to('right', {'position': [0.6, 0.1, 0.5], 'quaternion_wxyz': world.pose['right'][3:]})
    assert not out['reached'] and 'refused' in out['refused'] and out['rows'] == 0
    with pytest.raises(ValueError, match='tcp_pose'):
        Scripted(world).move_to('right', [0.1, 0.1, 0.1])
    with pytest.raises(ValueError, match='waypoints'):
        Scripted(world).move_to('right', {'position': [0, 0, 0], 'quaternion_wxyz': [1, 0, 0, 0]}, path=[[0, 0, 0]] * 9)


def test_regrasp_picks_the_car_up_from_its_template():
    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'passed' and out['passed'], out
    assert out['rows_used'] <= rescue_skills.SKILL_ROWS['regrasp'] and world.grip['right'] == 0.0
    assert out['measures']['rise_m'] >= 0.03 and out['measures']['slip_m'] < 0.03
    assert [r['event'] for r in world.records] == ['call', 'check']
    assert world.records[0]['truth_before']['objects']['car']['pos'] == world.car_rest['pos']
    json.dumps(out)  # it crosses the wire


def test_a_nominal_call_has_no_jitter_and_a_seed_reproduces_it():
    def grasp(seed):
        rest = _car_under(World().pose['right'], offset=(0.12, 0.0, -0.05))
        return Scripted(World(car_rest=rest)).regrasp('car', 'right', seed=seed)['result']
    assert grasp(None)['jitter_m'] == [0.0, 0.0, 0.0] and grasp(None)['yaw_deg'] == 0.0
    assert grasp(3)['jitter_m'] == grasp(3)['jitter_m'] and grasp(3)['jitter_m'] != [0.0, 0.0, 0.0]
    rng = np.random.RandomState(3)
    assert grasp(3)['jitter_m'] == [round(float(v), 4) for v in rng.uniform(-0.01, 0.01, 3)]


def test_regrasp_refuses_before_moving():
    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)), budget=59)
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'refused' and world.used == 0 and '60 rows' in out['error'] and not world.records

    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    world.car['pos'] = [world.car['pos'][0], world.car['pos'][1], world.car['pos'][2] + 0.1]
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'precondition_failed' and 'resting height' in out['precondition'] and world.used == 0

    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    out = Scripted(world).regrasp('hammer', 'right')
    assert out['status'] == 'precondition_failed' and world.used == 0
    with pytest.raises(ValueError, match='object label'):
        Scripted(world).regrasp('car', 'middle')


def test_a_refused_step_ends_the_skill_and_the_check_still_runs():
    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    world.refuse = lambda method, params: method == 'skill_eef'
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'refused' and out['rows_used'] == 5 and [r['event'] for r in world.records] == ['call', 'check']


def test_box_approach_carries_the_held_car_in_and_lets_go():
    world = World(held=True)
    q = world.pose['right'][3:]
    world.car = {'pos': tool_center({'pos': world.pose['right'][:3], 'quat': q}), 'quat': [1.0, 0.0, 0.0, 0.0]}
    world.attached = np.linalg.inv(geom.rot(q)) @ (np.asarray(world.car['pos']) - np.asarray(world.pose['right'][:3]))
    out = Scripted(world).box_approach('car', 'right')
    assert out['status'] == 'passed' and out['passed'] and world.grip['right'] == 1.0, out
    assert out['rows_used'] <= rescue_skills.SKILL_ROWS['box_approach'] and out['measures']['in_box_bottom'] is True
    assert Scripted(World()).box_approach('car', 'right')['precondition'] == 'the object is not held'


def _car_under(arm_pose, offset):
    """The car's resting pose whose template grasp is this orientation, ``offset`` away from the arm's link."""
    template = rescue_skills.load_templates()['car']
    inverse = _unit([template['rel_quat'][0], *[-v for v in template['rel_quat'][1:]]])
    quat = _unit(quat_mul(arm_pose[3:], inverse))
    grasp = np.asarray(arm_pose[:3]) + np.asarray(offset)
    return {'pos': (grasp - geom.rot(quat) @ np.asarray(template['rel_pos'])).tolist(), 'quat': quat.tolist()}


# -- the worker --------------------------------------------------------------------------------------------------------

def wait_message(cells, seconds=120):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        message = cells.poll()
        if message is not None:
            return message
        time.sleep(.002)
    raise TimeoutError('the worker sent nothing')


def serve(cells, world):
    while True:
        message = wait_message(cells)
        if message['kind'] == 'result':
            return message
        try:
            cells.reply(message, world.rpc(message['method'], message['params']))
        except RuntimeError as exc:
            cells.reply(message, str(exc), ok=False)


class BlockWorld(World):
    """Two ideal arms over a T that follows the closed fingers (its yaw with the tool's) and stays where it is let go."""

    def __init__(self, block, pad, budget=300):
        super().__init__(budget=budget)
        self.pose = {'left': [-0.2995, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072], 'right': [0.3005, -0.3523, 0.9215, 0.707, 0.0, 0.0, 0.7072]}
        self.initial = copy.deepcopy(self.pose)
        self.block, self.pad, self.gripping = dict(block), dict(pad), None

    @staticmethod
    def _psi(quat):
        axis = geom.rot(quat)[:, 2]
        return math.atan2(axis[1], axis[0])

    def rpc(self, method, params):
        was = copy.deepcopy(self.pose)
        out = super().rpc(method, params)
        if method in ('skill_eef', 'skill_hold'):
            if self.gripping and self.grip[self.gripping] == 1.0:
                self.gripping = None
            for arm in self.pose:
                if self.grip[arm] == 0.0 and not self.gripping and math.dist(self.pose[arm][:2], self.block['xy']) < 0.06:
                    self.gripping = arm
            if self.gripping:
                old, new = was[self.gripping], self.pose[self.gripping]
                psi0, psi1 = self._psi(old[3:]), self._psi(new[3:])
                held = rescue_skills._gd_rot2(psi0).T @ (np.asarray(self.block['xy']) - np.asarray(old[:2]))
                self.block['xy'] = (np.asarray(new[:2]) + rescue_skills._gd_rot2(psi1) @ held).tolist()
                self.block['yaw'] += rescue_skills._gd_wrap(psi1 - psi0)
        return out

    def _tick(self, rows):
        self.step += rows
        self.used += rows

    def truth(self):
        out = {'native_step': self.step, 'success_checks': [False], 'arms': {}, 'objects': {}}
        for label, flat in (('t', self.block), ('target_t', self.pad)):
            half = flat['yaw'] / 2
            out['objects'][label] = {'pos': [*flat['xy'], flat['z']], 'quat': [math.cos(half), 0.0, 0.0, math.sin(half)]}
        return out

    def state(self):
        return {**super().state(), 'initial_eef': {arm: {'position': pose[:3], 'quaternion_wxyz': pose[3:]}
                                                   for arm, pose in self.initial.items()}}


T_FAR = ({'xy': [-0.417, -0.117], 'yaw': math.radians(16.7), 'z': 0.7725}, {'xy': [-0.111, -0.194], 'yaw': math.radians(136.3), 'z': 0.7725})
T_ACROSS = ({'xy': [0.236, -0.13], 'yaw': math.radians(169.7), 'z': 0.7725}, {'xy': [-0.201, -0.221], 'yaw': math.radians(-25.6), 'z': 0.7725})


@pytest.mark.parametrize('block, pad', (T_FAR, T_ACROSS))
def test_grip_drag_brings_the_block_to_its_pad_reading_only_poses(block, pad):
    world = BlockWorld(block, pad)
    out = Scripted(world).grip_drag('t', seed=0)
    assert out['status'] == 'passed' and out['result']['stop'] == 'there' and out['rows_used'] == world.used <= 300, out
    assert out['measures']['xy_error_m'] < 0.007 and out['measures']['task_success_checks'] == [False]
    methods = {method for method, _ in world.calls}
    assert 'poses' in methods and 'truth' not in methods
    assert {params.get('gripper') for method, params in world.calls if method in ('skill_eef', 'skill_hold')} <= {None, 'keep', 'open', 'closed'}
    assert [record['event'] for record in world.records] == ['call', 'check']


def test_grip_drag_is_a_nominal_call_without_a_seed_and_reproduces_with_one():
    plain, one, two = (BlockWorld(*T_FAR) for _ in range(3))
    assert Scripted(plain).grip_drag('t')['result']['grip_x_m'] == 0.0
    a, b = Scripted(one).grip_drag('t', seed=3), Scripted(two).grip_drag('t', seed=3)
    assert a['result'] == b['result'] and one.calls == two.calls


def test_grip_drag_starts_again_on_the_rows_a_cell_has_left():
    world = BlockWorld(*T_FAR, budget=400)
    api = Scripted(world)
    first = api.grip_drag('t', seed=0)
    assert first['passed'] and 80 <= 400 - first['rows_used'] < 300
    world.block.update(xy=[world.block['xy'][0] + 0.05, world.block['xy'][1]])  # it was nudged
    second = api.grip_drag('t', seed=0)
    assert second['status'] != 'refused' and second['rows_used'] > 0
    assert [r['max_rows'] for r in world.records if r['event'] == 'call'] == [300, 400 - first['rows_used']]


def test_grip_drag_refuses_on_too_few_rows_and_before_moving():
    few = BlockWorld(*T_FAR, budget=79)
    out = Scripted(few).grip_drag('t')
    assert out['status'] == 'refused' and few.used == 0 and not few.records
    there = BlockWorld(T_FAR[1], T_FAR[1])
    assert Scripted(there).grip_drag('t')['status'] == 'precondition_failed' and there.used == 0


def test_grip_drag_without_a_located_block_does_not_move():
    world = BlockWorld(*T_FAR)
    read = world.truth
    world.truth = lambda: {**read(), 'objects': {**read()['objects'], 't': {'pos': None, 'quat': None, 'missing': False}}}
    out = Scripted(world).grip_drag('t')
    assert out['status'] == 'precondition_failed' and 'not located' in out['precondition'] and world.used == 0


class YawWorld(World):
    """R08 random g2 i=634's car in a rigid grip: it follows the tool until the gripper opens. Says nothing about physics."""
    CAR = {'pos': [0.150844, -0.132001, 1.056452], 'quat': [0.690297, 0.264149, -0.167392, 0.652453]}

    def __init__(self, budget=120, ambiguous=False):
        super().__init__(budget=budget)
        quat = _unit([0.5, 0.5, -0.5, 0.5])
        link = geom.link_for_tcp(self.CAR['pos'], quat)
        self.pose = {'right': [*link.tolist(), *quat.tolist()], 'left': [-0.3, -0.3, 1.1, 1.0, 0.0, 0.0, 0.0]}
        self.grip = {'right': 0.578, 'left': 1.0}
        self.item, self.released, self.ambiguous = dict(self.CAR), False, ambiguous
        rot = geom.rot(quat)
        self.rel_p, self.rel_r = rot.T @ (np.asarray(self.CAR['pos']) - link), rot.T @ geom.rot(self.CAR['quat'])

    def truth(self):
        box = [-0.03, -0.028, 0.77]
        bottom = [[box[0] + i * .085, box[1] + j * .0975, .7676] for i in (-1, 1) for j in (-1, 1)]
        flat = {'pos': box, 'quat': [1.0, 0.0, 0.0, 0.0]}
        return {'native_step': self.step,
                'objects': {'car': {**self.item, 'qualifies': self.released, 'ambiguous': self.ambiguous}, 'box': flat,
                            'hammer': {'pos': [0, -0.05, .8], 'quat': [1.0, 0.0, 0.0, 0.0], 'qualifies': True}},
                'scene': {'rest': {'box': flat}, 'box': {'bottom': bottom, 'center': [*box[:2], .7676], 'bottom_z': .7676, 'top_z': .85}}}

    def rpc(self, method, params):
        if method == 'skill_opening':
            self.calls.append((method, copy.deepcopy(params)))
            self.grip[params['arm']] = params['command']
            self._tick(params['steps'])
            return {'status': 'known_receipt', 'executed_rows': params['steps'], 'native_step': self.step, 'state': self.state()}
        if method == 'skill_eef':
            # Tracking only: the distance per primitive, not the far tool-frame step World asserts over.
            self.calls.append((method, copy.deepcopy(params)))
            assert math.dist(self.pose[params['arm']][:3], params['position']) <= 0.05 + 1e-6
            self.pose[params['arm']] = [*params['position'], *params['quaternion_wxyz']]
            if not self.released:
                rot = geom.rot(params['quaternion_wxyz'])
                pos = rot @ self.rel_p + np.asarray(params['position'])
                self.item = {'pos': pos.tolist(), 'quat': _matrix_quat(rot @ self.rel_r)}
            self._tick(params['steps'])
            return {'status': 'known_receipt', 'executed_rows': params['steps'], 'native_step': self.step, 'state': self.state()}
        if method == 'skill_hold' and params.get('gripper') == 'open':
            self.released = True
        return super().rpc(method, params)

    def _tick(self, rows):
        self.step += rows
        self.used += rows


def _matrix_quat(m):
    w = math.sqrt(max(0.0, 1 + m[0, 0] + m[1, 1] + m[2, 2])) / 2
    if w > 1e-6:
        return [w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w)]
    i = int(np.argmax(np.diag(m)))
    out = [0.0, 0.0, 0.0]
    out[i] = math.sqrt(max(0.0, 1 + 2 * m[i, i] - np.trace(m))) / 2
    j, k = (i + 1) % 3, (i + 2) % 3
    out[j], out[k] = (m[j, i] + m[i, j]) / (4 * out[i]), (m[k, i] + m[i, k]) / (4 * out[i])
    return [0.0, *out]


def test_yaw_gate_place_tightens_first_and_reads_only_poses():
    world = YawWorld()
    out = Scripted(world).yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)
    assert out['status'] == 'passed' and out['rows_used'] == world.used <= 120, out
    motions = [(m, p) for m, p in world.calls if m.startswith('skill_') and m != 'skill_record']
    assert motions[0] == ('skill_opening', {'arm': 'right', 'command': 0.40, 'steps': 2, 'yaw_gate': True})
    assert all(p['yaw_gate'] is True for _, p in motions) and Scripted(world)._yaw_gate is False
    assert 'truth' not in {m for m, _ in world.calls}
    assert out['measures']['lost'] == [] and out['result']['outcome'] == 'done'



def test_move_both_moves_the_two_arms_in_the_same_rows():
    world = World()
    api = Scripted(world)
    eef = api._state()['eef']
    goals = {arm: {'position': [float(v) for v in np.asarray(tool_center({'pos': eef[arm]['position'], 'quat': eef[arm]['quaternion_wxyz']})) + np.array(d)],
                   'quaternion_wxyz': eef[arm]['quaternion_wxyz']} for arm, d in (('left', (0.0, 0.12, 0.05)), ('right', (0.06, 0.0, -0.02)))}
    out = api.move_both(goals, gripper={'right': 'closed'})
    assert out['left']['reached'] and out['right']['reached'] and out['refused'] is None
    motions = [(m, p) for m, p in world.calls if m.startswith('skill_')]
    assert motions and all(m == 'skill_eef2' for m, _ in motions)
    assert set(motions[0][1]['targets']) == {'left', 'right'} and world.grip['right'] == 0.0 and world.grip['left'] == 1.0
    assert out['rows'] == world.used and out['rows'] < 2 * sum(1 for _ in motions) * 5 + 1
    # an arm that does not move is reported blocked; the other still gets there
    world = World()
    world.blocked = ('left',)
    out = Scripted(world).move_both(goals)
    assert out['left']['blocked'] and not out['left']['reached'] and out['right']['reached']
    with pytest.raises(ValueError):
        Scripted(World()).move_both({'middle': goals['left']})


def test_move_both_is_offered_only_when_listed():
    assert 'skill_eef2' not in skills_for(False, primitives=['move_to'])['rpc_methods']
    assert 'skill_eef2' in skills_for(False, primitives=['move_to', 'move_both'])['rpc_methods']
    assert 'move_both' in rescue_skills.READ_NO_TRUTH and 'move_both' in rescue_skills.PRIMITIVES
    assert 'api.move_both' not in rescue_skills.tool_text(cfg(primitives=['move_to']))
    assert 'api.move_both' in rescue_skills.tool_text(cfg(primitives=['move_to', 'move_both']))
    grip = rescue_cell.RescueCell.grip_command
    ledger = {'left': 0.998, 'right': 0.4}
    assert grip({'method': 'skill_eef2', 'params': {'targets': {'left': {'gripper': 'keep'}, 'right': {'gripper': 'keep'}}, 'steps': 2}}, ledger) is None
    assert rescue_cell.RescueCell.guard_exempt({'method': 'skill_eef2', 'params': {'targets': {}, 'steps': 1}}) == ('handback',)

def test_only_yaw_gate_places_own_rows_pass_the_wrist_rule():
    exempt = rescue_cell.RescueCell.guard_exempt
    assert exempt({'method': 'skill_eef', 'params': {'arm': 'right'}}) == ('handback',)
    assert exempt({'method': 'skill_eef', 'params': {'arm': 'right', 'yaw_gate': True}}) == ('handback', 'wrist_turn')
    assert exempt({'method': 'eef', 'params': {'yaw_gate': True}}) == ()
    # A model cell can neither turn it on for its own rows nor send the field itself.
    for source in ('def rescue(api):\n    api._yaw_gate = True\n', 'def rescue(api):\n    return api._motion_call\n'):
        with pytest.raises(ValueError):
            planner_cells.validate_source(source)


def test_only_yaw_gate_place_keeps_a_gripper_at_its_ledger():
    grip = rescue_cell.RescueCell.grip_command
    ledger = {'left': 0.998, 'right': 0.4}
    assert grip({'method': 'skill_eef', 'params': {'arm': 'right', 'gripper': 'keep'}}, ledger) is None
    assert grip({'method': 'skill_opening', 'params': {'arm': 'right', 'command': .3}}, ledger) == {'right': .3}
    assert grip({'method': 'skill_eef', 'params': {'arm': 'right', 'gripper': 'keep', 'yaw_gate': True}}, ledger) == ledger
    assert grip({'method': 'skill_hold', 'params': {'arm': None, 'gripper': None, 'yaw_gate': True}}, ledger) == ledger
    assert grip({'method': 'skill_hold', 'params': {'arm': 'right', 'gripper': 'open', 'yaw_gate': True}}, ledger) == {'left': .998}
    assert grip({'method': 'skill_opening', 'params': {'arm': 'right', 'command': .3, 'yaw_gate': True}}, ledger) == {'left': .998, 'right': .3}
    assert grip({'method': 'eef_target', 'params': {'arm': 'right', 'gripper': 'open'}}, ledger) is None


def test_a_block_without_yaw_gate_place_refuses_the_yaw_gate_field():
    pose = {'position': [.2, -.1, .5], 'quaternion_wxyz': [1., 0., 0., 0.], 'gripper_closed': False, 'gripper_command': 1.}
    packet = {'current_eef': {'left': dict(pose), 'right': dict(pose)}, 'request_id': 'r', 'observation_id': 'o',
              'candidate_id': 'c', 'decision': 1}
    rpc = {'method': 'skill_hold', 'params': {'steps': 1, 'gripper': None, 'arm': None, 'yaw_gate': True}, 'sequence': 1}

    def cell(primitives):
        made = rescue_cell.RescueCell.__new__(rescue_cell.RescueCell)
        made.used_rows, made.row_budget, made.initial_eef, made.assessment = 0, 8, packet['current_eef'], {}
        made.brain = types.SimpleNamespace(arms=('left', 'right'))
        made.runtime = types.SimpleNamespace(
            cfg={'review': {'rescue_skills': {**SKILLS_ON, 'primitives': primitives}}}, identity={},
            method=types.SimpleNamespace(limits=LIMITS))
        return made

    with pytest.raises(ValueError, match='yaw_gate belongs'):
        cell(['move_to'])._decision(rpc, packet)
    try:  # listed: past the field's check, into what this bare cell has not got
        cell(['yaw_gate_place'])._decision(rpc, packet)
    except Exception as exc:  # noqa: BLE001 - only the field's own refusal fails this
        assert 'yaw_gate belongs' not in str(exc)


def test_yaw_gate_place_refuses_before_moving():
    for api_args, reason, world in (({}, 'front_local', YawWorld()),
                                    ({'front_local': [0, 1, 0]}, 'not told apart', YawWorld(ambiguous=True))):
        out = Scripted(world).yaw_gate_place('car', 'right', **api_args)
        assert out['status'] == 'precondition_failed' and reason in out['precondition'] and world.used == 0
    few = YawWorld(budget=119)
    assert Scripted(few).yaw_gate_place('car', 'right', front_local=[0, 1, 0])['status'] == 'refused' and few.used == 0


def test_the_opening_command_is_there_only_when_listed():
    assert 'skill_opening' not in rescue_skills.worker_config(cfg(), True, LIMITS)['rpc_methods']
    for primitive in ('set_opening', 'yaw_gate_place'):
        assert 'skill_opening' in rescue_skills.worker_config(cfg(primitives=[primitive]), True, LIMITS)['rpc_methods']
    assert 'set_opening' not in rescue_cell._model_methods(cfg(model_cells=True, primitives=['yaw_gate_place']))
    assert 'set_opening' in rescue_cell._model_methods(cfg(model_cells=True, primitives=['set_opening']))


def skills_for(model, **more):
    return rescue_skills.worker_config(cfg(**more), model, LIMITS)


@KERNEL
def test_a_real_worker_runs_regrasp_inside_its_lifetime_cpu(tmp_path):
    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    cells = PlannerCells(tmp_path / 'worker', enabled=True, cpu_seconds=10, methods=RESCUE_METHODS, skills=skills_for(False))
    code = ("def rescue(api):\n    r = api.regrasp('car', 'right')\n"
            "    return [r['status'], r['rows_used'], api.truth()['native_step']]\nresult = rescue(robot)\n")
    try:
        cells.submit('c', code)
        result = serve(cells, world)
    finally:
        cells.close()
    assert result['status'] == 'completed', result
    assert result['value'][0] == 'passed' and result['value'][1] == world.used == result['value'][2]


@KERNEL
@pytest.mark.parametrize('block, pad', (T_FAR, T_ACROSS))
def test_a_real_worker_runs_grip_drag_inside_its_lifetime_cpu(tmp_path, block, pad):
    world = BlockWorld(block, pad)
    cells = PlannerCells(tmp_path / 'worker', enabled=True, cpu_seconds=10, methods=RESCUE_METHODS,
                         skills=skills_for(True, primitives=['grip_drag'], truth_in_cell=False))
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        cells.submit('c', "def rescue(api):\n    return api.grip_drag('t', seed=0)\nresult = rescue(robot)\n")
        result = serve(cells, world)
    finally:
        cells.close()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    assert result['status'] == 'completed' and result['value']['status'] == 'passed', result
    used = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    print(f'grip_drag worker CPU {used:.2f} s, {world.used} rows, {len(world.calls)} calls')
    assert used < 8


@KERNEL
def test_a_worker_with_skills_refuses_a_name_its_source_may_not_use(tmp_path):
    cells = PlannerCells(tmp_path / 'worker', enabled=True, cpu_seconds=10, methods=RESCUE_METHODS,
                         skills=skills_for(True, primitives=['move_to']))
    try:
        for name in ('truth', 'regrasp'):
            with pytest.raises(ValueError, match='unsupported cell attribute'):
                cells.submit(name, f'result = robot.{name}\n')
        assert {'truth', 'skill_eef', 'skill_hold', 'skill_record'} <= cells.methods
    finally:
        cells.close()


def test_the_probe_carries_the_scene_only_when_asked():
    class LM:
        def __init__(self):
            self.box_calls = 0

        def get_instance_name(self, *args, label=None, env_idx=None):
            return args[1] if len(args) > 1 else label

        def get_instance_pose(self, inst_name, env_idx):
            return [0.3, 0.0, 0.8], [1.0, 0.0, 0.0, 0.0]

        def get_instance_metadata(self, inst_name, env_idx):
            return {'geometry': {'bbox': [0.17, 0.29, 0.18]}}

        def get_functional_points(self, **kw):
            self.box_calls += 1
            return [[0.2, 0.0, 0.7], [0.4, 0.0, 0.7]]

    class RM:
        score_meta = None
        check_list = [[]]
        score_list = []

        def get_score(self):
            return [0.0]

    class Env:
        reward_manager = RM()
        robot_manager = type('R', (), {'robot_list': []})()
        scene_manager = type('S', (), {'layout_manager': LM()})()
    env = Env()
    plain = SimTruthProbe(env, {'objects': ['box']}).read()
    assert 'scene' not in plain
    probe = SimTruthProbe(env, {'objects': ['box'], 'scene': True})
    scene = probe.read()['scene']
    assert scene['rest']['box']['pos'] == [0.3, 0.0, 0.8]
    assert scene['box']['center'] == pytest.approx([0.3, 0.0, 0.7]) and scene['box']['top_z'] == pytest.approx(0.88)
    assert scene['box']['lid_dir'] is None
    calls = env.scene_manager.layout_manager.box_calls
    probe.read()
    assert env.scene_manager.layout_manager.box_calls == calls  # the box did not move


# -- on the real Kernel ------------------------------------------------------------------------------------------------

def run_cell(code, steps):
    def answer(packet, body):
        return rescue(packet, code, steps) if packet['decision'] == 1 else student(packet)
    return [answer]


def scene_truth(rest, follow=None):
    """A truth stream: the car at ``rest``, or following the right link once its gripper closes near it."""
    state_ = {'rel': None}

    def truth_of(step, state):
        right = np.asarray(state['right_ee_pose'], dtype=float).ravel().tolist()
        grip = float(np.asarray(state['right_ee_joint_state']).ravel()[0])
        car = dict(rest)
        if grip <= 0.5 and state_['rel'] is None and follow:
            state_['rel'] = geom.rot(right[3:]).T @ (np.asarray(rest['pos']) - np.asarray(right[:3]))
        if state_['rel'] is not None and grip <= 0.5:
            car = {'pos': (geom.rot(right[3:]) @ state_['rel'] + np.asarray(right[:3])).tolist(), 'quat': rest['quat']}
        box = {'pos': [0.6, 0.0, 0.3], 'quat': [1, 0, 0, 0]}
        return {'objects': {'car': {**car, 'qualifies': False, 'checks': {}}, 'box': box},
                'arms': {'left': {'pos': [0.2, 0.1, 0.5], 'quat': [1, 0, 0, 0], 'opening': 0.1},
                         'right': {'pos': right[:3], 'quat': right[3:], 'opening': grip}},
                'stages': [], 'success_checks': [False], 'stage_count': 0, 'success': False,
                'scene': {'rest': {'car': rest, 'box': box}, 'box': None}}
    return truth_of


async def drive(config, observation, tmp_path, script, truth_of, calls=30, setup=None, **review):
    teacher = FakeTeacher(script)
    base = {'judgement': True, 'rescue_cell': True, 'guard': GUARD, 'sim_truth': TRUTH}
    settings = {**base, **review}
    cfgd = review_config(config, tmp_path, teacher.url, call_seconds=30, **settings)
    cfgd['native_step_limit'] = 400
    runtime = Runtime(cfgd, ChunkBackend())
    try:
        await runtime.start()
        if setup:
            setup(runtime)
        await run_with_truth(runtime, observation, calls, truth_of)
    finally:
        await runtime.close()
        teacher.close()
    return events_of(cfgd), teacher, cfgd


MOVE = """
def rescue(api):
    s = api.state()['eef']['right']
    x, y, z = s['position']
    goal = {'position': [x + 0.15 + 0.14, y, z + 0.02], 'quaternion_wxyz': s['quaternion_wxyz']}
    r = api.move_to('right', goal, gripper='keep')
    t = api.truth()
    try:
        api.eef_target('right', {'position': [x, y, z], 'quaternion_wxyz': s['quaternion_wxyz']})
        late = 'moved'
    except RuntimeError as e:
        late = 'refused'
    return {'move': r, 'truth_step': t['native_step'], 'late': late}
"""


@KERNEL
async def test_a_model_cell_moves_far_with_move_to_through_the_kernel(config, observation, tmp_path):
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    events, teacher, cfgd = await drive(
        config, observation, tmp_path, run_cell(MOVE, 80), scene_truth(rest),
        rescue_cell_rows=80, rescue_skills={**SKILLS_ON, 'truth_in_cell': True, 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed', result
    move = result['value']['move']
    assert move['reached'] and move['primitives'] > 1 and move['rows'] > 5
    assert result['value']['late'] == 'refused'  # eef_target still measures from the cell start
    primitives = [p for p in payloads(events, 'rescue_cell_primitive') if p['method'] == 'skill_eef']
    assert len(primitives) == move['primitives'] and all(p['status'] == 'executed' for p in primitives)
    assert all(p['requested_rows'] <= 5 for p in primitives)
    assert result['acknowledged_rows'] == sum(p['executed_rows'] for p in primitives)
    identity = json.loads(Path(cfgd['output'], 'identity.json').read_text())
    assert identity['review']['rescue_skills']['templates_sha256'] == rescue_skills.TEMPLATES_SHA256
    tool = json.dumps(teacher.requests[0])
    assert 'api.move_to' in tool



BOTH = """
def rescue(api):
    e = api.state()['eef']
    goals = {}
    for arm, dy in (('left', 0.06), ('right', -0.06)):
        x, y, z = e[arm]['position']
        goals[arm] = {'position': [x + 0.15 + 0.10, y + dy, z + 0.02], 'quaternion_wxyz': e[arm]['quaternion_wxyz']}
    return api.move_both(goals)
"""


@KERNEL
async def test_a_model_cell_moves_both_arms_with_move_both_through_the_kernel(config, observation, tmp_path):
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    events, teacher, cfgd = await drive(
        config, observation, tmp_path, run_cell(BOTH, 80), scene_truth(rest),
        rescue_cell_rows=80, rescue_skills={**SKILLS_ON, 'primitives': ['move_to', 'move_both'], 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed', result
    both = result['value']
    assert both['left']['reached'] and both['right']['reached'] and both['primitives'] > 1
    primitives = [p for p in payloads(events, 'rescue_cell_primitive') if p['method'] == 'skill_eef2']
    assert len(primitives) == both['primitives'] and all(p['status'] == 'executed' for p in primitives)
    assert result['acknowledged_rows'] == sum(p['executed_rows'] for p in primitives)
    assert 'api.move_both' in json.dumps(teacher.requests[0])

GRASP = """
def rescue(api):
    r = api.regrasp('car', 'right')
    return {'status': r['status'], 'passed': r['passed'], 'rows': r['rows_used'], 'measures': r['measures'], 'error': r['error']}
"""


@KERNEL
async def test_a_model_cell_regrasps_through_the_kernel_with_records(config, observation, tmp_path):
    pose = [.2, -.1, .5, 1, 0, 0, 0]
    rest = _car_under(pose, offset=(0.08, 0.0, 0.0))
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(GRASP, 80), scene_truth(rest, follow=True),
        rescue_cell_rows=80, rescue_skills={**SKILLS_ON, 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and result['value']['status'] == 'passed', result
    assert result['acknowledged_rows'] == result['value']['rows'] <= 60
    [call] = payloads(events, 'rescue_skill_call')
    [check] = payloads(events, 'rescue_skill_check')
    assert call['precondition']['ok'] and call['truth_before']['objects']['car']['pos'] == rest['pos']
    assert check['passed'] and check['measures']['rise_m'] >= 0.03
    methods = {p['method'] for p in payloads(events, 'rescue_cell_primitive')}
    assert methods == {'skill_eef', 'skill_hold'}


@KERNEL
async def test_too_small_a_budget_is_zero_rows_and_the_packet_is_asked_again(config, observation, tmp_path):
    rest = _car_under([.2, -.1, .5, 1, 0, 0, 0], offset=(0.08, 0.0, 0.0))
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(GRASP, 10), scene_truth(rest), calls=8,
        rescue_cell_rows=80, rescue_skills={**SKILLS_ON, 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['value']['status'] == 'refused' and result['acknowledged_rows'] == 0
    assert not payloads(events, 'rescue_cell_primitive') and not payloads(events, 'rescue_skill_call')


DRAG = """
def rescue(api):
    r = api.grip_drag('t')
    return {'status': r['status'], 'rows': r['rows_used'], 'stop': (r['result'] or {}).get('stop'), 'error': r['error']}
"""


def block_truth(step, state):
    pose = lambda arm: np.asarray(state[f'{arm}_ee_pose'], dtype=float).ravel().tolist()
    return {'objects': {'t': {'pos': [0.1, -0.2, 0.7725], 'quat': [1, 0, 0, 0]},
                        'target_t': {'pos': [0.1, -0.3, 0.7725], 'quat': [1, 0, 0, 0]}},
            'arms': {arm: {'pos': pose(arm)[:3], 'quat': pose(arm)[3:], 'opening': 1.0} for arm in ('left', 'right')},
            'stages': [], 'success_checks': [False], 'stage_count': 0, 'success': False, 'scene': {'rest': {}, 'box': None}}


@KERNEL
async def test_a_model_cell_calls_grip_drag_through_the_kernel(config, observation, tmp_path):
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(DRAG, 300), block_truth, calls=120,
        sim_truth={'objects': ['t', 'target_t'], 'scene': True}, rescue_cell_rows=300,
        rescue_skills={**SKILLS_ON, 'primitives': ['move_to', 'grip_drag'], 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed', result
    assert result['acknowledged_rows'] == result['value']['rows'] > 0, result
    [call] = payloads(events, 'rescue_skill_call')
    assert call['skill'] == 'grip_drag' and call['precondition']['ok']
    assert {p['method'] for p in payloads(events, 'rescue_cell_primitive')} <= {'skill_eef', 'skill_hold'}
    assert 'api.grip_drag' in json.dumps(teacher.requests[0])


TIGHTEN = """
def rescue(api):
    out = {}
    out['loosen'] = api.set_opening('right', 0.9)
    out['negative'] = api.set_opening('right', -0.1)
    out['loosen_at'] = api.state()['eef']['right']['gripper_command']
    out['ok'] = api.set_opening('right', 0.3)
    out['tight'] = api.state()['eef']['right']['gripper_command']
    out['enough'] = api.set_opening('right', 0.4)
    out['enough_at'] = api.state()['eef']['right']['gripper_command']
    out['too_wide'] = api.set_opening('right', 1.5)
    api.hold(2)
    out['kept'] = api.state()['eef']['right']['gripper_command']
    out['other_arm'] = api.set_opening('left', 0.3)
    out['other_arm_at'] = api.state()['eef']['left']['gripper_command']
    return out
"""


@KERNEL
async def test_a_model_cell_tightens_a_grip_through_the_kernel_and_cannot_loosen_it(config, observation, tmp_path):
    observation['state']['right_ee_joint_state'] = np.array([.5], np.float32)
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(TIGHTEN, 10), scene_truth(rest), calls=14, rescue_cell_rows=32,
        rescue_skills={**SKILLS_ON, 'primitives': ['set_opening'], 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed', result
    value = result['value']
    for name in ('negative', 'too_wide'):
        assert value[name]['rows'] == 0 and 'tightens a grip' in (value[name]['refused'] or ''), (name, result)
    assert value['ok'] == {'rows': 2, 'refused': None} and value['tight'] == value['kept'] == 0.3
    # at least this tight: nothing proposed, the worker goes on, and the grip does not loosen
    assert value['loosen'] == value['enough'] == value['other_arm'] == {'rows': 0, 'refused': None}, value
    assert value['other_arm_at'] <= 0.3  # the fixture's left arm is shut: an arm that is open is refused, in the test below
    assert value['loosen_at'] < 0.9 and value['enough_at'] == 0.3
    entries = [p for p in payloads(events, 'rescue_cell_primitive') if p['method'] == 'skill_opening']
    assert [p['status'] for p in entries] == ['tight_enough', 'refused', 'executed', 'tight_enough', 'refused', 'tight_enough']
    assert result['acknowledged_rows'] == sum(p['executed_rows'] for p in payloads(events, 'rescue_cell_primitive'))
    assert 'api.set_opening' in json.dumps(teacher.requests[0])


TURN = """
def rescue(api):
    s = api.state()['eef']['right']
    return api.move_to('right', {'position': [0.35, -0.1, 0.5], 'quaternion_wxyz': [0.7071, 0, 0, 0.7071]})
"""


@KERNEL
async def test_the_guards_wrist_rule_still_holds_for_a_primitive(config, observation, tmp_path):
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(TURN, 80), scene_truth(rest), calls=8,
        guard={**GUARD, 'wrist_turn_deg': 10},
        rescue_cell_rows=80, rescue_skills={**SKILLS_ON, 'model_cells': True})
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed' and 'wrist_turn' in result['value']['refused'], result
    assert result['acknowledged_rows'] == 0 and not result['value']['reached']


@KERNEL
async def test_without_model_cells_a_model_cell_cannot_name_a_primitive(config, observation, tmp_path):
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    events, teacher, _ = await drive(
        config, observation, tmp_path, run_cell(GRASP, 4), scene_truth(rest), calls=6, rescue_skills=SKILLS_ON)
    assert not payloads(events, 'rescue_cell_authorized')
    assert any('unsupported cell attribute' in row['error'] for row in payloads(events, 'teacher_invalid'))


@KERNEL
async def test_a_carry_slip_runs_the_primitive_as_one_program_cell(config, observation, tmp_path):
    observation['state']['right_ee_joint_state'] = np.array([.5], np.float32)
    pose = [.2, -.1, .5, 1, 0, 0, 0]
    rest = _car_under(pose, offset=(0.1, 0.25, 0.0))  # farther than rescue_auto.DROPPED_M from the tool centre
    table = scene_truth(rest, follow=True)

    def truth_of(step, state):
        out = table(step, state)
        if step < 5:
            right = out['arms']['right']
            out['objects']['car']['pos'] = tool_center(right)
            out['arms']['right']['opening'] = 0.5
        return out

    events, teacher, _ = await drive(
        config, observation, tmp_path, [lambda packet, body: student(packet)], truth_of, calls=40,
        setup=lambda runtime: runtime.method.gripper_commands.__setitem__('right', 0.5),
        rescue_auto={}, guard={**GUARD, 'release_check': 2}, rescue_skills=SKILLS_ON)
    [plan] = payloads(events, 'rescue_auto_plan')
    assert plan['program'] == 'skill_regrasp' and plan['arm'] == 'right'
    [cell] = payloads(events, 'rescue_auto_cell')
    assert cell['phase'] == 'regrasp' and cell['rows'] == 60
    [done] = payloads(events, 'rescue_auto_result')
    [result] = [r for r in payloads(events, 'rescue_cell_result') if r['cell_id'] == cell['cell_id']]
    assert result['status'] == 'completed' and result['value']['status'] in ('passed', 'failed'), result
    assert result['acknowledged_rows'] > 5 and payloads(events, 'rescue_skill_check')
    assert all(p['status'] == 'executed' for p in payloads(events, 'rescue_cell_primitive'))
    seen = [teacher.latest_packet(body) for body in teacher.requests]
    assert any(p['rescue_cell'].get('last_result', {}).get('auto', {}).get('program') == 'skill_regrasp' for p in seen)


# -- round 3: templates per arm, the holding-reach table -----------------------------------------------------------

def test_v2_templates_and_reach_table_load_and_answer():
    v2 = rescue_skills.load_templates_v2()
    assert {'car', 'shoe', 'hammer', 'electric_toothbrush'} <= set(v2) and all(set(v) <= {'left', 'right'} for v in v2.values())
    assert all(len(e['rel_quat']) == 4 and len(e['rel_pos']) == 3 for arms in v2.values() for lst in arms.values() for e in lst)
    table = rescue_skills.load_reach_table()
    z = rescue_skills.reach_max_z(table, 0.0, -0.15)
    assert z is not None and 0.9 < z < 1.3
    assert rescue_skills.reach_max_z(table, 5.0, 5.0) is None


def test_grasp_candidates_include_both_arms_v1_and_flips():
    class Api:
        templates = rescue_skills.load_templates()
        templates_v2 = rescue_skills.load_templates_v2()
    found = rescue_skills._grasp_candidates(Api(), 'car', 'left')
    assert len(found) % 2 == 0 and any(c['from'] == 'v1' for c in found) and any(c['from'].endswith(':flip') for c in found)
    assert any(c['from'].startswith('v2:left') for c in found) and any(c['from'].startswith('v2:right') for c in found)
    assert rescue_skills._grasp_candidates(Api(), 'no_such_object', 'left') == []


def test_arm_reach_table_answers_per_arm():
    table = rescue_skills.load_reach_arms()
    assert rescue_skills.arm_reaches(table, 'right', 0.40, -0.10) is True
    assert rescue_skills.arm_reaches(table, 'left', 0.40, -0.10) is False
    assert rescue_skills.arm_reaches(table, 'left', -0.40, -0.10) is True
    assert rescue_skills.arm_reaches({}, 'left', 0.0, 0.0) is None


# -- grip_drag_obs and api.locate: L3/skill-merge.md, skillsurface 827fe3ed's pushT/port/regression/test_obs.py -----------------

LOCATE_ON = {**SKILLS_ON, 'primitives': ['move_to', 'locate', 'grip_drag_obs'], 'locate': {'provider': 'dev_stub', 'noise_seed': 3}}
GRIPPED, CLOSED_EMPTY = 0.16, 0.02
OBS_START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
             'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.7072, 0.0, 0.0, -0.707]}}
OBS_CASES = (({'xy': [-0.417, -0.117], 'yaw': math.radians(16.7), 'z': 0.7725}, {'xy': [-0.111, -0.194], 'yaw': math.radians(136.3), 'z': 0.765}),
             ({'xy': [0.236, -0.13], 'yaw': math.radians(169.7), 'z': 0.7725}, {'xy': [-0.201, -0.221], 'yaw': math.radians(-25.6), 'z': 0.765}))
_rot2, _wrap = rescue_skills._gd_rot2, rescue_skills._gd_wrap


class ObsWorld:
    """Kinematic arms and a block that follows closed fingers when they closed around it; ``slippery`` lets them close on it and leave it behind."""

    def __init__(self, block, pad, slippery=False):
        self.block, self.pad, self.slippery = dict(block), dict(pad), slippery
        self.locate = None
        self.eef = {a: dict(OBS_START[a], gripper_opening=1.0) for a in OBS_START}
        self.grip = None
        self._skill_budget, self._skill_used, self._skill_primitives = None, 0, 0
        self.step = 0
        self.records = []

    def truth(self):
        raise AssertionError('the skill read the truth')

    _poses = truth

    def _call(self, method, params):
        assert method == 'skill_record', method
        self.records.append(params)
        return {'recorded': True}

    def _state(self):
        return {'eef': self.eef, 'initial_eef': OBS_START, 'remaining_rows': (self._skill_budget or 600) - self._skill_used}

    def _tcp(self, arm):
        now = self.eef[arm]
        return np.asarray(now['position']) + geom.rot(now['quaternion_wxyz']) @ np.asarray(rescue_skills.TCP_OFFSET)

    def _hold(self, steps=1, gripper=None, arm=None):
        self._skill_used += steps
        self.step += steps
        if gripper == 'closed':
            hand = self._tcp(arm)[:2]
            local = _rot2(self.block['yaw']).T @ (hand - np.asarray(self.block['xy']))
            around = abs(local[1]) < 0.03 and -0.02 < local[0] < 0.04 or abs(local[0] + 0.03) < 0.03 and abs(local[1]) < 0.03
            self.eef[arm]['gripper_opening'] = GRIPPED if around else CLOSED_EMPTY
            self.grip = arm if around and not self.slippery else None
            if self.grip:
                self._close_on(hand, local, arm)
        elif gripper == 'open':
            self.eef[arm]['gripper_opening'] = 1.0
            self.grip = None

    def _close_on(self, hand, local, arm):
        """Closing pulls the block square to the fingers: yaw and the offset along the finger line go, the offset along the faces stays."""
        z_axis = geom.rot(self.eef[arm]['quaternion_wxyz'])[:, 2]
        psi = math.atan2(z_axis[1], z_axis[0])
        bar = local[0] < -0.02
        turn = math.pi / 2 if bar else 0.0
        yaw = min((psi - turn + k * math.pi for k in (-2, -1, 0, 1, 2)), key=lambda a: abs(_wrap(a - self.block['yaw'])))
        keep = np.array([-0.03, local[1]]) if bar else np.array([local[0], 0.0])
        self.block['yaw'] = _wrap(yaw)
        self.block['xy'] = [float(v) for v in hand - _rot2(self.block['yaw']) @ keep]

    def move_to(self, arm, tcp_pose, gripper='keep', path=None, tolerance_m=0.004, max_primitives=16):
        quat = geom.unit(tcp_pose['quaternion_wxyz'])
        link = np.asarray(tcp_pose['position']) - geom.rot(quat) @ np.asarray(rescue_skills.TCP_OFFSET)
        was, was_q = np.asarray(self.eef[arm]['position']), self.eef[arm]['quaternion_wxyz']
        rows = max(1, math.ceil(float(np.linalg.norm(link - was)) / 0.02))
        self._skill_used += rows
        self.step += rows
        if self.grip == arm:
            def axis(q):
                return geom.rot(q)[:, 2]
            psi0, psi1 = (math.atan2(axis(q)[1], axis(q)[0]) for q in (was_q, quat))
            held = _rot2(psi0).T @ (np.asarray(self.block['xy']) - was[:2])
            self.block['xy'] = list(link[:2] + _rot2(psi1) @ held)
            self.block['yaw'] += _wrap(psi1 - psi0)
        self.eef[arm].update(position=[float(v) for v in link], quaternion_wxyz=[float(v) for v in quat])
        return {'reached': True, 'blocked': False, 'refused': None, 'rows': rows}

    def frame(self):
        def entry(item):
            return {'pos': [*item['xy'], item['z']], 'quat': [math.cos(item['yaw'] / 2), 0.0, 0.0, math.sin(item['yaw'] / 2)]}
        return {'truth': {'objects': {'t': entry(self.block), 'target_t': entry(self.pad)}}, 'eef': self.eef, 'step': self.step}


def exact(world, wrong_way=False):
    def locate(label):
        item = world.pad if label == 'target_t' else world.block
        turn = 180.0 if wrong_way and label == 't' else 0.0
        return {'pos': [*item['xy'], item['z']], 'yaw': [{'deg': math.degrees(item['yaw']) + turn, 'score': 0.9},
                                                         {'deg': math.degrees(item['yaw']) + turn + 180.0, 'score': 0.4}],
                'confidence': 0.9, 'views': 2, 'note': 'clear'}
    return locate


def stub_read(world, provider, label):
    """api.locate's three steps, on the world's hold."""
    provider_rows = rescue_locate.serve(provider, {'phase': 'observe', 'label': label, 'cameras': None, 'near': None, 'crops': False}, world.frame())[0]['delay_rows']
    world._hold(provider_rows)
    return rescue_locate.serve(provider, {'phase': 'read'}, world.frame())[0]


def test_locate_is_there_only_when_listed_with_its_block():
    assert validate_review(VALID)['rescue_skills'] == SKILLS_ON
    assert validate_review({**VALID, 'rescue_skills': LOCATE_ON})['rescue_skills'] == LOCATE_ON
    assert 'pose_locate' not in rescue_skills.worker_config(cfg(), True, LIMITS)
    assert 'skill_locate' not in rescue_skills.worker_config(cfg(), True, LIMITS)['rpc_methods']
    on = rescue_skills.worker_config(cfg(**LOCATE_ON), False, LIMITS)
    assert on['pose_locate'] is True and 'skill_locate' in on['rpc_methods'] and {'locate', 'grip_drag_obs'} <= set(on['source_methods'])
    assert 'api.locate' not in rescue_skills.tool_text(cfg(model_cells=True))
    assert 'api.grip_drag_obs' not in rescue_skills.tool_text(cfg(model_cells=True))
    assert 'api.grip_drag_obs' in rescue_skills.tool_text(cfg(**{**LOCATE_ON, 'model_cells': True}))
    assert rescue_skills.cell_row_limit(cfg(**{**LOCATE_ON, 'model_cells': True}), 32) == (400, 400)
    assert 'grip_drag_obs' not in rescue_cell._model_methods(cfg(model_cells=True))
    for block, message in (
            ({**SKILLS_ON, 'primitives': ['grip_drag_obs']}, 'need locate'),
            ({**SKILLS_ON, 'primitives': ['locate']}, 'go together'),
            ({**SKILLS_ON, 'locate': {'provider': 'dev_stub'}}, 'go together'),
            ({**LOCATE_ON, 'locate': {'provider': 'truth'}}, 'provider one of'),
            ({**LOCATE_ON, 'locate': {'provider': 'dev_stub', 'x': 1}}, 'provider one of'),
            ({**LOCATE_ON, 'locate': {'provider': 'dev_stub', 'noise_seed': 'a'}}, 'noise_seed')):
        with pytest.raises(ValueError, match=message):
            validate_review({**VALID, 'rescue_skills': block})


def test_locate_is_not_two_things_at_once():
    with pytest.raises(ValueError, match='not both'):
        rescue_skills.validate_rescue_skills(LOCATE_ON, {**VALID, 'rescue_progress': {}})


def test_grip_drag_obs_names_no_truth_and_the_stub_stays_on_the_host():
    tree = ast.parse(Path(rescue_skills.__file__).read_text())
    seen = 0
    for node in tree.body:
        name = getattr(node, 'name', '')
        if name.startswith(('_gdo_', '_Gdo')):
            seen += 1
            for sub in ast.walk(node):
                assert not (isinstance(sub, ast.Attribute) and sub.attr in ('truth', '_poses', '_run_skill', 'end_flag', 'success', 'probe')), (name, sub.lineno)
                assert not (isinstance(sub, ast.Name) and sub.id in ('SkillPoses', 'truth')), (name, sub.lineno)
                assert not (isinstance(sub, ast.Constant) and sub.value in ('objects', 'success_checks', 'scene', 'truth')), (name, sub.lineno)
    assert seen > 15
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert 'rescue_locate' not in ast.dump(node)


@pytest.mark.parametrize('block, pad', OBS_CASES)
def test_grip_drag_obs_finishes_and_says_so(block, pad):
    world = ObsWorld(block, pad)
    world.locate = exact(world)
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert out['passed'] and out['status'] == 'passed', out
    kept = rescue_skills._gd_error(world.block, world.pad)
    assert kept[0] < 0.002 and abs(kept[1]) < 0.02
    grips = [e for e in out['result']['log'] if 'stage' in e]
    assert grips[0]['probe_m'] and grips[0]['co_move'] is True
    assert [r['event'] for r in world.records] == ['call', 'check'] and 'truth_before' not in world.records[0] and 'truth_after' not in world.records[1]


def test_grip_drag_obs_notices_a_miss_and_recovers():
    world = ObsWorld(*OBS_CASES[0])
    good = exact(world)
    shots = {'left': 1}

    def locate(label):
        reading = good(label)
        if label == 't' and shots['left']:
            shots['left'] = 0
            reading['pos'][0] += 0.07 * math.cos(world.block['yaw'])
            reading['pos'][1] += 0.07 * math.sin(world.block['yaw'])
        return reading
    world.locate = locate
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    grips = [e for e in out['result']['log'] if 'stage' in e]
    assert grips[0]['grip_miss'] and grips[0]['drag_steps'] == 0
    assert out['passed'] and not any(e['grip_miss'] for e in grips[1:])


def test_grip_drag_obs_stops_on_a_grip_that_does_not_carry():
    block, pad = OBS_CASES[0]
    world = ObsWorld(block, pad, slippery=True)
    world.locate = exact(world)
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert out['result']['stop'] == 'no_progress' and not out['passed']
    assert rescue_skills._gd_error(world.block, world.pad)[0] == rescue_skills._gd_error(block, pad)[0]


def test_grip_drag_obs_does_not_pass_the_wrong_way_round():
    block, pad = OBS_CASES[0]
    world = ObsWorld({'xy': list(pad['xy']), 'yaw': pad['yaw'], 'z': block['z']}, pad)
    locate = exact(world, wrong_way=True)
    assert not rescue_skills._gdo_check(world, {'last_reading': rescue_skills._gdo_plain(locate('t')), 'pad': rescue_skills._gdo_plain(locate('target_t'))})[0]
    assert rescue_skills._gdo_check(world, {'last_reading': rescue_skills._gdo_plain(exact(world)('t')), 'pad': rescue_skills._gdo_plain(locate('target_t'))})[0]


@pytest.mark.parametrize('confidence, passed', ((0.6, False), (0.9, True)))
def test_grip_drag_obs_calls_the_block_there_only_on_readings_above_the_providers_line(confidence, passed):
    """H-PT-g round 1, standard g0: readings of 0.57..0.64 put the block on the pad and the skill passed; the real locate's clear readings scored 1.00."""
    block, pad = OBS_CASES[0]
    world = ObsWorld({'xy': list(pad['xy']), 'yaw': pad['yaw'], 'z': block['z']}, pad)
    world._locate_done_confidence = 0.9
    good = exact(world)
    world.locate = lambda label: {**good(label), 'confidence': confidence}
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert out['passed'] is passed and out['result']['stop'] == ('there' if passed else 'unsure'), out['result']['stop']
    assert out['measures']['sure'] is passed and out['measures']['confidence_read'] == confidence
    world = ObsWorld({'xy': list(pad['xy']), 'yaw': pad['yaw'], 'z': block['z']}, pad)
    good = exact(world)
    world.locate = lambda label: {**good(label), 'confidence': confidence}
    assert rescue_skills._gdo_call(world, 't', 0, 600)['passed'], 'without a provider line the acting line (0.5) still decides'


def test_only_the_real_locate_raises_the_line_for_there():
    perception = {**LOCATE_ON, 'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert rescue_skills.worker_config(cfg(**perception), False, LIMITS)['locate_done_confidence'] == 0.9
    assert 'locate_done_confidence' not in rescue_skills.worker_config(cfg(**LOCATE_ON), False, LIMITS)
    assert 'locate_done_confidence' not in rescue_skills.worker_config(cfg(), False, LIMITS)


def test_grip_drag_obs_takes_nothing_as_a_low_reading():
    world = ObsWorld(*OBS_CASES[0])
    good = exact(world)
    world.locate = lambda label: None if label == 't' else good(label)
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert not out['passed'] and out['result']['stop'] == 'cut_short'
    assert sum('low_confidence' in e for e in out['result']['log']) == rescue_skills.GDO_RAISES + 1


def test_grip_drag_obs_gives_no_verdict_when_the_host_stops():
    world = ObsWorld(*OBS_CASES[0])
    world.locate = exact(world)
    hold, calls = world._hold, {'n': 0}

    def hold_until(steps=1, gripper=None, arm=None):
        calls['n'] += 1
        if calls['n'] < 12:
            hold(steps, gripper, arm)
    world._hold = hold_until
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert out['status'] == 'host_ended' and not out['passed'] and out['result']['last_reading'] is None


def test_grip_drag_obs_refuses_on_too_few_rows_and_records_a_failure():
    world = ObsWorld(*OBS_CASES[0])
    world.locate = exact(world)
    world._state = lambda: {'remaining_rows': 399}
    out = rescue_skills._gdo_call(world, 't', None, 400)
    assert out['status'] == 'refused' and world._skill_used == 0 and not world.records
    world = ObsWorld(*OBS_CASES[0])

    def broken(label):
        raise KeyError(label)
    world.locate = broken
    out = rescue_skills._gdo_call(world, 't', 0, 600)
    assert out['status'] == 'error' and 'KeyError' in out['error'] and world.records[-1]['status'] == 'error'


def test_the_stub_gives_what_its_spec_says_in_the_perception_lines_fields():
    block, pad = OBS_CASES[0]
    far = {'xy': [0.05, 0.02], 'yaw': 0.4, 'z': 0.7725}
    errors, yaws = [], []
    for n in range(600):
        world = ObsWorld(far, pad)
        provider = rescue_locate.DevStub({'noise_seed': n, 'case': 'c'})
        a, b = stub_read(world, provider, 't'), stub_read(world, provider, 't')
        assert a['pos'] == b['pos'] and a['yaw'] == b['yaw'], 'same scene, same reading'
        assert set(a) == {'pos', 'yaw', 'confidence', 'views', 'note'} and set(a['yaw'][0]) == {'deg', 'score'} and len(a['yaw']) == 2
        assert a['yaw'][0]['score'] > a['yaw'][1]['score'] and a['note'] == 'clear'
        assert a['confidence'] >= rescue_skills.GDO_CONFIDENCE_MIN and a['views'] >= rescue_skills.GDO_VIEWS_MIN
        errors.append(math.dist(a['pos'][:2], far['xy']))
        yaws.append(abs(math.degrees(_wrap(math.radians(a['yaw'][0]['deg']) - far['yaw']))))
    assert 1.4 < np.median(errors) * 1e3 < 2.5 and 5.0 < np.percentile(errors, 90) * 1e3 < 8.0
    assert 0.35 < np.median(yaws) < 0.75 and 2.5 < np.percentile(yaws, 90) < 4.5
    near = {'xy': [-0.2995, -0.2023], 'yaw': 0.1, 'z': 0.7725}
    readings = [stub_read(ObsWorld(near, pad), rescue_locate.DevStub({'noise_seed': n, 'case': 'c'}), 't') for n in range(60)]
    seen = [r for r in readings if r is not None]
    assert 5 < len(readings) - len(seen) < 30
    assert all(r['confidence'] < rescue_skills.GDO_CONFIDENCE_MIN and r['views'] == 1 and 'hidden' in r['note'] for r in seen)
    world = ObsWorld(far, pad)
    stub_read(world, rescue_locate.DevStub({'noise_seed': 1, 'case': 'c'}), 't')
    assert world._skill_used == rescue_locate.DELAY_ROWS


def test_the_stub_holds_the_kinematic_world_to_its_side_lines_numbers():
    good = false_pass = 0
    for n in range(20):
        for block, pad in OBS_CASES:
            world = ObsWorld(block, pad)
            provider = rescue_locate.DevStub({'noise_seed': n, 'case': block['xy'][0]})
            world.locate = lambda label, w=world, p=provider: stub_read(w, p, label)
            out = rescue_skills._gdo_call(world, 't', n, 600)
            xy, yaw = rescue_skills._gd_error(world.block, world.pad)
            true = xy < 0.007 and abs(math.degrees(yaw)) < 7.0
            good += true
            false_pass += out['passed'] and not true
    assert good >= 36 and false_pass <= 1


def test_locate_asks_holds_and_reads_and_a_refusal_is_a_refusal():
    calls = []

    class Api(SkillMethods):
        def _call(self, method, params):
            calls.append((method, params))
            if method == 'skill_locate' and params['phase'] == 'observe':
                return {'delay_rows': 5}
            if method == 'skill_locate':
                return {'pos': [0, 0, 0], 'yaw': [], 'confidence': 1.0, 'views': 2, 'note': 'clear'}
            return {'executed_rows': params['steps']}
    api = Api()
    assert api.locate('t', near=np.array([.1, .2, .3]))['note'] == 'clear'
    assert [c[0] for c in calls] == ['skill_locate', 'skill_hold', 'skill_locate'] and calls[1][1]['steps'] == 5
    assert calls[0][1] == {'phase': 'observe', 'label': 't', 'cameras': None, 'near': [.1, .2, .3], 'crops': False} and calls[2][1] == {'phase': 'read'}
    assert api._skill_used == 5

    class Refused(Api):
        def _call(self, method, params):
            raise RuntimeError('primitive not completed: locate: no such label')
    with pytest.raises(rescue_skills.SkillRefused, match='no such label'):
        Refused().locate('t')
    api._skill_budget, api._skill_used = 5, 3  # the hold's rows count: out of them is the budget's word, not a refusal
    with pytest.raises(rescue_skills.BudgetExhausted):
        api.locate('t')


def test_serve_refuses_what_is_not_locates_input():
    world = ObsWorld(*OBS_CASES[0])
    provider = rescue_locate.make({'provider': 'dev_stub', 'noise_seed': 3})
    base = {'phase': 'observe', 'label': 't', 'cameras': None, 'near': None, 'crops': False}
    for bad, message in (({**base, 'label': 1}, 'a label'), ({**base, 'crops': 1}, 'a label'), ({**base, 'cameras': 'cam_head'}, 'cameras'),
                         ({**base, 'near': [1, 2]}, 'near'), ({'phase': 'x'}, 'takes'), ({'phase': 'read', 'x': 1}, 'takes'),
                         ({**base, 'crops': True}, 'no images')):
        with pytest.raises(ValueError, match=message):
            rescue_locate.serve(provider, bad, world.frame())
    with pytest.raises(ValueError, match='before observe'):
        rescue_locate.serve(provider, {'phase': 'read'}, world.frame())
    with pytest.raises(KeyError):
        rescue_locate.serve(provider, {**base, 'label': 'shoe'}, world.frame())


def test_api_locate_is_the_primitive_only_when_listed(tmp_path):
    calls = []

    class Api(rescue_skills.SkillRescueApi):
        def _call(self, method, params):
            calls.append(method)
            return {'delay_rows': 0} if method == 'skill_locate' else None
    Api(None, {'templates': {}, 'limits': {}}).locate('a car')
    assert calls == ['locate']
    calls.clear()
    Api(None, {'templates': {}, 'limits': {}, 'pose_locate': True}).locate('t')
    assert calls == ['skill_locate', 'skill_locate']


@KERNEL
def test_a_real_worker_calls_locate_and_cannot_name_what_is_behind_it(tmp_path):
    asked = []

    class Host:
        def rpc(self, method, params):
            asked.append(method)
            if method == 'skill_locate':
                return {'delay_rows': 5} if params['phase'] == 'observe' else {'pos': [0.1, 0.2, 0.3], 'yaw': [{'deg': 1.0, 'score': 0.9}, {'deg': 181.0, 'score': 0.1}], 'confidence': 0.8, 'views': 2, 'note': 'clear'}
            return {'executed_rows': params['steps']}
    skills = skills_for(True, primitives=['locate'], truth_in_cell=False, locate={'provider': 'dev_stub'})
    cells = PlannerCells(tmp_path / 'worker', enabled=True, cpu_seconds=10, methods=RESCUE_METHODS, skills=skills)
    try:
        cells.submit('c', "def rescue(api):\n    return api.locate('t')['note']\nresult = rescue(robot)\n")
        result = serve(cells, Host())
    finally:
        cells.close()
    assert result['status'] == 'completed' and result['value'] == 'clear', result
    assert asked == ['skill_locate', 'skill_hold', 'skill_locate']
    with pytest.raises(ValueError, match='private'):
        planner_cells.validate_source("def rescue(api):\n    return api._locate_call({})\nresult = rescue(robot)\n", frozenset(skills['source_methods']))


LOCATES = """
def rescue(api):
    first = api.locate('car')
    try:
        api.locate('shoe')
        unknown = 'read'
    except ValueError as e:
        unknown = 'refused'
    return {'first': first, 'unknown': unknown}
"""


@KERNEL
async def test_a_model_cell_locates_through_the_kernel_and_the_stubs_errors_stay_on_the_host(config, observation, tmp_path):
    rest = {'pos': [0.5, -0.1, 0.3], 'quat': [1, 0, 0, 0]}
    spec = {**LOCATE_ON, 'primitives': ['locate'], 'model_cells': True, 'truth_in_cell': False}
    events, _, _ = await drive(config, observation, tmp_path, run_cell(LOCATES, 80), scene_truth(rest), rescue_cell_rows=80, rescue_skills=spec)
    [result] = payloads(events, 'rescue_cell_result')
    assert result['status'] == 'completed', result
    first = result['value']['first']
    assert set(first) == {'pos', 'yaw', 'confidence', 'views', 'note'} and result['value']['unknown'] == 'refused'
    assert math.dist(first['pos'][:2], rest['pos'][:2]) < 0.05
    [record] = payloads(events, 'rescue_skill_locate')
    assert record['label'] == 'car' and 'error_xy_m' in record
    assert [p['method'] for p in payloads(events, 'rescue_cell_primitive') if p['status'] == 'executed'][:1] == ['skill_hold']


# -- yaw_gate_place_obs2: L3/skill-merge.md, skillsurface 069d1075's pack/port/yaw_gate_place_obs2.py -------------------------------

PACK_ON = {**SKILLS_ON, 'primitives': ['locate', 'yaw_gate_place_obs2'],
           'locate': {'provider': 'dev_stub_independent', 'noise_seed': 1040, 'flip_p': 0.1, 'front_local': {'car': [0, 1, 0]}}}
TABLE_Z, BOX_Z = 0.765, 0.765


def _z_quat(yaw_deg):
    a = math.radians(yaw_deg)
    return [math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)]


class PackWorld:
    """A rigid stand-in, to walk the skill's code: the item follows the tool while gripped, lands flat under it on an open and is gripped on a close within 3 cm; the
    tool stops above the table, higher with the item in hand, which is the residual the probes read. Says nothing about physics."""

    def __init__(self, budget=260, provider=None, shift=None, silent=()):
        q = rescue_skills._ygo_down_quat(-178.0)
        self.link = {'right': np.asarray(geom.link_for_tcp([0.157, -0.125, 1.044], q), dtype=float), 'left': np.array([-0.3, -0.35, 0.92])}
        self.quat = {'right': np.asarray(q, dtype=float), 'left': np.array([0.707, 0.0, 0.0, 0.7072])}
        self.command = {'right': 0.578, 'left': 1.0}
        self.opening = {'right': 0.58, 'left': 1.0}
        self.held, self.item, self.item_yaw = True, np.array([0.147, -0.1326, 1.0573]), 180.0
        self.rel = self.item - self.tcp('right')
        self.objects = {'box': {'pos': [-0.03, -0.0278, BOX_Z], 'quat': _z_quat(89.8)},
                        'hammer': {'pos': [-0.02, -0.03, 0.80], 'quat': _z_quat(10.0)},
                        'electric_toothbrush': {'pos': [0.0, -0.45, 0.78], 'quat': _z_quat(0.0)}}
        self.budget, self.used, self.calls, self.asked, self.records = budget, 0, [], [], []
        self.provider = provider or rescue_locate.make({'provider': 'dev_stub_independent', 'noise_seed': 3, 'flip_p': 0.0, 'front_local': {'car': [1, 0, 0]}})
        self.shift, self.silent, self.slip_at = shift, set(silent), None

    def tcp(self, arm):
        return np.asarray(geom.tool_center({'pos': list(self.link[arm]), 'quat': list(self.quat[arm])}))

    def heading(self, arm='right'):
        z = geom.rot(self.quat[arm])[:, 2]
        return math.degrees(math.atan2(z[1], z[0]))

    def truth_now(self):
        return {'objects': {**self.objects, 'car': {'pos': [float(v) for v in self.item], 'quat': _z_quat(self.item_yaw)}}}

    def state(self):
        return {'native_step': self.used, 'remaining_rows': self.budget - self.used,
                'eef': {a: {'position': [float(v) for v in self.link[a]], 'quaternion_wxyz': [float(v) for v in self.quat[a]],
                            'gripper_opening': self.opening[a], 'gripper_command': self.command[a]} for a in self.link},
                'initial_eef': {}}

    def _carry(self):
        if self.held:
            self.item = self.tcp('right') + self.rel

    def _set_pose(self, arm, position, quaternion):
        before = self.heading(arm)
        self.link[arm], self.quat[arm] = np.asarray(position, dtype=float), np.asarray(quaternion, dtype=float)
        if arm == 'right':
            floor = TABLE_Z + (0.015 if self.held else 0.008)  # the probes read this as a residual
            lift = floor - float(self.tcp(arm)[2])
            if lift > 0.0:
                self.link[arm] = self.link[arm] + np.array([0.0, 0.0, lift])
            if self.held:
                self.item_yaw = (self.item_yaw + self.heading(arm) - before + 180.0) % 360.0 - 180.0
                self._carry()

    def _grip(self, arm, gripper):
        if arm != 'right' or gripper in (None, 'keep'):
            return
        if gripper == 'open':
            self.command[arm], self.opening[arm] = 1.0, 1.0
            if self.held:
                self.held = False
                inside = rescue_skills._ygo_inside(self.item[:2], rescue_skills._ygo_box({'pos': self.objects['box']['pos'], 'yaw': [{'deg': 179.8}]})['corners'], 0.0)
                self.item = np.array([self.item[0], self.item[1], BOX_Z + (0.045 if inside else 0.0237)])
        else:
            self.command[arm] = 0.0
            near = math.dist(self.tcp(arm), self.item) < 0.03
            self.opening[arm] = 0.58 if near else 0.0
            if near:
                self.held, self.rel = True, self.item - self.tcp(arm)

    def rpc(self, method, params):
        self.calls.append(method)
        if method in ('truth', 'poses'):
            raise AssertionError('the skill read the truth')
        if method == 'state':
            assert params in ({}, {'yaw_gate': True})
            return self.state()
        if method == 'skill_record':
            self.records.append(params)
            return {'recorded': True}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked.append(params)
                if params['label'] in self.silent:
                    self.provider.asked = None
                    self.silent_now = True
                    return {'delay_rows': 0}
                self.silent_now = False
            elif getattr(self, 'silent_now', False):
                return None
            frame = {'truth': self.truth_now(), 'eef': self.state()['eef'], 'step': self.used}
            reply = rescue_locate.serve(self.provider, params, frame)[0]
            if params['phase'] == 'read' and reply is not None and self.shift is not None and self.asked[-1]['label'] == 'car' and not self.held:
                reply['pos'][0] += self.shift
            return reply
        assert params.pop('yaw_gate') is True
        steps = params['steps']
        if self.used + steps > self.budget:
            raise RuntimeError('primitive not completed: no rows')
        self.used += steps
        if method == 'skill_eef':
            self._set_pose(params['arm'], params['position'], params['quaternion_wxyz'])
            self._grip(params['arm'], params['gripper'])
            if self.slip_at is not None and self.used >= self.slip_at:
                self.slip_at, self.held = None, False
                self.opening['right'] = 0.0
        elif method == 'skill_hold':
            self._grip(params['arm'], params['gripper'])
        else:
            self.command[params['arm']] = params['command']
        return {'executed_rows': steps, 'state': self.state()}


class PackApi(SkillMethods):
    limits = LIMITS

    def __init__(self, world):
        self.world = world

    def _call(self, method, params):
        return self.world.rpc(method, dict(params))


def obs2(world, seed=0, **more):
    return PackApi(world).yaw_gate_place_obs2('car', 'right', seed=seed, others=['electric_toothbrush', 'hammer'], **more)


def test_the_independent_stub_draws_what_the_side_line_drew():
    """069d1075, results/OBS2/s40: the first two reads of noise seed 1040."""
    provider = rescue_locate.make({'provider': 'dev_stub_independent', 'noise_seed': 1040, 'flip_p': 0.1, 'front_local': {'car': [0, 1, 0]}})
    world = PackWorld(provider=provider)
    frame = {'truth': world.truth_now(), 'eef': world.state()['eef'], 'step': 638}
    base = {'phase': 'observe', 'cameras': None, 'near': [0.1, 0.2, 0.3], 'crops': False}
    records = []
    for label in ('car', 'box'):
        assert rescue_locate.serve(provider, {**base, 'label': label}, frame) == ({'delay_rows': 0}, None)
        reading, record = rescue_locate.serve(provider, {'phase': 'read'}, frame)
        assert set(reading) == {'pos', 'yaw', 'confidence', 'views', 'note'} and reading['yaw'][0]['score'] == 0.8 and reading['yaw'][1]['score'] == 0.6
        records.append(record)
    assert [r['yaw_err'] for r in records] == [3.3, -1.5] and not any(r['flipped'] for r in records)
    rescue_locate.serve(provider, {**base, 'label': 'shoe'}, frame)
    assert rescue_locate.serve(provider, {'phase': 'read'}, frame)[0] is None
    with pytest.raises(ValueError, match='no images'):
        rescue_locate.serve(provider, {**base, 'label': 'car', 'crops': True}, frame)


def test_yaw_gate_place_obs2_is_there_only_when_listed_with_locate():
    assert validate_review({**VALID, 'rescue_skills': PACK_ON})['rescue_skills'] == PACK_ON
    assert 'yaw_gate_place_obs2' not in rescue_cell._model_methods(cfg(model_cells=True))
    assert 'api.yaw_gate_place_obs2' not in rescue_skills.tool_text(cfg(model_cells=True))
    assert 'api.yaw_gate_place_obs2' in rescue_skills.tool_text(cfg(**{**PACK_ON, 'model_cells': True}))
    assert 'skill_opening' in rescue_skills.worker_config(cfg(**PACK_ON), False, LIMITS)['rpc_methods']
    assert rescue_skills.cell_row_limit(cfg(**{**PACK_ON, 'model_cells': True}), 32) == (260, 400)
    for block, message in (({**SKILLS_ON, 'primitives': ['yaw_gate_place_obs2']}, 'need locate'),
                           ({**PACK_ON, 'locate': {'provider': 'dev_stub_independent', 'case': 'x'}}, 'provider one of'),
                           ({**LOCATE_ON, 'locate': {'provider': 'dev_stub', 'flip_p': 0.1}}, 'provider one of'),
                           ({**PACK_ON, 'locate': {'provider': 'dev_stub_independent', 'flip_p': 'x'}}, 'flip_p')):
        with pytest.raises(ValueError, match=message):
            validate_review({**VALID, 'rescue_skills': block})
    assert rescue_cell.RescueCell.guard_exempt({'method': 'skill_eef', 'params': {'yaw_gate': True}}) == ('handback', 'wrist_turn')


def test_yaw_gate_place_obs2_names_no_truth():
    tree = ast.parse(Path(rescue_skills.__file__).read_text())
    seen = 0
    for node in tree.body:
        name = getattr(node, 'name', '')
        if name.startswith(('_ygo_', '_Ygo')):
            seen += 1
            for sub in ast.walk(node):
                assert not (isinstance(sub, ast.Attribute) and sub.attr in ('truth', '_poses', '_run_skill', '_rest_pose', '_box_geometry', 'probe')), (name, sub.lineno)
                assert not (isinstance(sub, ast.Name) and sub.id in ('SkillPoses', 'truth')), (name, sub.lineno)
                assert not (isinstance(sub, ast.Constant) and sub.value in ('objects', 'qualifies', 'success_checks', 'scene', 'truth')), (name, sub.lineno)
    assert seen >= 10


def test_yaw_gate_place_obs2_walks_to_the_box_and_says_so():
    world = PackWorld()
    out = obs2(world, seed=1)
    assert out['status'] == 'passed' and out['passed'] and out['result']['outcome'] == 'done', (out['status'], out['error'], out['result'] and out['result']['outcome'])
    assert out['rows_used'] == world.used <= 260
    assert out['measures']['accepted'] and out['result']['proxy']['in_box']
    assert not world.held and 'truth' not in world.calls and 'poses' not in world.calls
    tags = [entry['tag'] for entry in out['result']['trace']]
    assert tags.index('down_spot') < tags.index('closed') < tags.index('turned') < tags.index('opened')
    assert [r['event'] for r in world.records] == ['call', 'check'] and 'truth_before' not in world.records[0] and 'truth_after' not in world.records[1]


def test_yaw_gate_place_obs2_sets_down_on_contact_clear_of_box_and_others():
    world = PackWorld()
    result = obs2(world, seed=1)['result']
    down = next(entry for entry in result['trace'] if entry['tag'] == 'down_spot')
    assert down['extra']['touched'] is not None and down['extra']['residual_mm'] > down['extra']['base_mm']
    box = rescue_skills._ygo_box({'pos': world.objects['box']['pos'], 'yaw': [{'deg': 179.8}]})
    spot = rescue_skills._ygo_set_down_spot('right', box, [np.array(world.objects['hammer']['pos'][:2])])
    assert rescue_skills._ygo_clearance(spot, box['corners']) >= rescue_skills.YGO_SPOT_CLEAR_M
    assert 0.20 <= math.dist(spot, rescue_skills.YGP_ARM_BASE['right']) <= 0.36
    blocked = rescue_skills._ygo_set_down_spot('right', box, [np.array(rescue_skills.YGO_ARM_HOME['right']) + np.array([dx, dy]) for dx in np.arange(-0.2, 0.21, 0.05) for dy in np.arange(-0.2, 0.21, 0.05)])
    assert blocked is None


def test_yaw_gate_place_obs2_says_where_it_looks():
    world = PackWorld()
    obs2(world, seed=1)
    asked = {}
    for params in world.asked:
        asked.setdefault(params['label'], []).append(params['near'])
    assert asked['box'][0] is None and asked['hammer'][0] is None  # nothing to remember yet
    assert all(near is not None for near in asked['box'][3:]) and asked['hammer'][1] is not None
    assert all(near is not None for near in asked['car'])  # the tool centre, or where it let go
    first = world.asked[0]
    assert first['label'] == 'car' and math.dist(first['near'], [0.157, -0.125, 1.044]) < 1e-6


def test_yaw_gate_place_obs2_stops_on_what_it_can_tell():
    world = PackWorld()
    world.slip_at = 115  # into the turn, after the second grasp
    out = obs2(world, seed=1)
    assert out['result']['outcome'] == 'lost_in_turn' and out['status'] == 'failed' and not out['passed']
    assert world.used < 158
    out = obs2(PackWorld(shift=0.08), seed=1)
    assert out['result']['outcome'] == 'closed_on_nothing'
    out = obs2(PackWorld(silent=['box']), seed=1)
    assert out['result']['outcome'] == 'box_not_located'
    out = obs2(PackWorld(silent=['car']), seed=1)
    assert out['result']['outcome'] == 'not_in_hand'


def test_yaw_gate_place_obs2_refuses_and_runs_out_as_a_status():
    world = PackWorld(budget=100)
    out = obs2(world)
    assert out['status'] == 'refused' and world.used == 0 and not world.records
    world = PackWorld()
    world.opening['right'] = 0.05
    out = obs2(world)
    assert out['status'] == 'precondition_failed' and out['result'] is None and world.used == 0
    world = PackWorld()
    out = obs2(world, seed=1, budget=40)
    assert out['status'] == 'budget_exhausted' and not out['passed'] and out['rows_used'] <= 40
    api = PackApi(PackWorld())
    assert api._yaw_gate is False
    api.yaw_gate_place_obs2('car', 'right', seed=1)
    assert api._yaw_gate is False and api._skill_budget is None


def test_yaw_gate_place_obs2_takes_a_label_and_an_arm():
    with pytest.raises(ValueError, match='object label'):
        PackApi(PackWorld()).yaw_gate_place_obs2('car', 'middle')


@KERNEL
def test_a_real_worker_runs_yaw_gate_place_obs2_inside_its_lifetime_cpu(tmp_path):
    world = PackWorld()
    cells = PlannerCells(tmp_path / 'worker', enabled=True, cpu_seconds=10, methods=RESCUE_METHODS,
                         skills=skills_for(True, primitives=['locate', 'yaw_gate_place_obs2'], truth_in_cell=False, locate=PACK_ON['locate']))
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    try:
        cells.submit('c', "def rescue(api):\n    return api.yaw_gate_place_obs2('car', 'right', seed=1, others=['hammer'])\nresult = rescue(robot)\n")
        result = serve(cells, world)
    finally:
        cells.close()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    assert result['status'] == 'completed' and result['value']['status'] == 'passed', result
    used = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    print(f'yaw_gate_place_obs2 worker CPU {used:.2f} s, {world.used} rows')
    assert used < 8


def test_yaw_gate_place_obs2_keeps_the_right_arm_and_measures_the_left():
    """skillsurface 95fa9c56, the one change in obs3: the left arm's gap is no longer the right arm's mirror."""
    def mirror_era(arm, start, turn):
        for k in range(37):
            h = rescue_skills._ygp_wrap(start + turn * k / 36.0)
            h = h if arm == 'right' else rescue_skills._ygp_wrap(180.0 - h)
            if -90.0 < h < 0.0:
                return False
        return True
    for start in range(-180, 180, 7):
        for turn in range(-170, 171, 17):
            assert rescue_skills._ygo_arc_clear('right', float(start), float(turn)) == mirror_era('right', float(start), float(turn))
    assert rescue_skills._ygo_arc_clear('left', -175.0, 0.0) and rescue_skills._ygo_arc_clear('left', -25.0, 0.0)
    assert not rescue_skills._ygo_arc_clear('left', -165.0, 0.0) and not rescue_skills._ygo_arc_clear('left', -35.0, 0.0)
    assert not mirror_era('left', -179.3, 0.0)
    for read, eps in ((-179.3, 26.9), (-177.2, 30.5)):  # the side line's seeds 50 and 51, no_reachable_turn before
        plan = rescue_skills._ygo_plan_turn('left', read, eps, 30.0, 0.0)
        assert plan is not None and -165.0 < plan[1] < -140.0, plan



def test_locked_objects_refuse_skills_and_nearby_targets():
    poses = {'locked': {'t': {'pos': [0.1, -0.2, 0.77]}}}  # api.state()['locked']: positions at the lock
    assert 'locked' in rescue_skills.locked_refusal(poses, object='t')
    assert rescue_skills.locked_refusal(poses, object='car') is None
    assert 'locked t' in rescue_skills.locked_refusal(poses, target=[0.12, -0.18, 0.80])
    assert rescue_skills.locked_refusal(poses, target=[0.4, 0.0, 0.9]) is None
    assert rescue_skills.locked_refusal({}, object='t', target=[0, 0, 0]) is None


def test_an_opening_command_means_at_least_this_tight():
    """L3 round 4 p2: a real grip at 0.125 and yaw_gate_place's 0.40 refused it as loosening, and the skill failed."""
    made = rescue_cell.RescueCell.__new__(rescue_cell.RescueCell)

    def motion(ledger, command, steps=1):
        packet = {'current_eef': {'right': {'gripper_command': ledger}}}
        return made._skill_motion('skill_opening', {'arm': 'right', 'command': command, 'steps': steps}, {}, ('right',), LIMITS, packet)

    with pytest.raises(rescue_cell.TightEnough):
        motion(0.125, 0.40)
    with pytest.raises(rescue_cell.TightEnough):
        motion(0.40, 0.40)
    assert motion(0.578, 0.40) == (1, 'skill tighten rows')
    assert motion(0.578, 0.40, steps=2) == (2, 'skill tighten rows')
    assert not issubclass(rescue_cell.TightEnough, (ValueError, TypeError, KeyError))  # nothing that refuses a primitive catches it
    for ledger, command in ((0.125, 1.5), (0.125, -0.1), (0.125, float('nan')), (0.125, '0.4'), (0.9, 0.95), (0.9, 0.4)):
        with pytest.raises(ValueError, match='tightens a grip'):
            motion(ledger, command)
    with pytest.raises(ValueError, match='rows'):
        motion(0.125, 0.40, steps=0)  # the rest of the check comes first


def test_yaw_gate_place_goes_on_from_a_grip_already_tight():
    class Tight(YawWorld):
        def rpc(self, method, params):
            if method == 'skill_opening':
                self.calls.append((method, copy.deepcopy(params)))
                return {'status': 'known_receipt', 'executed_rows': 0, 'native_step': self.step, 'state': self.state()}
            return super().rpc(method, params)

    tight, usual = Tight(), YawWorld()
    out = Scripted(tight).yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)
    base = Scripted(usual).yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)
    assert out['status'] == 'passed' and out['result']['outcome'] == 'done', out
    assert out['rows_used'] == base['rows_used'] - 2 and [m for m, _ in tight.calls].count('skill_opening') == 1


def test_observed_only_tool_text_names_only_what_the_cell_has():
    def text(primitives):
        return rescue_skills.tool_text({'review': {'rescue_skills': {**SKILLS_ON, 'model_cells': True, 'primitives': primitives},
                                                   'takeover_program': {'observed_only': True}}})
    assert text([]) == ''
    assert 'api.move_to' in text(['move_to']) and 'truth' not in text(['move_to']) and 'regrasp' not in text(['move_to'])
    cfg = {'review': {'rescue_skills': {**SKILLS_ON, 'model_cells': True, 'truth_in_cell': False, 'primitives': []}}}
    assert rescue_skills.source_methods(cfg, True) == []
    with pytest.raises(ValueError, match='unsupported cell attribute'):
        rescue_cell.check_source('def rescue(api):\n    return api.truth()\n', rescue_cell.RESCUE_METHODS)


# ---------------------------------------------------------------------------------------------- round 7 (L3K7)
def test_yaw_gate_place_refuses_a_slot_the_arm_was_never_seen_at():
    world = YawWorld()
    api = Scripted(world)
    api.reach_arms = {'schema': 'oeh.rescue_reach_table.v2', 'cell_m': 0.05, 'arms': {'right': {'0.30,-0.30': [0.9, 1.2, 10]}}}
    out = api.yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)
    assert out['status'] == 'precondition_failed' and "right arm's reach" in out['precondition'] and world.used == 0
    api.reach_arms = {'schema': 'oeh.rescue_reach_table.v2', 'cell_m': 0.05, 'arms': {'left': {'0.30,-0.30': [0.9, 1.2, 10]}}}
    assert api.yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)['status'] == 'passed'  # no table for this arm: as before


def test_yaw_gate_place_ends_at_once_when_the_tighten_tilts_the_item():
    class Tilting(YawWorld):
        def rpc(self, method, params):
            out = super().rpc(method, params)
            if method == 'skill_opening':  # the fingers turn the item nose-up in the grip (L3K6 r1: 42 -> 69 deg)
                link_q = np.asarray(self.pose['right'][3:])
                self.item = {**self.item, 'quat': [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]}
                self.rel_r = geom.rot(link_q).T @ geom.rot(self.item['quat'])
            return out
    world = Tilting()
    out = Scripted(world).yaw_gate_place('car', 'right', front_local=[0, 1, 0], held_turn_deg=94)
    assert out['status'] == 'failed' and out['result']['outcome'] == 'tilted_in_grip' and world.used == 2, out


def test_regrasp_stops_the_moment_the_box_moves():
    class Nudging(World):
        def rpc(self, method, params):
            out = super().rpc(method, params)
            if method == 'skill_eef' and self.used >= 10:  # the approach shoves the box 5 cm
                self.box_center = [0.35, -0.1, 0.35]
            return out
    world = Nudging(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'blocked' and 'box moved' in out['error'] and world.grip['right'] == 1.0, out


def test_regrasp_turns_in_segments_and_still_lifts_the_car():
    world = World(car_rest=_car_under(World().pose['right'], offset=(0.12, 0.0, -0.05)))
    out = Scripted(world).regrasp('car', 'right')
    assert out['status'] == 'passed' and out['result']['templates_tried'] == [] and out['result']['move_errors']['turn'] is not None
    legs = [p for m, p in world.calls if m == 'skill_eef']
    assert legs and world.used <= 60


# ---------------------------------------------------------------------------------------------- H-PT-g: the perception locate provider
def test_the_perception_locate_block_needs_its_socket():
    with pytest.raises(ValueError, match='service socket'):
        rescue_skills.validate_rescue_skills({**SKILLS_ON, 'primitives': ['locate', 'grip_drag_obs'], 'locate': {'provider': 'perception'}}, VALID)
    out = rescue_skills.validate_rescue_skills({**SKILLS_ON, 'primitives': ['locate', 'grip_drag_obs'], 'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}, VALID)
    assert out['locate'] == {'provider': 'perception', 'socket': '/tmp/x.sock'}


def test_observed_only_runs_the_pour_primitives_without_sim_truth_only_with_the_perception_locate():
    """User 2026-11-02: no round executes with truth read. Primitives that read only api.locate and the arm's state run under observed_only
    with review.sim_truth left out; a truth-reading primitive, a stub locate or a takeover that is not observed_only still need it."""
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {**{k: v for k, v in VALID.items() if k != 'sim_truth'}, 'takeover_program': observed}
    pour = {**SKILLS_ON, 'primitives': ['locate', 'pour_into_obs', 'bottle_acquire_obs'], 'model_cells': True,
            'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    rescue_skills.validate_rescue_skills(pour, review)
    rescue_skills.validate_rescue_skills({**pour, 'primitives': ['locate', 'move_to']}, review)  # move_to reads the arm's own state only
    for spec, where in (({**pour, 'primitives': ['locate', 'pour_into_obs', 'regrasp']}, review),
                        ({**pour, 'locate': {'provider': 'dev_stub', 'noise_seed': 3}}, review),
                        (pour, {**review, 'takeover_program': {k: v for k, v in observed.items() if k != 'observed_only'}})):
        with pytest.raises(ValueError, match='sim_truth'):
            rescue_skills.validate_rescue_skills(spec, where)


def test_the_locate_request_takes_an_optional_exclude_of_places():
    from oeh_policy.perception import locate_service
    base = {'attempt': 'a', 't': 1, 'label': 'car', 'cameras': None, 'near': None, 'crops': False}
    assert locate_service.validate_request(dict(base)) == base
    assert locate_service.validate_request({**base, 'exclude': [[0.3, -0.1], [0.0, -0.2]]})['exclude'] == [[0.3, -0.1], [0.0, -0.2]]
    for bad in ([], [[0.3]], [[0.3, 'x']], [[0.1, 0.1]] * 9, [0.3, -0.1]):
        with pytest.raises(ValueError, match='exclude'):
            locate_service.validate_request({**base, 'exclude': bad})
    with pytest.raises(ValueError, match='takes attempt'):
        locate_service.validate_request({**base, 'other': 1})


def test_the_perception_client_sends_only_the_public_observation_and_keeps_the_truth_in_its_record(tmp_path):
    from oeh_policy.perception import locate_service, review_locate
    seen = {}

    class Fake(locate_service.Service):
        def __init__(self, path):
            socketserver_init = locate_service.socketserver.UnixStreamServer.__init__
            self.one_at_a_time = locate_service.threading.Lock()
            socketserver_init(self, path, Handler)

    class Handler(locate_service.socketserver.BaseRequestHandler):
        def handle(self):
            header, payload = review_locate._receive(self.request)
            seen['params'] = header['params']; seen['observation'] = review_locate.unpack(payload)
            review_locate._send(self.request, {'result': {'pos': [0.1, -0.15, 0.77], 'yaw': [{'deg': 37.0, 'score': 0.8}, {'deg': 217.0, 'score': 0.6}],
                                                          'confidence': 0.9, 'views': 2, 'note': 'clear', 'instance': 't_1', 'center': [0, 0, 0]},
                                               'detail': {'iou': 0.8}})

    path = str(tmp_path / 's.sock')
    server = Fake(path)
    thread = locate_service.threading.Thread(target=server.serve_forever, daemon=True); thread.start()
    try:
        rgb = {cam: {'color': np.zeros((4, 4, 3), dtype=np.uint8)} for cam in ('cam_head', 'cam_left_wrist', 'cam_right_wrist')}
        state = {k: np.zeros(7 if 'pose' in k else 1) for k in ('left_ee_pose', 'right_ee_pose', 'left_ee_joint_state', 'right_ee_joint_state')}
        observation = {'vision': rgb, 'state': state, 'secret': {'truth': 1}}
        frame = {'truth': {'objects': {'t': {'pos': [0.11, -0.15, 0.77], 'quat': [1, 0, 0, 0]}}}, 'eef': {}, 'step': 42, 'observation': observation, 'attempt': 'a1'}
        client = rescue_locate.make({'provider': 'perception', 'socket': path})
        assert client.begin('t', None, [0.1, -0.15, 0.77], False, frame) == 0
        reading, record = client.finish(frame)
        first = dict(seen['params'])
        client.begin('t', None, None, False, frame, exclude=[[0.3, -0.1]])  # pack: places read as other objects
        _, excluded = client.finish(frame)
        exclude_params = dict(seen['params'])
        client.begin('t', None, None, False, frame)  # and the next call is as before
        client.finish(frame)
        after = dict(seen['params'])
    finally:
        server.shutdown(); server.server_close()
    assert set(reading) == {'pos', 'yaw', 'confidence', 'views', 'note'} and reading['yaw'][0]['deg'] == 37.0
    assert first == {'attempt': 'a1', 't': 42, 'label': 't', 'cameras': None, 'near': [0.1, -0.15, 0.77], 'crops': False}
    assert exclude_params['exclude'] == [[0.3, -0.1]] and excluded['exclude'] == [[0.3, -0.1]] and 'exclude' not in after
    assert set(seen['observation']) == {'vision', 'state'} and 'secret' not in seen['observation']
    assert record['true_pos'] == [0.11, -0.15, 0.77] and record['error_xy_m'] == 0.01 and record['error_yaw_deg'] == 37.0 and record['detail'] == {'iou': 0.8} and not record['nothing']
    down = rescue_locate.make({'provider': 'perception', 'socket': str(tmp_path / 'none.sock')})
    down.begin('t', None, None, False, frame)
    reading, record = down.finish(frame)
    assert reading is None and record['nothing'] and 'error' in record  # a dead service is a failed measurement, not a failed episode
    with pytest.raises(ValueError, match='no crops'):
        down.begin('t', None, None, True, frame)


def test_the_perception_client_passes_on_only_the_arrange_and_hang_keys_it_lists():
    # arrange 7aa6bd88, approved for the shared tree with these five keys; then the hang locate's (exp/hang-mugs), make_toast's "toast" and
    # store_laptop's "store", fold_clothes' "garment", stack_blocks' "blocks" and "other_boxes", and pack's "judge" (only on a request with judge), never in the other lines' readings: those keep their shape (a pose_locate reading carries instance and center;
    # the test above holds the client to pos/yaw/confidence/views/note)
    assert rescue_locate.READING_MORE[:5] == ("items", "value", "face_up", "face_ambiguous", "values")
    assert rescue_locate.READING_MORE[5:] == ("place", "handle", "axis", "r_body", "height", "hole_radial", "hole_z", "hooks", "arm", "outline",
                                              "scoring_hook", "maybe_hook", "toast", "store", "garment", "blocks",
                                              "other_boxes", "top", "kind", "lifted_m", "heights", "judge", "ttt", "seat")  # top..heights: pour_locate; seat: fasten
    assert "instance" not in rescue_locate.READING_MORE and "center" not in rescue_locate.READING_MORE


def test_a_one_view_reading_is_usable_on_its_confidence():
    assert rescue_skills._gdo_usable({'confidence': 0.5, 'views': 1}) and not rescue_skills._gdo_usable({'confidence': 0.49, 'views': 1})
    assert not rescue_skills._gdo_usable(None)


def test_priming_sends_the_first_observation_once_and_only_under_the_perception_provider(monkeypatch):
    sent = []

    class Runtime:
        cfg = {'review': {'rescue_skills': {**SKILLS_ON, 'primitives': ['locate', 'grip_drag_obs'], 'locate': {'provider': 'perception', 'socket': '/x'}}}}
        observation = {'vision': {'cam_head': {'color': np.zeros((2, 2, 3), dtype=np.uint8)}}, 'state': {}, 'secret': 1}
        output = 'attempt-a'

        class gate:
            step = 0

    monkeypatch.setattr(rescue_locate.PerceptionClient, 'prime', lambda self, attempt, step, obs: sent.append((attempt, step, sorted(obs))))
    runtime = Runtime()
    rescue_locate.prime_once(runtime)
    rescue_locate.prime_once(runtime)
    import time
    for _ in range(50):
        if sent:
            break
        time.sleep(0.01)
    assert sent == [('attempt-a', 0, ['state', 'vision'])]
    stub = Runtime()
    stub.cfg = {'review': {'rescue_skills': {**SKILLS_ON, 'primitives': ['locate', 'grip_drag_obs'], 'locate': {'provider': 'dev_stub', 'noise_seed': 1}}}}
    rescue_locate.prime_once(stub)
    off = Runtime()
    off.cfg = {'review': {}}
    rescue_locate.prime_once(off)
    assert getattr(stub, 'rescue_locator', None) is None and getattr(off, 'rescue_locator', None) is None and len(sent) == 1



def test_the_first_look_label_is_target_t_unless_the_locate_block_names_one(monkeypatch):
    # push_T keeps target_t (no prime_label, primed only at the truth read); pack names box and is primed without sim_truth
    labels = []
    monkeypatch.setattr(rescue_locate.PerceptionClient, 'call', lambda self, method, params, **kw: labels.append(params['label']) or {}, raising=False)
    assert rescue_locate.PerceptionClient({'provider': 'perception', 'socket': '/x'}).prime_label == 'target_t'
    assert rescue_locate.PerceptionClient({'provider': 'perception', 'socket': '/x', 'prime_label': 'box'}).prime_label == 'box'
    started = []
    monkeypatch.setattr(rescue_locate.PerceptionClient, 'prime', lambda self, attempt, step, obs: started.append(self.prime_label))

    def runtime(locate):
        class Runtime:
            cfg = {'review': {'rescue_skills': {**SKILLS_ON, 'primitives': ['locate', 'grip_drag_obs'], 'locate': locate}}}
            observation = {'vision': {}, 'state': {}}
            output = 'a'

            class gate:
                step = 0
        return Runtime()

    plain = runtime({'provider': 'perception', 'socket': '/x'})
    rescue_locate.prime_once(plain, named_only=True)
    assert not getattr(plain, 'rescue_locate_primed', False)
    named = runtime({'provider': 'perception', 'socket': '/x', 'prime_label': 'box'})
    rescue_locate.prime_once(named, named_only=True)
    import time
    for _ in range(50):
        if started:
            break
        time.sleep(0.01)
    assert started == ['box']
    for bad in ('', 3):
        with pytest.raises(ValueError):
            rescue_skills._validate_locate({'provider': 'perception', 'socket': '/x', 'prime_label': bad})

def test_the_service_keeps_the_first_sure_pad_reading_for_the_attempt():
    from oeh_policy.perception import locate_service
    episodes = locate_service.Episodes(lambda: None)
    sure, weak = {'pos': [0.1, 0.2, 0.765], 'confidence': 0.72, 'note': 'clear'}, {'pos': [0.3, 0.2, 0.765], 'confidence': 0.3, 'note': 'weak'}
    detail = {}
    assert episodes.pad('a', 'target_t', weak, detail, 3) is weak and 'a' not in episodes.pads  # not sure enough to keep
    assert episodes.pad('a', 'target_t', sure, detail, 4) is sure and detail['pad_from'] == 'this reading'
    detail = {}
    kept = episodes.pad('a', 'target_t', None, detail, 90)
    assert kept['pos'] == sure['pos'] and 't=4' in kept['note'] and detail['pad_from'] == 'kept'
    assert episodes.pad('a', 'target_t', weak, {}, 91)['pos'] == sure['pos'] and episodes.pad('a', 't', weak, {}, 91) is weak
    assert episodes.pad('b', 'target_t', None, {}, 0) is None


def test_api_locate_passes_an_optional_exclude_to_the_provider_and_tells_the_model_only_when_asked():
    # arrange and hang_mugs (2026-11-02): api.locate(..., exclude=[[x, y]]) reaches the provider; without it the request is as before
    sent = []

    class Api(rescue_skills.SkillMethods):
        def __init__(self):
            pass

        def _call(self, method, params):
            sent.append(params)
            return {'delay_rows': 0} if params.get('phase') == 'observe' else None

    Api().locate('digit_3')
    Api().locate('digit_3', exclude=[(0.1, -0.2)])
    assert sent[0] == {'phase': 'observe', 'label': 'digit_3', 'cameras': None, 'near': None, 'crops': False}
    assert sent[2] == {**sent[0], 'exclude': [[0.1, -0.2]]}

    seen = []

    class Provider:
        def begin(self, label, cameras, near, crops, frame, exclude=None):
            seen.append(exclude)
            return 0

    base = {'phase': 'observe', 'label': 'mug', 'cameras': None, 'near': None, 'crops': False}
    rescue_locate.serve(Provider(), base, {})
    rescue_locate.serve(Provider(), {**base, 'exclude': [[0.2, -0.1], [0, 0]]}, {})
    assert seen == [None, [[0.2, -0.1], [0, 0]]]
    for bad in ([], [[0.1]], [[0.1, 'x']], [[0.1, 0.1]] * 9, [0.1, 0.2]):
        with pytest.raises(ValueError, match='exclude'):
            rescue_locate.serve(Provider(), {**base, 'exclude': bad}, {})
    stub = rescue_locate.make({'provider': 'dev_stub', 'noise_seed': 3})
    world = ObsWorld(*OBS_CASES[0])
    assert rescue_locate.serve(stub, {**base, 'label': 't', 'exclude': [[0.0, 0.0]]}, world.frame())[0]['delay_rows'] == rescue_locate.DELAY_ROWS

    perception = {**LOCATE_ON, 'model_cells': True, 'locate': {'provider': 'perception', 'socket': '/tmp/s.sock'}}
    assert 'exclude=' not in rescue_skills.tool_text(cfg(**perception))
    told = {**perception, 'locate': {**perception['locate'], 'exclude_text': True}}
    assert validate_review({**VALID, 'rescue_skills': told})['rescue_skills']['locate']['exclude_text'] is True
    assert rescue_skills.tool_text(cfg(**told)) == rescue_skills.tool_text(cfg(**perception)) + rescue_skills.TOOL_TEXT_LOCATE_EXCLUDE
    with pytest.raises(ValueError, match='exclude_text'):
        validate_review({**VALID, 'rescue_skills': {**perception, 'locate': {**perception['locate'], 'exclude_text': 1}}})


def test_yaw_gate_place_obs2_takes_held_by_grip_only_when_asked():
    # pack v12-r6 (2026-11-02): with the perception service a held item's reading never rises, so held_by='grip' lets the opening decide
    class Api(rescue_skills.SkillMethods):
        def __init__(self):
            pass

    calls = []
    original = rescue_skills._ygo_call
    rescue_skills._ygo_call = lambda api, *a: calls.append(rescue_skills._ygo_options(api)) or {}
    try:
        Api().yaw_gate_place_obs2('car', 'right', others=['shoe'])
        Api().yaw_gate_place_obs2('hammer', 'left', held_by='grip', held_min_opening=0.05)
        with pytest.raises(ValueError, match='held_by'):
            Api().yaw_gate_place_obs2('hammer', 'left', held_by='truth')
    finally:
        rescue_skills._ygo_call = original
    assert calls[0]['held_by'] == 'reading' and calls[0]['held_min_opening'] is None and calls[0]['others'] == ('shoe',)
    assert calls[1]['held_by'] == 'grip' and calls[1]['held_min_opening'] == 0.05


def test_a_locate_request_may_ask_codex_which_way_round_and_the_judge_maps_its_arrow_to_the_rule_axis(tmp_path, monkeypatch):
    # pack (2026-11-02, pose points d1 and d2: the set-down car read back to front at margin 0.015 and 0.005): locate(..., judge=True)
    pytest.importorskip("cv2")  # front_judge composes images with OpenCV; the node's CPU test venv has none
    from oeh_policy.perception import front_judge, locate_service
    base = {'attempt': 'a', 't': 1, 'label': 'car', 'cameras': None, 'near': None, 'crops': False}
    assert locate_service.validate_request({**base, 'judge': True})['judge'] is True
    for bad in (False, 1, 'yes'):
        with pytest.raises(ValueError, match='judge'):
            locate_service.validate_request({**base, 'judge': bad})

    sent = []

    class Api(rescue_skills.SkillMethods):
        def __init__(self):
            pass

        def _call(self, method, params):
            sent.append(params)
            return {'delay_rows': 0} if params.get('phase') == 'observe' else None

    Api().locate('car')
    Api().locate('car', near=[0.1, 0.2, 0.8], judge=True)
    assert 'judge' not in sent[0] and sent[2] == {**sent[0], 'near': [0.1, 0.2, 0.8], 'judge': True}

    client = rescue_locate.make({'provider': 'perception', 'socket': str(tmp_path / 'none.sock')})
    observe = {'phase': 'observe', 'label': 'car', 'cameras': None, 'near': None, 'crops': False}
    assert rescue_locate.serve(client, {**observe, 'judge': True}, {'step': 3})[0] == {'delay_rows': 0} and client.judge is True
    for provider, params in ((rescue_locate.make({'provider': 'dev_stub', 'noise_seed': 3}), {**observe, 'judge': True}),
                             (client, {**observe, 'judge': False}), (client, {**observe, 'judge': True, 'exclude': [[0.0, 0.0]]})):
        with pytest.raises(ValueError, match='judge'):
            rescue_locate.serve(provider, params, {'step': 3})

    # arrow A lies along +heading when a_first; every pack rule axis points away from the working end
    monkeypatch.setattr(front_judge.geo, 'views_of', lambda state: {})
    replies = iter([{'text': '', 'usage': None, 'wall_s': 1.0, 'rc': 1, 'err': '401'}, {'text': '{"arrow": "A", "confidence": 0.9}', 'usage': {}, 'wall_s': 2.0, 'rc': 0, 'err': ''}])
    monkeypatch.setattr(front_judge, 'ask', lambda path, label, account: next(replies))
    monkeypatch.setattr(front_judge, 'compose', lambda images, views, tag, label, pos, heading: (np.zeros((4, 4, 3), dtype=np.uint8), True))
    out = front_judge.judge({}, {}, 'a|1', 'car', [0.1, 0.2, 0.78], 30.0, ['review-6', 'review-3'], str(tmp_path))
    assert out['rule_heading'] == -150.0 and out['account'] == 'review-3' and out['failed'][0]['account'] == 'review-6'
    monkeypatch.setattr(front_judge, 'compose', lambda images, views, tag, label, pos, heading: (np.zeros((4, 4, 3), dtype=np.uint8), False))
    monkeypatch.setattr(front_judge, 'ask', lambda path, label, account: {'text': '{"arrow": "A"}', 'usage': {}, 'wall_s': 2.0, 'rc': 0, 'err': ''})
    assert front_judge.judge({}, {}, 'a|1', 'car', [0.1, 0.2, 0.78], 30.0, ['review-6'], str(tmp_path))['rule_heading'] == 30.0
    assert front_judge.judge({}, {}, 'a|1', 'box', [0, 0, 0], 0.0, ['review-6'])['rule_heading'] is None

    class Server:
        judge_accounts, judge_dir = (), None
    assert locate_service.judged(Server(), {**base, 'judge': True}, {'vision': {}, 'state': {}}, {'pos': [0, 0, 0], 'yaw': [{'deg': 0.0}]})['rule_heading'] is None


def test_obs2_takes_an_optional_carry_tilt_and_leaves_the_default_without_it():
    # pack (2026-11-03, v17: the trial passed carry_tilt_deg and the call refused the keyword)
    seen = []

    class Api(rescue_skills.SkillMethods):
        def __init__(self):
            pass

    import oeh_policy.rescue_skills as rs
    real = rs._ygo_call
    rs._ygo_call = lambda api, object, arm, seed, budget: seen.append(dict(api._ygo_given)) or {}
    try:
        Api().yaw_gate_place_obs2("car", "left")
        Api().yaw_gate_place_obs2("car", "left", carry_tilt_deg=35)
        with pytest.raises(ValueError, match="carry_tilt_deg"):
            Api().yaw_gate_place_obs2("car", "left", carry_tilt_deg=90)
        Api().yaw_gate_place_obs2("car", "left", keep_first_box=True)
        Api().yaw_gate_place_obs2("car", "left", carry_by_distance=True)
        Api().yaw_gate_place_obs2("car", "left", fit_held=True)
        Api().yaw_gate_place_obs2("car", "left", robust_box_vote=True)
        Api().yaw_gate_place_obs2("car", "left", lift_held=True)
        Api().yaw_gate_place_obs2("car", "left", look_in_box=True)
        Api().yaw_gate_place_obs2("car", "left", relay_turn=True)
    finally:
        rs._ygo_call = real
    assert "carry_tilt_deg" not in seen[0] and seen[1]["carry_tilt_deg"] == 35.0
    assert "lift_held" not in seen[0] and seen[-3]["lift_held"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["lift_held"] is False
    assert "robust_box_vote" not in seen[0] and seen[-4]["robust_box_vote"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["robust_box_vote"] is False
    assert "fit_held" not in seen[0] and seen[-5]["fit_held"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["fit_held"] is False
    assert "carry_by_distance" not in seen[0] and seen[-6]["carry_by_distance"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["carry_by_distance"] is False
    assert "keep_first_box" not in seen[0] and seen[-7]["keep_first_box"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["keep_first_box"] is False
    assert "look_in_box" not in seen[0] and seen[-2]["look_in_box"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["look_in_box"] is False
    assert "relay_turn" not in seen[0] and seen[-1]["relay_turn"] is True and rs._ygo_options(type("A", (), {"_ygo_given": {}})())["relay_turn"] is False
    assert rs._ygo_options(type("A", (), {"_ygo_given": seen[1]})())["carry_tilt_deg"] == 35.0


def test_obs2_slot_grid_keeps_a_long_item_off_the_walls():
    # pack (2026-11-03, v19 truth_trace: v4's toothbrush on the rim from a slot 5.5 cm along the box's long side)
    import numpy as np
    box = {"center": np.array([0.1, -0.1]), "ex": np.array([1.0, 0.0]), "ey": np.array([0.0, 1.0])}
    assert len(rescue_skills._ygo_slot_grid(box, None)) == 9
    for label, half in rescue_skills.YGO_HALF_LENGTH_M.items():
        grid = rescue_skills._ygo_slot_grid(box, half)
        assert len(grid) == 3 and all(abs(float(g[1]) + 0.1) < 1e-9 for g in grid), label
    assert len(rescue_skills._ygo_slot_grid(box, 0.03)) == 9


def test_obs2_geometry_box_vote_takes_agreeing_geometric_or_confident_readings():
    # pack (2026-11-03): v2 (one footprint fit right, four template fits 13 cm off) and v26 d4 k1 (two sure fits right, three weak ones 17 cm off)
    rs = rescue_skills
    def r(x, y, conf, note, deg=0.0):
        return {"pos": [x, y, 0.765], "confidence": conf, "note": note, "yaw": [{"deg": deg, "score": 0.6}, {"deg": deg - 180.0, "score": 0.4}]}
    v2 = [r(-0.3075, 0.1596, 0.325, "weak silhouette fit 0.53", 86.0), r(-0.3333, 0.0289, 0.6, "box footprint fitted to the colour region", -132.5),
          r(-0.3084, 0.1625, 0.51, "clear", 86.0), r(-0.3074, 0.1625, 0.517, "clear", 86.0), r(-0.3084, 0.1595, 0.301, "weak silhouette fit 0.55", 85.0)]
    assert abs(rs._ygo_vote_robust(v2)["pos"][1] - 0.16) < 0.01  # the old vote: the template fits' place
    vote = rs._ygo_vote_geometry(v2)
    assert abs(vote["pos"][1] - 0.0289) < 1e-3 and vote["confidence"] >= rs.YGO_MIN_CONFIDENCE
    d4 = [r(0.4537, 0.0552, 0.702, "clear", 44.0), r(0.4552, 0.0559, 0.639, "near-best instances disagree by 11 mm", 43.0)] + \
         [r(0.5741, 0.1729, 0.098, "only 1 view fits; weak silhouette fit 0.44", 43.0)] * 3
    assert rs._ygo_vote_robust(d4) is None or rs._ygo_vote_robust(d4)["confidence"] < rs.YGO_MIN_CONFIDENCE
    assert abs(rs._ygo_vote_geometry(d4)["pos"][0] - 0.4545) < 2e-3
    # two near-wall reads 5.5 cm apart (v26 v5, the arm over the box) are not taken alone; one cut near wall is not either
    v5 = [r(0.2268, -0.008, 0.014, "weak silhouette fit 0.41"), r(0.2278, -0.010, 0.016, "weak silhouette fit 0.41"),
          r(0.1743, -0.059, 0.6, "near wall from cut, span 200 mm"), r(0.2292, -0.058, 0.6, "near wall from cut, span 200 mm"),
          r(0.2188, -0.014, 0.024, "weak silhouette fit 0.42")]
    assert rs._ygo_vote_geometry(v5) == rs._ygo_vote_robust(v5)
    seen = []
    real = rs._ygo_call
    rs._ygo_call = lambda api, object, arm, seed, budget: seen.append(dict(api._ygo_given)) or {}
    try:
        class Api(rs.SkillMethods):
            def __init__(self):
                pass
        Api().yaw_gate_place_obs2("car", "left")
        Api().yaw_gate_place_obs2("car", "left", geometry_box_vote=True)
    finally:
        rs._ygo_call = real
    assert "geometry_box_vote" not in seen[0] and seen[1]["geometry_box_vote"] is True
    assert rs._ygo_options(type("A", (), {"_ygo_given": {}})())["geometry_box_vote"] is False


def test_obs2_relay_turn_finds_two_grasps_where_one_cannot():
    # pack (2026-11-03, v24 v4: the toothbrush read at -118 against the box at 68; the left arm never held the tool between -170 and -30)
    rs = rescue_skills
    assert rs._ygo_plan_turn("left", -118.0, 67.8, 30.0, 0.0) is None
    tool, way, middle, against = rs._ygo_relay_turn("left", -118.0, 67.8, 30.0, 0.0)
    assert rs._ygo_arc_clear("left", tool, way) and abs(rs._ygp_wrap(-118.0 + way - middle)) < 1e-6
    assert rs._ygo_plan_turn("left", middle, 67.8, 30.0, 0.0) is not None
    # v26 v4: the first turn landed at -35 for a planned -30, past the edge; the middle now leaves room either side
    for off in (-rs.YGO_RELAY_SLACK_DEG, rs.YGO_RELAY_SLACK_DEG):
        assert rs._ygo_plan_turn("left", middle + off, 67.8, 30.0, 0.0) is not None


def test_obs2_robust_box_vote_drops_a_stray_reading():
    # pack (2026-11-03, d4 in v18: one box reading 28 cm off at 0.277 refused four good ones by the minimum confidence)
    def r(x, y, conf, deg=43.0):
        return {"pos": [x, y, 0.765], "confidence": conf, "yaw": [{"deg": deg, "score": 0.6}, {"deg": deg - 180.0, "score": 0.4}]}
    d4 = [r(0.4555, 0.0559, 0.639), r(0.4551, 0.0552, 1.0), r(0.2974, -0.201, 0.277, 112.0), r(0.4481, 0.0466, 0.62), r(0.4545, 0.0556, 0.686)]
    assert rescue_skills._ygo_vote(d4)["confidence"] < rescue_skills.YGO_MIN_CONFIDENCE
    vote = rescue_skills._ygo_vote_robust(d4)
    assert vote["dropped"] == 1 and vote["n"] == 4 and abs(vote["confidence"] - 0.6625) < 1e-9 and abs(vote["pos"][0] - 0.4533) < 1e-3
    assert rescue_skills._ygo_vote_robust([r(0.0, 0.0, 0.9), r(0.2, 0.0, 0.9), r(0.4, 0.0, 0.9), r(0.6, 0.0, 0.9)]) is None
