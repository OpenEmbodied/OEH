"""fold_sleeve_obs on a kinematic table: arms that follow their commands, a garment whose cuff follows a hand closed within PINCH_M of it and
stays where it is let go. api.locate('garment') answers as the garment locate does (perception/garment_locate.py), its frame and first reading
fixed; the cuff is hidden while a hand is over it when ``hand_hides``. Nothing here hands the skill the truth. The garment locator itself is
checked on synthetic masks through the public head camera."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_fold as rf
from oeh_policy.rescue_skills import SkillMethods
from oeh_policy.sim_truth import TCP_OFFSET

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
         'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]}}  # the robot's step-0 poses
PINCH_M = 0.02
FRAME = {'center': [0.0, 0.0], 'ax': [1.0, 0.0], 'ay': [0.0, 1.0], 't': 0}
FIRST = {'t': 0, 'reach_m': {'left': 0.26, 'right': 0.26}, 'y_span': [-0.12, 0.14], 'area_px': 9000}


def _rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


class Table(SkillMethods):
    def __init__(self, cuff=(0.26, 0.02), hand_at=None, seen=True, hand_hides=False, rows=500):
        self.limits, self.rows, self.used_total = LIMITS, rows, 0
        self.eef = {a: dict(START[a], gripper_opening=1.0) for a in START}
        self.cuff, self.seen, self.hand_hides, self.held_by = np.array(cuff, dtype=float), seen, hand_hides, None
        self.asked, self.reads = None, []
        if hand_at is not None:  # the right hand's tool centre over this place, pointing as the skill's wrist does
            self.eef['right']['quaternion_wxyz'] = rf.ARM_Q['right']
            self.eef['right']['position'] = (np.asarray(hand_at, dtype=float) - _rot(rf.ARM_Q['right']) @ np.asarray(TCP_OFFSET)).tolist()

    def truth(self):
        raise AssertionError('the skill read the truth')

    _poses = truth

    def tcp(self, arm):
        now = self.eef[arm]
        return np.asarray(now['position']) + _rot(now['quaternion_wxyz']) @ np.asarray(TCP_OFFSET)

    def _call(self, method, params):
        if method == 'state':
            return {'eef': self.eef, 'initial_eef': START, 'remaining_rows': self.rows - self.used_total}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked = params
                return {'delay_rows': 0}
            asked, self.asked = self.asked, None
            self.reads.append(asked['label'])
            return self._read()
        if method in ('skill_eef', 'skill_hold'):
            assert params.get('arm') in self.eef, 'the host takes skill_hold for one named arm'
            steps = params['steps']
            self.used_total += steps
            arm = params.get('arm')
            if method == 'skill_eef':
                assert math.dist(self.eef[arm]['position'], params['position']) <= 0.05 + 1e-6
                self.eef[arm]['position'] = list(params['position'])
                self.eef[arm]['quaternion_wxyz'] = list(params['quaternion_wxyz'])
            for a in ([arm] if arm else list(self.eef)):
                self._gripper(a, params.get('gripper'))
            if self.held_by is not None:
                self.cuff = self.tcp(self.held_by)[:2].copy()
            return {'executed_rows': steps}
        raise AssertionError(method)

    def _gripper(self, arm, gripper):
        if gripper == 'closed' and self.held_by is None and math.dist(self.tcp(arm)[:2], self.cuff) < PINCH_M and self.tcp(arm)[2] < 0.79:
            self.held_by = arm
        if gripper == 'open':
            if self.held_by == arm:
                self.held_by = None
            self.eef[arm]['gripper_opening'] = 1.0

    def _read(self):
        if not self.seen:
            return None
        if self.hand_hides and any(math.dist(self.tcp(a)[:2], self.cuff) < 0.06 and self.tcp(a)[2] < 0.83 for a in self.eef):
            return None
        right = float(self.cuff[0])
        return {'pos': [0.0, 0.0, 0.772], 'confidence': 0.9, 'views': ['cam_head'], 'note': 'garment axes from t=0',
                'garment': {'sides': {'left': {'reach_m': 0.26, 'tip_xy': [-0.26, 0.02]}, 'right': {'reach_m': right, 'tip_xy': self.cuff.tolist()}},
                            'y_span': [-0.12, 0.14], 'area_px': 9000, 'frame': FRAME, 'first': FIRST}}


def _target(side):
    xg = (1 if side == 'left' else -1) * rf.CHEST_ACROSS * FIRST['reach_m']['right' if side == 'left' else 'left']
    return np.array([xg, FIRST['y_span'][0] + rf.CHEST_UP * (FIRST['y_span'][1] - FIRST['y_span'][0])])


def test_lays_the_right_sleeve_on_the_left_chest_reading_in_place():
    api = Table()
    out = api.fold_sleeve_obs('right')
    assert out['status'] == 'read' and not out['cleared_view'] and out['arm'] == 'right'
    assert math.dist(api.cuff, _target('right')) < 0.015
    assert api.held_by is None and out['rows'] <= rf.SKILL_ROWS
    assert api.reads == ['garment', 'garment']
    assert out['after']['sides']['right']['reach_m'] < 0.0  # the cuff now lies across the middle


def test_a_hand_near_the_cuff_clears_the_view_first():
    api = Table(hand_at=(0.25, 0.03, 0.80), hand_hides=True)
    out = api.fold_sleeve_obs('right')
    assert out['cleared_view'] and out['in_place_read']['status'] == 'not_seen'
    assert [m['tag'] for m in out['moves'][:2]] == ['lift_open', 'clear_view']
    assert out['status'] == 'read' and math.dist(api.cuff, _target('right')) < 0.015


def test_a_hand_near_a_seen_cuff_also_clears_the_view():
    api = Table(hand_at=(0.25, 0.03, 0.80))
    out = api.fold_sleeve_obs('right')
    assert out['cleared_view'] and out['in_place_read']['status'] == 'seen'


def test_no_garment_stops_without_touching_the_cloth():
    api = Table(seen=False)
    out = api.fold_sleeve_obs('right')
    assert out['status'] == 'garment_not_seen' and out['cleared_view']
    assert [m['tag'] for m in out['moves']] == ['lift_open', 'clear_view'] and api.held_by is None


def test_too_few_rows_ends_budget_exhausted():
    out = Table(rows=40).fold_sleeve_obs('right')
    assert out['status'] == 'budget_exhausted' and out['rows'] <= 40


def test_bad_side_is_refused():
    with pytest.raises(ValueError):
        Table().fold_sleeve_obs('middle')


def test_fold_runs_under_observed_only_without_sim_truth_and_is_described():
    from oeh_policy import rescue_locate, rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    fold = {'enabled': True, 'primitives': ['locate', 'fold_sleeve_obs'], 'truth_in_cell': False, 'model_cells': True,
            'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'garment'}}
    out = rescue_skills.validate_rescue_skills(fold, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in fold.items() if k != 'locate'} | {'primitives': ['fold_sleeve_obs']}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})
    assert 'api.fold_sleeve_obs(' in text and "api.locate('garment')" in text
    assert 'garment' in rescue_locate.READING_MORE
    assert rescue_skills.cell_row_limit({'review': {'rescue_skills': out}}, 100)[0] == rf.SKILL_ROWS


# ------------------------------------------------------------------------------------------ the garment locate

class _Masks:
    def __init__(self, masks):
        self.list = masks

    def masks(self, name, cam):
        assert (name, cam) == ('garment', 'cam_head')
        return self.list


def _mask_of(view, corners, shape=(480, 640)):
    """The pixels of a table-plane polygon (x, y at the cloth height) as the head camera sees it."""
    import cv2
    from oeh_policy.perception import garment_locate as gl
    px = np.array([view.project([x, y, gl.ZC])[:2] for x, y in corners], dtype=float)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [np.round(px[:, ::-1]).astype(np.int32)], 1)  # project gives (row, col)
    return mask.astype(bool)


def test_garment_locator_reads_sides_and_keeps_the_first_frame():
    pytest.importorskip('cv2')
    from oeh_policy.perception import garment_locate as gl
    loc = gl.GarmentLocator()
    shirt = [(-0.26, 0.00), (-0.26, 0.05), (-0.08, 0.05), (-0.08, 0.14), (0.08, 0.14), (0.08, 0.05), (0.26, 0.05), (0.26, 0.00),
             (0.08, 0.00), (0.08, -0.12), (-0.08, -0.12), (-0.08, 0.00)]
    m = _mask_of(loc.view, shirt)
    loc.observe(0, {}, _Masks([(m, 0.9)]))
    r = loc.locate('garment')
    g = r['garment']
    assert abs(g['sides']['right']['reach_m'] - g['sides']['left']['reach_m']) < 0.03
    assert abs(g['sides']['right']['tip_xy'][0] - 0.26) < 0.02 and abs(g['sides']['left']['tip_xy'][0] + 0.26) < 0.02
    assert g['frame']['ax'][0] > 0.9 and g['first']['t'] == 0
    # the right sleeve folded across: the frame and first reading stay; a clutter mask far off is not taken as the garment
    folded = [(-0.26, 0.00), (-0.26, 0.05), (-0.08, 0.05), (-0.08, 0.14), (0.08, 0.14), (0.08, 0.00), (0.08, -0.12), (-0.08, -0.12), (-0.08, 0.00)]
    clutter = _mask_of(loc.view, [(0.40, 0.25), (0.48, 0.25), (0.48, 0.33), (0.40, 0.33)])
    loc.observe(40, {}, _Masks([(clutter, 0.95), (_mask_of(loc.view, folded), 0.8)]))
    r2 = loc.locate('garment')
    assert r2['garment']['frame'] == g['frame'] and r2['garment']['first'] == g['first']
    assert r2['garment']['sides']['right']['reach_m'] < 0.12 and r2['confidence'] == 0.8
    assert loc.locate('block') is None


# ------------------------------------------------------------------------------------------ fold_hem_obs (fold F2, round 7)

HEM_PINCH_M = 0.04
HEM0 = {'left': (-0.08, -0.12), 'right': (0.08, -0.12)}


class HemTable(Table):
    """Table with the hem's two corners: a corner follows a hand closed within HEM_PINCH_M of it and stays where it is let go."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.corners = {arm: np.array(HEM0[arm], dtype=float) for arm in HEM0}
        self.held_corner = {}

    def _call(self, method, params):
        if method == 'skill_eef2':
            steps = params['steps']
            self.used_total += steps
            for arm, pose in params['targets'].items():
                assert math.dist(self.eef[arm]['position'], pose['position']) <= 0.05 + 1e-6
                self.eef[arm]['position'] = list(pose['position'])
                self.eef[arm]['quaternion_wxyz'] = list(pose['quaternion_wxyz'])
                self._gripper(arm, pose['gripper'])
            self._follow()
            return {'executed_rows': steps}
        out = super()._call(method, params)
        if method == 'skill_hold':
            self._follow()
        return out

    def _gripper(self, arm, gripper):
        super()._gripper(arm, gripper)
        if gripper == 'closed' and arm not in self.held_corner:
            for side, c in self.corners.items():
                if math.dist(self.tcp(arm)[:2], c) < HEM_PINCH_M and self.tcp(arm)[2] < 0.79 and side not in self.held_corner.values():
                    self.held_corner[arm] = side
        if gripper == 'open':
            self.held_corner.pop(arm, None)

    def _follow(self):
        for arm, side in self.held_corner.items():
            self.corners[side] = self.tcp(arm)[:2].copy()

    def _read(self):
        r = super()._read()
        if r is not None:
            r['garment']['hem'] = {side: {'corner_xy': self.corners[side].tolist(), 'across_m': abs(float(self.corners[side][0]))}
                                   for side in self.corners}
            r['garment']['hem']['low_m'] = float(min(c[1] for c in self.corners.values()))
        return r


def test_hem_corners_go_up_the_garment_with_both_hands():
    api = HemTable()
    out = api.fold_hem_obs()
    assert out['status'] == 'read' and not out['cleared_view'] and out['rows'] <= rf.HEM_ROWS
    up = rf.HEM_UP * (FIRST['y_span'][1] - FIRST['y_span'][0])
    for side, sgn in (('left', -1.0), ('right', 1.0)):
        grasp = np.array(HEM0[side]) + np.array([-sgn * rf.HEM_IN_M, rf.HEM_UP_IN_M])
        assert math.dist(api.corners[side], grasp + [0.0, up]) < 0.015
    assert api.held_corner == {} and api.reads == ['garment', 'garment']
    assert out['after']['hem']['left']['corner_xy'][1] > HEM0['left'][1] + 0.1


def test_hem_reads_the_corners_with_both_hands_home():
    api = HemTable()
    api.eef['right']['position'] = [api.eef['right']['position'][0] - 0.2, api.eef['right']['position'][1] + 0.1, api.eef['right']['position'][2]]
    out = api.fold_hem_obs()  # a hand over the garment (after the sleeve program) hides a corner: home first, then the read
    assert out['status'] == 'read' and out['cleared_view'] and [m['tag'] for m in out['moves']][:3] == ['lift_open', 'clear_view', 'above_hem']
    assert api.reads == ['garment', 'garment'] and out['corners_xy']['right'] == list(HEM0['right'])


def test_hem_without_a_garment_stops_before_moving():
    out = HemTable(seen=False).fold_hem_obs()
    assert out['status'] == 'garment_not_seen' and not out['cleared_view'] and out['moves'] == []


def test_hem_is_registered_observed_only_with_both_arm_rows():
    from oeh_policy import rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    fold = {'enabled': True, 'primitives': ['locate', 'fold_sleeve_obs', 'fold_hem_obs'], 'truth_in_cell': False, 'model_cells': True,
            'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'garment'}}
    out = rescue_skills.validate_rescue_skills(fold, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in fold.items() if k != 'locate'} | {'primitives': ['fold_hem_obs']}, review)
    cfg = {'review': {'rescue_skills': out, 'takeover_program': observed}}
    assert 'api.fold_hem_obs(' in rescue_skills.tool_text(cfg)
    limits = {k: 1.0 for k in ('correction_max_translation_m', 'correction_max_rotation_rad', 'correction_max_steps',
                               'row_max_translation_m', 'row_max_rotation_rad')}
    assert 'skill_eef2' in rescue_skills.worker_config(cfg, True, limits)['rpc_methods']


def test_garment_locator_reads_the_hem_corners():
    pytest.importorskip('cv2')
    from oeh_policy.perception import garment_locate as gl
    loc = gl.GarmentLocator()
    shirt = [(-0.26, 0.00), (-0.26, 0.05), (-0.08, 0.05), (-0.08, 0.14), (0.08, 0.14), (0.08, 0.05), (0.26, 0.05), (0.26, 0.00),
             (0.08, 0.00), (0.08, -0.12), (-0.08, -0.12), (-0.08, 0.00)]
    loc.observe(0, {}, _Masks([(_mask_of(loc.view, shirt), 0.9)]))
    hem = loc.locate('garment')['garment']['hem']
    assert math.dist(hem['left']['corner_xy'], (-0.08, -0.12)) < 0.025 and math.dist(hem['right']['corner_xy'], (0.08, -0.12)) < 0.025


def test_garment_locator_reads_a_tilted_hem_s_corners():
    """Round 7 v2 (standard g1): the axes are the first reading's; a garment turned 15 degrees from them still gets both corners."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import garment_locate as gl
    loc = gl.GarmentLocator()
    shirt = [(-0.26, 0.00), (-0.26, 0.05), (-0.08, 0.05), (-0.08, 0.14), (0.08, 0.14), (0.08, 0.05), (0.26, 0.05), (0.26, 0.00),
             (0.08, 0.00), (0.08, -0.12), (-0.08, -0.12), (-0.08, 0.00)]
    loc.observe(0, {}, _Masks([(_mask_of(loc.view, shirt), 0.9)]))
    loc.locate('garment')
    a = math.radians(-15)
    turn = lambda p: (p[0] * math.cos(a) - p[1] * math.sin(a), p[0] * math.sin(a) + p[1] * math.cos(a))
    folded = [(-0.08, 0.14), (0.08, 0.14), (0.08, -0.12), (-0.08, -0.12)]   # sleeves in: the body alone
    loc.observe(1, {}, _Masks([(_mask_of(loc.view, [turn(p) for p in folded]), 0.9)]))
    hem = loc.locate('garment')['garment']['hem']
    assert math.dist(hem['left']['corner_xy'], turn((-0.08, -0.12))) < 0.025 and math.dist(hem['right']['corner_xy'], turn((0.08, -0.12))) < 0.025
