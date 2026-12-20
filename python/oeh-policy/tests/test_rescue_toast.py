"""place_in_opening and verify_after_release on a kinematic table: arms that follow their commands, a slice held rigidly in a closed hand (turned
in the hand, as OpenWAM's hand-over leaves it), a toaster from the published outlines (perception/toast_assets.json) that stays. The slice
goes down an opening only when all of it is inside the opening; anywhere else the toaster's top holds it up and the arm stops there. A
released slice inside an opening stands on its floor; one on the top falls loose. api.locate answers as the toast locate does
(perception/toast_locate.py), with chosen errors. Nothing here hands the skill the truth."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_toast as rt
from oeh_policy.perception import toast_geometry as geo
from oeh_policy.perception import toast_geometry as tl
from oeh_policy.rescue_skills import SkillMethods, geom

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
         'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.7072, 0.0, 0.0, -0.707]}}
SIZE = {'w': 0.1169, 'h': 0.1161, 't': 0.0118}


def _rv(axis, deg):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = math.radians(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _held_pose(toaster_yaw, approach_tilt_deg):
    """OpenWAM's hold at the toaster (R08 releases): the hand pointing down, tilted back, fingers across the openings."""
    down = _down(toaster_yaw + 90.0)
    return _rv(down[:, 1], approach_tilt_deg) @ down


def _down(fingers_deg):
    """Pointing straight down (link x to -z), the fingers' line (link y) ``fingers_deg`` from the world's x."""
    f = np.array([math.cos(math.radians(fingers_deg)), math.sin(math.radians(fingers_deg)), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, f, np.cross(x, f)])


class Toaster(SkillMethods):
    def __init__(self, model='00000', pos=(0.20, -0.07), yaw=-90.0, in_hand_tilt=15.0, approach_tilt=20.0, rows=1500, occupied=(),
                 read_tilt_error=0.0, read_slot_error=(0.0, 0.0), read_held=True, grip_holds=True):
        toasters, _ = tl.load_assets()
        self.model = toasters[model]
        self.pos = np.array([pos[0], pos[1], geo.TABLE_Z - self.model['z_min']])
        self.yaw = yaw
        self.slots = tl.slots_of(self.model, self.pos, yaw)
        self.limits, self.rows, self.used_total = LIMITS, rows, 0
        self.asked, self.reads, self.lowest_bottom = None, [], {}
        self.read_tilt_error, self.read_slot_error, self.read_held = read_tilt_error, np.asarray(read_slot_error, dtype=float), read_held
        self.in_slot = {s['side']: s['side'] in occupied for s in self.slots}
        self.loose = []
        # the right hand holds a slice over the toaster's front, 15 cm over the rim
        rot = _held_pose(yaw, approach_tilt)
        tcp = np.array([self.pos[0] + 0.02, self.pos[1] - 0.04, self.slots[0]['rim_z'] + 0.17])
        link = tcp - rot @ np.array(geo.TCP_OFFSET)
        self.eef = {a: dict(START[a], gripper_opening=1.0) for a in START}
        self.eef['right'] = {'position': link.tolist(), 'quaternion_wxyz': geo.matrix_quat(rot), 'gripper_opening': 0.43}
        # the slice in the hand: its plane across the fingers, pinched 2 cm under its top edge, turned in_hand_tilt about the fingers' line
        n = rot[:, 1]
        b = -rot[:, 0]
        a = np.cross(n, b)
        frame = _rv(n, in_hand_tilt) @ np.column_stack([a, n, b])
        centre = tcp - frame[:, 2] * (SIZE['h'] / 2 - 0.02)
        self.slice_hand = (rot.T @ frame, rot.T @ (centre - tcp)) if grip_holds else None
        if not grip_holds:
            self.eef['right']['gripper_opening'] = 0.0

    def truth(self):
        raise AssertionError('the skill read the truth')

    _poses = truth

    def _tcp_of(self, arm):
        now = self.eef[arm]
        return np.asarray(geom.tool_center({'pos': now['position'], 'quat': now['quaternion_wxyz']}))

    def _slice(self, link=None, quat=None):
        """The held slice in the world for a hand pose: (frame, centre, corners)."""
        link = np.asarray(self.eef['right']['position'] if link is None else link, dtype=float)
        rot = geo.quat_matrix(self.eef['right']['quaternion_wxyz'] if quat is None else quat)
        tcp = link + rot @ np.array(geo.TCP_OFFSET)
        frame_h, offset_h = self.slice_hand
        frame, centre = rot @ frame_h, tcp + rot @ offset_h
        corners = [centre + frame[:, 0] * su * SIZE['w'] / 2 + frame[:, 1] * sn * SIZE['t'] / 2 + frame[:, 2] * sv * SIZE['h'] / 2
                   for su in (-1, 1) for sn in (-1, 1) for sv in (-1, 1)]
        return frame, centre, np.array(corners)

    def _inside(self, slot, corners):
        axis = np.array([*slot['axis'], 0.0])
        across = np.cross([0, 0, 1.0], axis)
        rel = corners - slot['centre']
        return bool(np.all(np.abs(rel @ axis) <= slot['length'] / 2) and np.all(np.abs(rel @ across) <= slot['width'] / 2))

    def _floor_under(self, corners):
        """How low the slice's bottom may go: an opening's floor when all of it is inside that opening, else the toaster's top over its
        footprint, else the table."""
        for slot in self.slots:
            if self._inside(slot, corners):
                return slot['floor_z'], slot['side']
        local = (corners[:, :2] - self.pos[:2]) @ geo.rz(self.yaw)[:2, :2]
        ext = np.asarray(self.model['extents'][:2]) / 2
        if np.any(np.all(np.abs(local) <= ext, axis=1)):
            return self.slots[0]['rim_z'], None
        return geo.TABLE_Z, None

    def _call(self, method, params):
        if method == 'state':
            return {'eef': self.eef, 'initial_eef': START, 'home_eef': START, 'remaining_rows': self.rows - self.used_total}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked = params
                return {'delay_rows': 0}
            asked, self.asked = self.asked, None
            self.reads.append(asked['label'])
            return self._read(asked['label'], asked['near'], asked['cameras'])
        if method in ('skill_eef', 'skill_hold'):
            steps = params['steps']
            self.used_total += steps
            arm = params.get('arm')
            if method == 'skill_eef':
                assert math.dist(self.eef[arm]['position'], params['position']) <= 0.05 + 1e-6
                link = np.asarray(params['position'], dtype=float)
                if arm == 'right' and self.slice_hand is not None:
                    _, _, corners = self._slice(link, params['quaternion_wxyz'])
                    floor, _ = self._floor_under(corners)
                    low = float(corners[:, 2].min())
                    if low < floor:  # something holds the slice up: the arm stops there
                        link = link + np.array([0.0, 0.0, floor - low])
                self.eef[arm]['position'] = link.tolist()
                self.eef[arm]['quaternion_wxyz'] = list(params['quaternion_wxyz'])
            for a in ([arm] if arm else list(self.eef)):
                self._gripper(a, params.get('gripper'))
            return {'executed_rows': steps}
        raise AssertionError(method)

    def _gripper(self, arm, gripper):
        if gripper == 'open' and arm == 'right' and self.slice_hand is not None:
            frame, centre, corners = self._slice()
            _, side = self._floor_under(corners)
            upright = abs(float(frame[2, 2])) > math.cos(math.radians(10))
            if side is not None and upright and not self.in_slot[side]:
                self.in_slot[side] = True
                self.lowest_bottom[side] = float(corners[:, 2].min())
            else:
                self.loose.append(centre[:2].tolist())
            self.slice_hand = None
        if gripper == 'open':
            self.eef[arm]['gripper_opening'] = 1.0

    def _read(self, label, near, cameras):
        if label == 'toaster':
            slots = tl.slots_of(self.model, self.pos + np.array([*self.read_slot_error, 0.0]), self.yaw)
            held_over = self.slice_hand is not None
            out = []
            for s in slots:
                occupied = self.in_slot[s['side']]
                out.append(dict(side=s['side'], centre=s['centre'].tolist(), axis=s['axis'].tolist(), length=s['length'], width=s['width'],
                                rim_z=s['rim_z'], floor_z=s['floor_z'], seat_top_z=s['floor_z'] + SIZE['h'],
                                occupied=occupied, fill=0.4 if occupied else 0.0,
                                top_seen_z=s['floor_z'] + SIZE['h'] if occupied else None, hidden=0.5 if held_over and cameras else 0.0))
            return {'pos': self.pos.tolist(), 'yaw': [{'deg': self.yaw, 'score': 0.9}], 'confidence': 0.9, 'views': 1,
                    'toast': {'model': 'x', 'top_z': self.slots[0]['rim_z'], 'slots': out, 'camera': (cameras or ['cam_head'])[0]}}
        if label == 'held_slice':
            if self.slice_hand is None or not self.read_held:
                return None
            frame, centre, corners = self._slice()
            frame = _rv(frame[:, 1], self.read_tilt_error) @ frame
            tcp = self._tcp_of('right')
            return {'pos': centre.tolist(), 'confidence': 0.8, 'views': 1, 'place': 'hand right',
                    'toast': {'arm': 'right', 'normal': frame[:, 1].tolist(), 'edge_a': frame[:, 0].tolist(), 'edge_b': frame[:, 2].tolist(),
                              'centre': centre.tolist(), 'size': [SIZE['w'], SIZE['h']], 'tilt_deg': 0.0, 'iou': 0.8, 'camera': 'cam_head',
                              'below_tcp_m': float(tcp[2] - corners[:, 2].min()), 'along': [-0.06, 0.06]}}
        if label == 'slices':
            items = [{'pos': [x, y, geo.TABLE_Z], 'place': 'loose', 'confidence': 0.4} for x, y in self.loose]
            return {'items': items, 'confidence': 0.4, 'views': 1} if items else None
        raise AssertionError(label)


def _upright_in(api, side):
    return api.in_slot[side] and side in api.lowest_bottom


def test_places_the_turned_slice_upright_in_the_free_opening():
    api = Toaster(in_hand_tilt=15.0, approach_tilt=20.0)
    out = api.place_in_opening(side='right')
    assert out['status'] == 'placed', out
    assert out['side'] == 'right' and out['arm'] == 'right'
    assert _upright_in(api, 'right') and not api.loose
    right = next(s for s in api.slots if s['side'] == 'right')
    assert api.lowest_bottom['right'] == pytest.approx(right['floor_z'], abs=0.005)  # it went to the floor
    assert out['turn_deg'] > 20  # the hand turned to stand the slice up
    assert 'truth' not in api.reads


def test_takes_the_free_opening_without_a_side_and_refuses_an_occupied_one():
    api = Toaster(occupied=('right',))
    out = api.place_in_opening()
    assert out['status'] == 'placed' and out['side'] == 'left', out
    api = Toaster(occupied=('right',))
    rows_before = api.used_total
    out = api.place_in_opening(side='right')
    assert out['status'] == 'side_occupied'
    assert api.used_total - rows_before < 20  # only the reads' holds: no motion
    assert api.slice_hand is not None


def test_an_unread_slice_is_placed_as_the_hand_holds_it():
    api = Toaster(in_hand_tilt=0.0, read_held=False)
    out = api.place_in_opening(side='left')
    assert out['slice_assumed'] is True
    assert out['status'] == 'placed', out
    assert _upright_in(api, 'left')


def test_a_narrow_opening_misread_along_is_found_by_the_reseat():
    # t4: 12.2 cm long for an 11.7 cm slice; the reading 3.5 mm off along the opening: the first descent stops at the rim
    api = Toaster(model='00004', yaw=-90.0, read_slot_error=(0.0, -0.0035))
    out = api.place_in_opening(side='right')
    assert out['descents'][0]['stopped'] == 'held_up'
    assert len(out['descents']) >= 2
    assert out['status'] == 'placed', out
    assert _upright_in(api, 'right')


def test_a_slice_that_cannot_go_in_is_released_high_and_said_so():
    # read 1.5 cm off across: no reseat brings it in; it is let go on the top and the verify does not call it in the opening
    api = Toaster(model='00004', read_slot_error=(0.015, 0.0))
    out = api.place_in_opening(side='right')
    assert out['high'] is True
    assert out['status'] in ('not_in_slot', 'placed_unverified'), out
    assert not api.in_slot['right']


def test_not_holding_and_the_read_only_verify():
    api = Toaster(grip_holds=False)
    out = api.place_in_opening()
    assert out['status'] == 'not_holding'
    api = Toaster(occupied=('left',))
    out = api.verify_after_release()
    assert out['status'] == 'read'
    assert {s['side']: s['verdict'] for s in out['slots']} == {'right': 'empty', 'left': 'in_slot'}
    assert api.eef['right']['gripper_opening'] == 0.43  # nothing moved, nothing let go


def test_rows_stay_within_the_budget():
    api = Toaster(in_hand_tilt=-12.0, approach_tilt=30.0)
    out = api.place_in_opening(side='left')
    assert out['status'] == 'placed', out
    assert out['rows'] <= rt.SKILL_ROWS


def test_the_toast_primitives_run_under_observed_only_without_sim_truth():
    """User 2026-11-02: no round executes with truth read. place_in_opening and verify_after_release read only api.locate and the arms' state,
    so L3MT's skills block passes with review.sim_truth left out; with a truth-reading primitive beside them it does not."""
    from oeh_policy import rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    toast = {'enabled': True, 'primitives': ['locate', 'place_in_opening', 'verify_after_release'], 'truth_in_cell': False, 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    out = rescue_skills.validate_rescue_skills(toast, review)
    assert out['primitives'] == ['locate', 'place_in_opening', 'verify_after_release']
    with pytest.raises(ValueError, match='sim_truth'):
        rescue_skills.validate_rescue_skills({**toast, 'primitives': ['locate', 'place_in_opening', 'regrasp']}, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in toast.items() if k != 'locate'} | {'primitives': ['place_in_opening']}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})
    assert 'api.place_in_opening(' in text and 'api.verify_after_release(' in text and 'truth' not in text.replace('no truth', '')
