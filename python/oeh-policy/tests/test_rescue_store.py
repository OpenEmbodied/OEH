"""rack_insert_obs and laptop_check_obs on a kinematic table: arms that follow their commands, the closed laptop held rigidly in a closed right
hand (turned in the hand and off the fingers' middle, as OpenWAM's hand-over leaves it), a rack from the published sizes (perception/
store_assets.json) that stays. The laptop goes down the slot only when its heading is within FIT_DEG of the slot's and its middle within FIT_M
across: a stand-in for the walls' rounded tops and the fingers' give (the rigid mouth is 0.5 mm wider than the laptop; the simulator decides the
real band). Anywhere over the walls it stands on their tops and the arm stops there. Released in the slot it stands; elsewhere it falls.
api.locate answers as the store locate does (perception/store_locate.py), with chosen errors. Nothing here hands the skill the truth."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_store as rs
from oeh_policy.rescue_skills import SkillMethods
from oeh_policy.sim_truth import TCP_OFFSET

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
         'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.7072, 0.0, 0.0, -0.707]}}
PLATE = {'w': 0.179, 'd': 0.126, 't': 0.0135}
WALL_X, WALL_Y = 0.0685, 0.012
FIT_DEG, FIT_M = 1.0, 0.003
WALL_TOPS_TCP_Z = 0.962 - 0.1486  # the wall tops in tool-centre height, from the round 3-4 captures (ee 0.962, tcp 14.86 cm under the ee)
FIT_TILT_DEG = 11.0  # the walls guide a plate this far off plumb in, its bottom edge over the mouth (round 3, the truth offline)


def _rv(axis, deg):
    axis = np.asarray(axis, dtype=float) / np.linalg.norm(axis)
    a = math.radians(deg)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * k + (1 - math.cos(a)) * k @ k


def _down(fingers_deg):
    """Pointing straight down (link x to -z), the fingers' line (link y) ``fingers_deg`` from the world's x."""
    f = np.array([math.cos(math.radians(fingers_deg)), math.sin(math.radians(fingers_deg)), 0.0])
    x = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, f, np.cross(x, f)])


def _matrix_quat(r):
    """A rotation matrix to wxyz (Shepperd: from the largest of w, x, y, z)."""
    t = np.trace(r)
    k = int(np.argmax([t, r[0, 0], r[1, 1], r[2, 2]]))
    if k == 0:
        w = math.sqrt(1.0 + t) / 2.0
        q = [w, (r[2, 1] - r[1, 2]) / (4 * w), (r[0, 2] - r[2, 0]) / (4 * w), (r[1, 0] - r[0, 1]) / (4 * w)]
    elif k == 1:
        x = math.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) / 2.0
        q = [(r[2, 1] - r[1, 2]) / (4 * x), x, (r[0, 1] + r[1, 0]) / (4 * x), (r[0, 2] + r[2, 0]) / (4 * x)]
    elif k == 2:
        y = math.sqrt(1.0 - r[0, 0] + r[1, 1] - r[2, 2]) / 2.0
        q = [(r[0, 2] - r[2, 0]) / (4 * y), (r[0, 1] + r[1, 0]) / (4 * y), y, (r[1, 2] + r[2, 1]) / (4 * y)]
    else:
        z = math.sqrt(1.0 - r[0, 0] - r[1, 1] + r[2, 2]) / 2.0
        q = [(r[1, 0] - r[0, 1]) / (4 * z), (r[0, 2] + r[2, 0]) / (4 * z), (r[1, 2] + r[2, 1]) / (4 * z), z]
    q = np.asarray(q) / np.linalg.norm(q)
    return (q if q[0] >= 0 else -q).tolist()


def _fold(deg):
    return (deg + 90.0) % 180.0 - 90.0


class Rack(SkillMethods):
    def __init__(self, yaw=80.0, in_hand_deg=4.0, in_hand_across=0.0, tilt=10.0, grip_below_top=0.02, rows=800, holding=True,
                 read_yaw_error=0.0, read_rel_error=0.0, read_pos_error=(0.0, 0.0), wrist_sees=True, across_tilt=0.0, in_grip_tilt=-1.8, lid_toward=1.0,
                 gives=False, hand=None, wrist_places=False, lid_read_error=0.0):
        self.limits, self.rows, self.used_total = LIMITS, rows, 0
        # hand: a measured hand-over pose {'position', 'quaternion_wxyz'} (the observed right_ee_pose); the rack goes under it at the measured
        # wall-top height, the slot's line across the fingers', so only the hold comes from the capture
        if hand is not None:
            hand_rot = rs._rot(hand['quaternion_wxyz'])
            hand_tcp = np.asarray(hand['position'], dtype=float) + hand_rot @ np.asarray(TCP_OFFSET)
            yaw = _fold(math.degrees(math.atan2(hand_rot[1, 1], hand_rot[0, 1])) - 90.0)
        # gives: on the floor the plate slides up in the fingers under the push and the arm follows 2 mm short (round 4 rnd g1 rows 985-998);
        # pushed_m adds up how far it was pushed past the floor
        self.gives, self.pushed_m = gives, 0.0
        # wrist_places: the wrist slot reading also places the rack across the slot (round 7: its base's edges), as store_locate.base_shift
        self.wrist_places = wrist_places
        # in_grip_tilt's default is the lean WallX's hand-overs showed after tighten and level (the truth offline, median 1.7 degrees, to the
        # lid's side; rs.LEAN_IN_GRIP_DEG). lid_read_error: the wrist's lid reading off by this (round 7: +1.5..+3.5 on white lids, the
        # rack's white base counted with the lid; the dark lid read 0-1.4 whatever the lean)
        self.lid_read_error = lid_read_error
        # on a wall's top: the rows commanded against it and the furthest a target went under where the hand stopped (round 7, class L3)
        self.wall_rows, self.wall_under_m = 0, 0.0
        self.pos = np.array([0.34, -0.10, 0.79]) if hand is None else np.array([hand_tcp[0] - 0.01, hand_tcp[1] + 0.05, WALL_TOPS_TCP_Z - rs.SLOT_TOP_Z])
        self.yaw = yaw
        self.top_z = self.pos[2] + rs.SLOT_TOP_Z
        self.asked, self.reads, self.result = None, [], None
        self.read_yaw_error, self.read_rel_error, self.read_pos_error, self.wrist_sees = read_yaw_error, read_rel_error, np.asarray(read_pos_error), wrist_sees
        # the right hand over the rack's front, 14 cm over the wall tops, fingers across the slot, tilted back as OpenWAM holds it
        rot = _rv(_down(yaw + 90.0)[:, 1], tilt) @ _down(yaw + 90.0)
        # across_tilt: the fingers' line ``across_tilt`` degrees up, turned about the slot's line, as OpenWAM carries it (4-12 degrees, B2)
        rot = _rv([math.cos(math.radians(yaw)), math.sin(math.radians(yaw)), 0.0], across_tilt) @ rot
        self.grip = None
        tcp = np.array([self.pos[0] + 0.01, self.pos[1] - 0.05, self.top_z + 0.14])
        if hand is not None:
            rot, tcp = hand_rot, hand_tcp
        link = tcp - rot @ np.asarray(TCP_OFFSET)
        self.eef = {a: dict(START[a], gripper_opening=1.0) for a in START}
        self.eef['right'] = {'position': link.tolist(), 'quaternion_wxyz': _matrix_quat(rot), 'gripper_opening': 0.3 if holding else 0.0}
        # the laptop in the hand: its faces across the fingers, its middle plane rs.PLATE_Y_IN_HAND_M + in_hand_across along the fingers' line,
        # hanging (depth) down, gripped grip_below_top under its top edge, turned in_hand_deg about the vertical; its faces on the fingers, so
        # its normal is the fingers' line (tilted with it)
        n = rot[:, 1] / np.linalg.norm(rot[:, 1])
        b = np.array([0.0, 0.0, -1.0]) - n * (-n[2])
        b /= np.linalg.norm(b)
        frame = _rv([0.0, 0.0, 1.0], in_hand_deg) @ np.column_stack([np.cross(n, b), n, b])
        centre = tcp + rot[:, 1] * (rs.PLATE_Y_IN_HAND_M + in_hand_across) + b * (PLATE['d'] / 2 - grip_below_top)
        # in_grip_tilt: turned in the grip about its gripped edge (its own along line through the tool centre), off the fingers' line (B2 23:00)
        turn = _rv(frame[:, 0], in_grip_tilt)
        frame, centre = turn @ frame, tcp + turn @ (centre - tcp)
        self.lid_toward = lid_toward  # the wrist sees the lid when the plate's normal (its frame y) tilts up (1) or down (-1) off the fingers' line
        self.held = (rot.T @ frame, rot.T @ (centre - tcp)) if holding else None

    def truth(self):
        raise AssertionError('the skill read the truth')

    _poses = truth

    def _tcp_of(self, arm, link=None, quat=None):
        now = self.eef[arm]
        pos = np.asarray(now['position'] if link is None else link, dtype=float)
        return pos + rs._rot(now['quaternion_wxyz'] if quat is None else quat) @ np.asarray(TCP_OFFSET)

    def _plate(self, link=None, quat=None):
        rot = rs._rot(self.eef['right']['quaternion_wxyz'] if quat is None else quat)
        tcp = self._tcp_of('right', link, quat)
        frame_h, offset_h = self.held
        return rot @ frame_h, tcp + rot @ offset_h

    def _slot_axes(self):
        a = math.radians(self.yaw)
        return np.array([math.cos(a), math.sin(a), 0.0]), np.array([-math.sin(a), math.cos(a), 0.0])

    def _fits(self, frame, centre):
        along, across = self._slot_axes()
        rel = _fold(math.degrees(math.atan2(frame[1, 0], frame[0, 0])) - self.yaw)
        edge = centre + frame[:, 2] * PLATE['d'] / 2  # the bottom edge's middle
        plumb = math.degrees(math.acos(max(-1.0, min(1.0, -float(frame[2, 2])))))
        return (abs(rel) <= FIT_DEG and plumb <= FIT_TILT_DEG and abs(float((edge - self.pos) @ across)) <= FIT_M
                and abs(float((edge - self.pos) @ along)) <= 0.03)

    def _floor(self, frame, centre):
        """How low the laptop's bottom may go: the slot's floor when it fits, the walls' tops over them, else the table."""
        if self._fits(frame, centre):
            return self.top_z - rs.SLOT_DEPTH_M
        along, across = self._slot_axes()
        rel = centre - self.pos
        if abs(float(rel @ across)) <= WALL_Y + PLATE['t'] / 2 and abs(float(rel @ along)) <= WALL_X + PLATE['w'] / 2:
            return self.top_z
        return rs.TABLE_Z

    def _call(self, method, params):
        if method == 'state':
            return {'eef': self.eef, 'initial_eef': START, 'remaining_rows': self.rows - self.used_total}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked = params
                return {'delay_rows': 0}
            asked, self.asked = self.asked, None
            self.reads.append((asked['label'], asked['cameras']))
            return self._read(asked['label'], asked['cameras'])
        if method == 'skill_opening':
            self.used_total += params['steps']
            self.grip = params['command']
            return {'executed_rows': params['steps']}
        if method in ('skill_eef', 'skill_hold'):
            steps = params['steps']
            assert 1 <= steps <= 5, steps  # the host refuses a primitive outside 1..5 rows (round 6 held 10 in one)
            self.used_total += steps
            arm = params.get('arm')
            if method == 'skill_eef':
                assert math.dist(self.eef[arm]['position'], params['position']) <= 0.05 + 1e-6
                link = np.asarray(params['position'], dtype=float)
                if arm == 'right' and self.held is not None:
                    frame, centre = self._plate(link, params['quaternion_wxyz'])
                    bottom = float(centre[2] - PLATE['d'] / 2)
                    floor = self._floor(frame, centre)
                    if bottom < floor and self.gives and floor < self.top_z:  # on the slot's floor: slides up in the grip, the arm follows short
                        short = min(0.002, floor - bottom)
                        push = floor - bottom - short
                        frame_h, offset_h = self.held
                        rot = rs._rot(params['quaternion_wxyz'])
                        self.held = (frame_h, offset_h + rot.T @ np.array([0.0, 0.0, push]))
                        self.pushed_m += push
                        link = link + np.array([0.0, 0.0, short])
                    elif bottom < floor:  # it stands on something: the arm stops there
                        if floor == self.top_z:
                            self.wall_rows += steps
                            self.wall_under_m = max(self.wall_under_m, floor - bottom)
                        link = link + np.array([0.0, 0.0, floor - bottom])
                self.eef[arm]['position'] = link.tolist()
                self.eef[arm]['quaternion_wxyz'] = list(params['quaternion_wxyz'])
            for a in ([arm] if arm else list(self.eef)):
                self._gripper(a, params.get('gripper'))
            return {'executed_rows': steps}
        raise AssertionError(method)

    def _gripper(self, arm, gripper):
        if gripper == 'open' and arm == 'right' and self.held is not None:
            frame, centre = self._plate()
            bottom = float(centre[2] - PLATE['d'] / 2)
            self.result = 'standing' if self._fits(frame, centre) and bottom <= self.top_z - 0.01 else 'fallen'
            self.held = None
        if gripper == 'open':
            self.eef[arm]['gripper_opening'] = 1.0

    def _read(self, label, cameras):
        if label == 'rack':
            return {'pos': (self.pos + np.array([*self.read_pos_error, 0.0])).tolist(), 'yaw': [{'deg': self.yaw + self.read_yaw_error, 'score': 0.5}],
                    'confidence': 0.8, 'views': 1, 'note': 'kept'}
        if label == 'slot':
            assert cameras == ['cam_right_wrist']
            if self.held is None or not self.wrist_sees:
                return None
            frame, _ = self._plate()
            plate_yaw = math.degrees(math.atan2(frame[1, 0], frame[0, 0])) % 180.0
            rel = _fold(plate_yaw - self.yaw) + self.read_rel_error
            hand = rs._rot(self.eef['right']['quaternion_wxyz'])
            in_grip = self.lid_toward * (math.degrees(math.asin(max(-1.0, min(1.0, float(frame[2, 1])))))
                                         - math.degrees(math.asin(max(-1.0, min(1.0, float(hand[2, 1]))))))
            tilt = None if in_grip < -1.0 else round(max(0.0, in_grip + self.lid_read_error), 1)  # the lid unseen when the plate tilts the other way in the grip
            kept = self.pos + np.array([*self.read_pos_error, 0.0])  # the head reading, kept; the wrist's reading of the rack's place beside it
            shift = round(float((self.pos - kept) @ self._slot_axes()[1]), 4) if self.wrist_places else None
            return {'pos': (self.pos if self.wrist_places else kept).tolist(), 'yaw': [{'deg': self.yaw, 'score': 0.5}], 'confidence': 0.8, 'views': 1,
                    'note': 'wrist (seen)',
                    'store': {'held': {'rel_yaw_deg': round(rel, 2), 'plate_yaw_deg': round(plate_yaw, 2), 'tcp_local_m': [0, 0, 0], 'strip_px': 50.0,
                                       'lines': {'plate': 3, 'rack': 4}, 'classified': 'seen', 'plate_spread_deg': 0.3, 'rack_across_m': shift,
                                       'lid_px': 5.0 if tilt is None else 16.5 + tilt / 0.213, 'plate_rel_tilt_deg': tilt}}}
        if label == 'laptop':
            if self.held is not None:
                return {'pos': self._tcp_of('right').tolist(), 'yaw': [], 'confidence': 0.8, 'views': 1, 'note': 'hand', 'store': {'place': 'hand', 'area_px': 3000}}
            if self.result is None:
                return None
            standing = self.result == 'standing'
            return {'pos': self.pos.tolist(), 'yaw': [], 'confidence': 0.8, 'views': 1, 'note': 'rack',
                    'store': {'place': 'rack', 'standing': standing, 'fit': {'upright': 0.7 if standing else 0.2, 'lean-60': 0.2 if standing else 0.6},
                              'area_px': 2400}}
        raise AssertionError(label)


def test_turns_the_held_laptop_to_the_slot_and_stores_it():
    api = Rack(in_hand_deg=4.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert api.result == 'standing'
    assert out['arm'] == 'right'
    assert abs(out['rel_yaw_deg'][0]) == pytest.approx(4.0, abs=0.3)  # read off before the turn
    assert abs(out['rel_yaw_deg'][-1]) <= rs.YAW_TOL_DEG
    assert out['turns'] and out['stop_over_tops_m'] <= rs.SEATED_MAX_M
    assert out['verify']['verdict'] == 'standing'
    assert out['rows'] <= rs.SKILL_ROWS
    assert all(label != 'truth' for label, _ in api.reads)


def test_on_the_floor_one_short_step_stops_the_descent_though_the_laptop_gives_in_the_grip():
    """Round 4 rnd g1: on the floor the plate slid in the fingers, the arm followed 2 mm short of each step and the descent went on to its
    deepest, 2.7 cm more; it tipped while held. One short step in the slot stops it now."""
    api = Rack(in_hand_deg=1.0, gives=True)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert out['descents'][-1]['stopped'] == 'contact', out['descents']
    assert out['stop_over_tops_m'] > rs.DEEPEST_TCP_M + 0.01
    assert api.pushed_m <= rs.STEP_M + 1e-6, api.pushed_m


def test_unturned_it_stands_on_the_walls_and_the_arm_stops():
    """The failure the skill is for: the same hold, lowered without the turn, stops on the walls' tops (OpenWAM's first tries)."""
    api = Rack(in_hand_deg=4.0)
    rot = rs._rot(api.eef['right']['quaternion_wxyz'])
    quat = api.eef['right']['quaternion_wxyz']
    tcp = api._tcp_of('right')
    over = np.array([api.pos[0], api.pos[1]]) - (rot[:, 1] - np.array([0, 0, rot[2, 1]]))[:2] * rs.PLATE_Y_IN_HAND_M
    for f in (0.5, 1.0):
        link = np.array([*(tcp[:2] + (over - tcp[:2]) * f), tcp[2]]) - rot @ np.asarray(TCP_OFFSET)
        api._call('skill_eef', {'arm': 'right', 'position': link.tolist(), 'quaternion_wxyz': quat, 'gripper': 'closed', 'steps': 1})
    for _ in range(20):  # 1 cm a step from where the hand is, as far as it follows
        link = np.asarray(api.eef['right']['position']) - np.array([0.0, 0.0, 0.01])
        api._call('skill_eef', {'arm': 'right', 'position': link.tolist(), 'quaternion_wxyz': quat, 'gripper': 'closed', 'steps': 1})
    assert api._tcp_of('right')[2] - api.top_z > rs.SEATED_MAX_M


def test_a_laptop_off_the_fingers_middle_is_found_by_the_search_across():
    api = Rack(in_hand_deg=-3.0, in_hand_across=0.005)
    out = api.rack_insert_obs()
    assert out['descents'][0]['stopped'] == 'held_up'
    assert out['descents'][0]['over_tops_m'] > rs.SEATED_MAX_M
    assert out['status'] == 'stored', out
    assert len(out['descents']) >= 2


def test_set_on_a_wall_top_the_descent_stops_at_the_first_held_up_step_and_does_not_press():
    """Round 6 random g0 (both attempts): the first descent set the laptop on a wall top and each step's target was sent three times, the
    next 5 mm lower: 19 and 26 rows against the wall, targets up to 12.7 mm under the hand, the gripper opening reading falling from 0.053
    to 0; the grip gave at the floor after and the laptop tipped. One primitive a step, and on the walls the first short step ends the descent."""
    api = Rack(in_hand_deg=-3.0, in_hand_across=0.005)
    out = api.rack_insert_obs()
    walls = [d for d in out['descents'] if d['stopped'] == 'held_up']
    assert walls and walls[0]['over_tops_m'] > rs.SEATED_MAX_M
    # each landing: at most the step that reached the wall (short by less than WALL_SHORT_M, so not yet a stop) and the one after, two rows each
    assert api.wall_rows <= 4 * len(walls), (api.wall_rows, out['descents'])  # 12 a landing before the change
    assert api.wall_under_m < rs.STEP_M + rs.WALL_SHORT_M, api.wall_under_m
    assert out['status'] == 'stored', out
    assert all('opening' in d for d in out['descents'])


def test_a_rack_read_7_mm_off_across_by_the_head_camera_is_placed_by_the_wrists_reading():
    """Round 6 random g0 (out-ht13, the truth offline): the head camera's rack reading at row 0 was 6.8-7.5 mm off across the slot in all
    five trials; the laptop went down outside a wall and fell. The wrist view's reading of the rack's base edges moves the slot's middle."""
    across = np.array([-math.sin(math.radians(80.0)), math.cos(math.radians(80.0))])
    head_only = Rack(in_hand_deg=2.0, read_pos_error=tuple(0.007 * across))
    before = head_only.rack_insert_obs()  # the kinematic rack has no outside of a wall: reached through wall tops and the search, or not
    assert before['status'] != 'stored' or any(d['stopped'] == 'held_up' for d in before['descents']), before
    api = Rack(in_hand_deg=2.0, read_pos_error=tuple(0.007 * across), wrist_places=True)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored' and api.result == 'standing', out
    assert out['rack_wrist'] and out['rack_wrist'][-1]['across_m'] == pytest.approx(-0.007, abs=5e-4)
    assert all(d['stopped'] == 'contact' for d in out['descents']), out['descents']  # straight in: no wall top first


@pytest.mark.parametrize('lid_read_error', [2.6, -1.8], ids=['white lid read high', 'dark lid read 0'])
def test_a_small_lid_reading_does_not_place_the_bottom_edge(lid_read_error, monkeypatch):
    """Round 7 (out-ht14, the truth offline): the lid read 3.1-5.9 degrees on the white-lid laptops where the lean was 0.9-2.6 (the rack's
    white base counted with the lid) and 0-1.4 on the dark-lid one at 0.4-4.0; placed by it, with the rack placed exactly, standard g1 and g2
    came down on a wall top 7 mm off. Under LID_TRUST_DEG the bottom edge is placed by the lean WallX's hand-overs showed."""
    api = Rack(in_hand_deg=2.0, lid_read_error=lid_read_error)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored' and [d['stopped'] for d in out['descents']] == ['contact'], out
    monkeypatch.setattr(rs, 'LID_TRUST_DEG', 0.0)  # as before round 7's third fix: the reading used whatever its size
    old = Rack(in_hand_deg=2.0, lid_read_error=lid_read_error).rack_insert_obs()
    assert old['descents'][0]['stopped'] == 'held_up', old['descents']


def test_a_large_lid_reading_still_places_the_bottom_edge():
    """OpenWAM's carries (4-12 degrees and more in the grip), which the lid reading was fitted on: at LID_TRUST_DEG or more it is used."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-7.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert out['bottom'][0]['rel_tilt_deg'] >= rs.LID_TRUST_DEG


def test_a_laptop_too_far_off_is_let_go_high_and_not_called_stored():
    api = Rack(in_hand_deg=2.0, in_hand_across=0.012)
    out = api.rack_insert_obs()
    assert out['status'] == 'not_standing', out
    assert out['stop_over_tops_m'] > rs.SEATED_MAX_M
    assert api.result == 'fallen'


def test_refusals_move_nothing_or_keep_the_laptop():
    api = Rack(holding=False)
    out = api.rack_insert_obs()
    assert out['status'] == 'not_holding'
    api = Rack(in_hand_deg=30.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'turn_too_far' and api.held is not None
    api = Rack(wrist_sees=False)
    out = api.rack_insert_obs()
    assert out['status'] == 'slot_not_seen' and api.held is not None


def test_a_reading_that_never_settles_stops_misaligned_holding_the_laptop():
    api = Rack(in_hand_deg=0.0, read_rel_error=2.0)  # the wrist reads 2 degrees whatever the hand does: the turns chase it
    api_reads = []
    original = api._read

    def drifting(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            api_reads.append(reading['store']['held']['rel_yaw_deg'])
            reading['store']['held']['rel_yaw_deg'] = 2.0
        return reading

    api._read = drifting
    out = api.rack_insert_obs()
    assert out['status'] == 'misaligned', out
    assert api.held is not None
    assert len(out['turns']) == rs.YAW_TRIES


def test_check_reads_without_moving():
    api = Rack()
    before = [dict(api.eef[a]) for a in ('left', 'right')]
    out = api.laptop_check_obs()
    assert out['status'] == 'elsewhere' and out['laptop']['place'] == 'hand'
    assert [api.eef[a]['position'] for a in ('left', 'right')] == [b['position'] for b in before]


def test_the_store_primitives_run_under_observed_only_without_sim_truth():
    """User 2026-11-02: no round executes with truth read. rack_insert_obs and laptop_check_obs read only api.locate and the arms' state, so
    L3SL's skills block passes with review.sim_truth left out; with a truth-reading primitive beside them it does not."""
    from oeh_policy import rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    store = {'enabled': True, 'primitives': ['locate', 'rack_insert_obs', 'laptop_check_obs'], 'truth_in_cell': False, 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'rack'}}
    out = rescue_skills.validate_rescue_skills(store, review)
    assert out['primitives'] == ['locate', 'rack_insert_obs', 'laptop_check_obs']
    with pytest.raises(ValueError, match='sim_truth'):
        rescue_skills.validate_rescue_skills({**store, 'primitives': ['locate', 'rack_insert_obs', 'regrasp']}, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in store.items() if k != 'locate'} | {'primitives': ['rack_insert_obs']}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})
    assert 'api.rack_insert_obs(' in text and 'api.laptop_check_obs(' in text


def test_the_store_reading_passes_the_perception_client():
    from oeh_policy import rescue_locate
    assert 'store' in rescue_locate.READING_MORE


def test_a_hand_tilted_across_the_slot_is_tightened_and_levelled_before_the_descent():
    """B2 2026-11-02: OpenWAM carries the fingers' line 4-12 degrees up and the plate follows it, so its bottom edge hangs about 1 cm across the
    slot; turned for the heading alone the laptop went in 0 of 4 times. The grip is tightened and the hand levelled first."""
    api = Rack(in_hand_deg=3.0, across_tilt=8.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert api.grip == rs.GRIP_COMMAND and out['grip']['command'] == rs.GRIP_COMMAND
    assert out['levels'] and abs(out['tilt_deg'][-1]) <= rs.LEVEL_TOL_DEG
    assert abs(out['levels'][0]['level_deg']) == pytest.approx(8.0, abs=0.5)


def test_unlevelled_the_tilted_laptop_does_not_go_in(monkeypatch):
    monkeypatch.setattr(rs, 'LEVEL_TOL_DEG', 30.0)
    monkeypatch.setattr(rs, 'LEVER_M', 0.0)  # nor moved across for the tilt
    api = Rack(in_hand_deg=3.0, across_tilt=8.0)
    out = api.rack_insert_obs()
    assert out['status'] != 'stored'
    assert api.result == 'fallen'


def test_a_fingers_line_far_from_level_is_refused_holding_the_laptop():
    api = Rack(across_tilt=25.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'tilt_too_far' and api.held is not None


def test_a_loose_wrist_reading_is_read_again_from_beside_the_slot():
    """B2 22:31: a read from plate lines 1.1 degrees apart and 2 rack lines was 2.2 degrees off; such reads are not turned on."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0)
    original = api._read
    calls = []

    def loose_first(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            calls.append(1)
            if len(calls) == 1:
                reading['store']['held'].update(rel_yaw_deg=-2.2, plate_spread_deg=1.1, lines={'plate': 3, 'rack': 2})
        return reading

    api._read = loose_first
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert out['loose_reads'] and out['read_aside_m'] != 0.0
    assert -2.2 not in out['rel_yaw_deg']


def test_the_levelled_hand_stays_level_when_it_moves_to_read_from_beside():
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, wrist_sees=False)
    seen = []
    original = api._read

    def beside_only(label, cameras):
        if label == 'slot':
            seen.append(rs._rot(api.eef['right']['quaternion_wxyz'])[2, 1])
            api.wrist_sees = len(seen) >= 2
        return original(label, cameras)

    api._read = beside_only
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert all(abs(math.degrees(math.asin(z))) <= rs.LEVEL_TOL_DEG for z in seen)


def test_a_read_from_enough_rack_lines_is_used_though_the_plate_lines_spread():
    """B2 23:00: R08 std g1 reads spread 0.5-0.8 degrees over 3-6 rack lines were within 0.5 degrees; a 0.5 gate refused them all (slot_not_seen)."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0)
    original = api._read

    def spread(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            reading['store']['held'].update(plate_spread_deg=0.8, lines={'plate': 3, 'rack': 4})
        return reading

    api._read = spread
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert not out.get('loose_reads')


def test_a_laptop_turned_in_the_grip_is_moved_across_until_its_bottom_edge_is_over_the_slot():
    """Round 3: levelled, the plate still hung 1-17 degrees off the fingers' line, turned about its gripped edge, and its bottom edge missed the
    slot; turning the hand to hang it plumb made it jump in the grip. The hand is moved across instead, its orientation kept."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-7.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert out['places'] and abs(out['bottom'][-1]['across_m']) <= rs.BOTTOM_TOL_M
    assert out['bottom'][0]['rel_tilt_deg'] == pytest.approx(7.0, abs=0.3)
    assert abs(out['tilt_deg'][-1]) <= rs.LEVEL_TOL_DEG  # not turned off level for it


def test_unmoved_for_the_tilt_in_the_grip_the_laptop_does_not_go_in():
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-7.0)
    original = api._read

    def no_lid(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            reading['store']['held'].update(plate_rel_tilt_deg=0.0)
        return reading

    api._read = no_lid
    assert api.rack_insert_obs()['status'] != 'stored'


def test_a_plate_tilted_too_far_in_the_grip_is_refused_holding_the_laptop():
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-24.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'plate_tilt_too_far' and api.held is not None


def test_a_plate_that_swings_in_the_grip_as_the_hand_moves_is_read_again_and_placed_again():
    """Round 4, R08 std g2: moved 14 mm across, the plate swung 5 degrees further in the grip and showed one edge to the wrist; the reads after
    gave nothing, the stale tilt was placed on and the bottom went down 11 mm across the slot. The lid's width is read without the edges."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-7.0)
    original = api._read
    first, swung = [], []

    def swinging(label, cameras):
        if label == 'slot' and api.held is not None:
            tcp = api._tcp_of('right')
            first.append(tcp) if not first else None
            if not swung and math.dist(tcp[:2], first[0][:2]) > 0.005:
                frame_h, offset_h = api.held
                turn = _rv(frame_h[:, 0], -3.0)  # to 10 degrees: the walls take up to about 11
                api.held = (turn @ frame_h, turn @ offset_h)
                swung.append(1)
                reading = original(label, cameras)
                held = reading['store']['held']
                reading.update(yaw=[], confidence=0.1)
                reading['store']['held'] = {'classified': 'lid_only', 'lines': {'plate': 1, 'rack': 2}, 'lid_px': held['lid_px'],
                                            'plate_rel_tilt_deg': held['plate_rel_tilt_deg']}
                return reading
        return original(label, cameras)

    api._read = swinging
    out = api.rack_insert_obs()
    assert swung and out['status'] == 'stored', out
    assert max(b['rel_tilt_deg'] or 0 for b in out['bottom']) == pytest.approx(10.0, abs=0.5)
    assert abs(out['bottom'][-1]['across_m']) <= rs.BOTTOM_TOL_M and not out.get('stale_tilt')


def test_a_plate_that_turns_further_with_each_move_across_is_not_chased():
    """Validation, std g1 l29: each centimetre across turned the plate 3.5 degrees further in the grip, its bottom edge fell behind and the
    next move chased it, 4 cm and 17 degrees on. After TILT_GROWN_MOVES moves that each grew the tilt there are no more."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-7.0)
    original, start, turned = api._read, [], [-7.0]

    def dragging(label, cameras):
        if label == 'slot' and api.held is not None:
            tcp = api._tcp_of('right')
            if not start:
                start.append(tcp)
            want = -7.0 - 350.0 * math.dist(tcp[:2], start[0][:2])  # 3.5 degrees further a centimetre, as it was dragged
            frame_h, offset_h = api.held
            turn = _rv(frame_h[:, 0], want - turned[-1])
            api.held = (turn @ frame_h, turn @ offset_h)
            turned.append(want)
        return original(label, cameras)

    api._read = dragging
    out = api.rack_insert_obs()
    assert out.get('chase_stopped') and len(out['places']) == rs.TILT_GROWN_MOVES, out.get('bottom')
    # chased no further, and past what the walls take it is not lowered: held, for the Review to go on from
    assert out['status'] == 'plate_tilt_too_far' and api.held is not None and not out.get('descents')


def test_the_moves_to_read_from_beside_carry_the_plate_slowly(monkeypatch):
    api = Rack(in_hand_deg=4.0)
    original, calls = api._read, []

    def beside_only(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None and abs(float((api._tcp_of('right')[:2] - api.pos[:2]) @ api._slot_axes()[1][:2])) < 0.01:
            return None
        return reading

    api._read = beside_only
    go = rs._go
    monkeypatch.setattr(rs, '_go', lambda *a, **k: calls.append((rs._tcp(a[0], a[1]), np.asarray(a[2], dtype=float), a[5])) or go(*a, **k))
    out = api.rack_insert_obs()
    assert out['read_aside_m'] != 0.0
    asides = [v for k, v in out['log'][1].items() if k.startswith('aside_')]
    hover = api.top_z + rs.HOVER_TCP_M
    across = [(goal, speed) for now, goal, speed in calls if math.dist(now[:2], goal[:2]) > rs.CROSS_FREE_M and goal[2] > hover - 0.005]
    # the carry over the slot, then each move across at the hover: slowly, over the walls
    assert asides and len(across) >= 2 and all(speed == rs.PLACE_SPEED and goal[2] >= hover + rs.CROSS_LIFT_M - 1e-6 for goal, speed in across[1:])


def test_a_plate_hanging_past_what_the_walls_take_is_not_lowered_and_stays_held():
    api = Rack(in_hand_deg=3.0, across_tilt=6.0, in_grip_tilt=-14.0)
    out = api.rack_insert_obs()
    assert out['status'] == 'plate_tilt_too_far' and api.held is not None and api.result is None
    assert not out.get('descents')


class Catching(Rack):
    """A plate turned in its own plane as OpenWAM's grip left it in round 6 (std g1 l29, g2 l5): its lowest corner ``corner_below`` under its
    bottom edge's middle. Moved across with that corner under the wall tops over a wall's face, it is turned further across in the grip,
    3.5 degrees a centimetre (the truth, offline)."""

    def __init__(self, corner_below=0.045, **kw):
        super().__init__(**kw)
        self.corner_below, self.caught = corner_below, 0.0

    def _edge(self):
        frame, centre = self._plate()
        edge = centre + frame[:, 2] * PLATE['d'] / 2
        return float((edge - self.pos) @ self._slot_axes()[1]), float(edge[2]) - self.corner_below

    def _call(self, method, params):
        if method != 'skill_eef' or params.get('arm') != 'right' or self.held is None:
            return super()._call(method, params)
        a0, z0 = self._edge()
        out = super()._call(method, params)
        a1, z1 = self._edge()
        lo, hi = min(a0, a1), max(a0, a1)
        if min(z0, z1) < self.top_z and abs(a1 - a0) > 1e-4 and any(lo <= w and hi >= v for v, w in ((0.007, 0.02), (-0.02, -0.007))):
            deg = -350.0 * abs(a1 - a0)
            frame_h, offset_h = self.held
            turn = _rv(frame_h[:, 0], deg)
            self.held = (turn @ frame_h, turn @ offset_h)
            self.caught += deg
        return out


def _beside_first(api):
    """The wrist sees the rack only from beside the slot's middle, the first read over it unseen: the move to beside and back across."""
    original = api._read

    def read(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None and abs(float((api._tcp_of('right')[:2] - api.pos[:2]) @ api._slot_axes()[1][:2])) < 0.01 \
                and not api.reads[:-1].count(('slot', ['cam_right_wrist'])):
            return None
        return reading

    api._read = read


def test_a_plate_whose_corner_hangs_under_the_wall_tops_is_carried_over_the_walls():
    """Round 6: the lowest corner 7-22 mm under the wall tops at the hover; each move across caught a wall (10 of 10 runs, the truth)."""
    api = Catching(in_hand_deg=3.0, across_tilt=6.0, grip_below_top=0.008)  # the bottom edge's middle 3.2 cm over the tops at the hover
    _beside_first(api)
    out = api.rack_insert_obs()
    assert out['read_aside_m'] != 0.0 and out['log'][1]['aside_1'].get('lifted')
    assert api.caught == 0.0, api.caught
    assert out['status'] == 'stored', out['status']


def test_unlifted_the_corner_catches_the_wall_and_the_plate_turns_further(monkeypatch):
    monkeypatch.setattr(rs, 'CROSS_LIFT_M', 0.0)
    api = Catching(in_hand_deg=3.0, across_tilt=6.0, grip_below_top=0.008)
    _beside_first(api)
    out = api.rack_insert_obs()
    assert api.caught < -5.0, (api.caught, out['status'])


def test_a_short_move_across_stays_at_its_height(monkeypatch):
    api = Rack(in_hand_deg=3.0, across_tilt=6.0)
    zs, go = [], rs._go
    monkeypatch.setattr(rs, '_go', lambda *a, **k: zs.append(a[2][2]) or go(*a, **k))
    now = rs._tcp(api, 'right')
    rs._across(api, 'right', now[:2] + np.array([0.003, 0.0]), float(now[2]), rs._quat(api, 'right'), rs.PLACE_SPEED)
    assert zs == [pytest.approx(float(now[2]))]
    zs.clear()
    rs._across(api, 'right', now[:2] + np.array([0.03, 0.0]), float(now[2]), rs._quat(api, 'right'), rs.PLACE_SPEED)
    assert zs[0] == pytest.approx(float(now[2]) + rs.CROSS_LIFT_M) and zs[1] == zs[0] and zs[2] == pytest.approx(float(now[2]))


def test_a_laptop_turned_past_what_the_wrist_reads_is_turned_first_by_the_head_cameras_heading():
    """Std g2 l5 (rounds 5-7): the plate 12 degrees off the slot, the wrist saw only its lid from every place. The fingers' line follows the
    plate within 2 degrees (round 7 truth), so the hand is first turned across the slot as the head camera read the rack."""
    api = Rack(in_hand_deg=1.0, across_tilt=6.0)
    hand_off = 12.0  # the hand (and the plate it holds) turned this far about the vertical through the tool centre
    from oeh_policy.rescue_skills import quat_mul
    a = math.radians(hand_off)
    q = rs._geom().unit(quat_mul((math.cos(a / 2), 0.0, 0.0, math.sin(a / 2)), tuple(api.eef['right']['quaternion_wxyz'])))
    tcp = api._tcp_of('right')
    api.eef['right']['quaternion_wxyz'] = list(q)
    api.eef['right']['position'] = (tcp - rs._rot(q) @ np.asarray(TCP_OFFSET)).tolist()
    original = api._read

    def lid_only_past_5(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None and abs(reading['store']['held']['rel_yaw_deg']) > 5.0:
            return None
        return reading

    api._read = lid_only_past_5
    out = api.rack_insert_obs()
    assert out['pre_turn'] and abs(abs(out['pre_turn'][0]['turn_deg']) - hand_off) < 2.0, out['pre_turn']
    assert out['status'] == 'stored', out['status']


def test_lines_fold_into_a_half_turn():
    assert [rs._fold_deg(d) for d in (10.0, 100.0, -100.0, 90.0, 179.0)] == pytest.approx([10.0, -80.0, 80.0, 90.0, -1.0])


def test_a_turn_by_a_good_read_is_kept_when_the_read_after_it_sees_only_the_lid():
    """Round 7b, std g2 l5: a good read, its turn, then the lid only from there and loose reads from beside: the turn was dropped."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0)
    original, n = api._read, []

    def lid_after_first(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            n.append(1)
            if len(n) >= 2:
                held = reading['store']['held']
                if len(n) == 2:
                    held.update(classified='lid_only', rel_yaw_deg=None, plate_spread_deg=None)
                else:
                    held.update(plate_spread_deg=3.2)  # loose from beside
        return reading

    api._read = lid_after_first
    out = api.rack_insert_obs()
    assert out['unconfirmed_turns'] and out['turns'], out.get('loose_reads')
    assert out['status'] == 'stored', out['status']


def test_a_read_from_many_rack_lines_and_plate_lines_two_degrees_apart_is_used():
    """Rounds 6-7 against the truth: 3+ rack lines, plate lines 1.5-2.5 degrees apart read within 0.2-0.65 (median)."""
    api = Rack(in_hand_deg=3.0, across_tilt=6.0)
    original = api._read

    def spread_2(label, cameras):
        reading = original(label, cameras)
        if label == 'slot' and reading is not None:
            reading['store']['held'].update(plate_spread_deg=2.0, lines={'plate': 3, 'rack': 5})
        return reading

    api._read = spread_2
    out = api.rack_insert_obs()
    assert not out.get('loose_reads') and out['read_aside_m'] == 0.0 and out['status'] == 'stored'


CRADLE = np.array([0.05, 0.10, 0.92])  # the stand's cradle, the stand along the world's x
HANG_TOL_M = 0.016  # a release within this across the cradle hangs (round 2's truth probe: 1.6 cm held, 2.2 cm fell)


class Stand(Rack):
    """The left hand holding the headphones by a cup over their stand, the band's bridge ``bridge`` over the tool centre and ``across``
    across the cradle. Lowered onto the saddle the band rests REST over the cradle (higher off the middle) and the cup slides in the fingers:
    the hand goes on down, the bridge does not. Let go, the band hangs within HANG_TOL_M. The head camera's band top: 6 px up a cm of
    height, 3.6 px up a cm across (away from the robot). ``floor``: the hand held up this far under where it starts (the arm stops)."""
    REST = 0.02

    def __init__(self, across=0.04, along=0.0, height=0.025, read_error=0.0, pole_seen=True, headset_seen=True, opening=0.41, floor=None,
                 side=False, side_error=0.0, side_seen=True, drag=None, side_band_z=None, right_floor=None, right_reach_y=None, post_clear=None, **kw):
        super().__init__(holding=False, **kw)
        self.read_error, self.pole_seen, self.headset_seen = read_error, pole_seen, headset_seen
        # side: the right hand open (WallX hands over with it open at home, out-hv2), its wrist camera reading the across alone, off by side_error
        self.side_error, self.side_seen = side_error, side_seen
        # drag: the band on the saddle, the hand goes only this share of a step down (the cups dragging in the fingers, out-ht7 rnd g1);
        # side_band_z: the side view's band top over the cradle (out-ht7 std g0: -5 cm, off the saddle); right_floor: the right tool centre
        # held up at this height over the cradle (out-ht7 std g1/g2: the first view pose not reached)
        self.drag, self.side_band_z, self.right_floor = drag, side_band_z, right_floor
        self.post_clear = post_clear  # the band under this over the cradle cannot move across: the stand holds it (round 3 std g0)
        self.right_reach_y = right_reach_y  # the right tool centre stops at this y (world): the standard layouts' stand past its reach (round 3 std g1)
        self.aim_across = None
        self.eef['right']['gripper_opening'] = 1.0 if side else 0.0
        self.bridge_off = np.array([0.0, 0.0, 0.10])  # the bridge from the tool centre, in the world (changes as the cup slides)
        tcp = CRADLE + np.array([along, across, height]) - self.bridge_off
        link = tcp - rs._rot(START['left']['quaternion_wxyz']) @ np.asarray(TCP_OFFSET)
        self.eef['left'] = {'position': link.tolist(), 'quaternion_wxyz': list(START['left']['quaternion_wxyz']), 'gripper_opening': opening}
        self.hung = None
        self.floor = None if floor is None else self._tcp_of('left')[2] - floor
        self.let_go = None  # the bridge where it was let go

    def _bridge(self):
        return self.let_go if self.let_go is not None else self._tcp_of('left') + self.bridge_off

    def _rest_z(self, bridge):
        rel = bridge - CRADLE
        if abs(rel[0]) > 0.08 or abs(rel[1]) > 0.03:
            return -1.0  # past the saddle: nothing under the band but the table
        return CRADLE[2] + self.REST + 0.5 * abs(rel[1])

    def _call(self, method, params):
        if method == 'skill_eef' and params.get('arm') == 'left' and self.hung is None:
            assert 1 <= params['steps'] <= 5
            assert math.dist(self.eef['left']['position'], params['position']) <= 0.05 + 1e-6
            self.used_total += params['steps']
            was_z = self.eef['left']['position'][2]
            was_y = self.eef['left']['position'][1]
            self.eef['left']['position'] = list(params['position'])
            if self.post_clear is not None and self._bridge()[2] < CRADLE[2] + self.post_clear:  # held by the stand: no move across
                self.eef['left']['position'][1] = was_y
            self.eef['left']['quaternion_wxyz'] = list(params['quaternion_wxyz'])
            if self.floor is not None and self._tcp_of('left')[2] < self.floor:  # held up: the hand stays at the floor
                self.eef['left']['position'][2] += self.floor - self._tcp_of('left')[2]
            if self.drag is not None and self._bridge()[2] < self._rest_z(self._bridge()) + 1e-9 and self.eef['left']['position'][2] < was_z:
                self.eef['left']['position'][2] = was_z - self.drag * (was_z - self.eef['left']['position'][2])  # dragged: part of the step
            bridge = self._bridge()
            rest = self._rest_z(bridge)
            if bridge[2] < rest:  # the band on the saddle: the cup slides up the fingers
                self.bridge_off = self.bridge_off + np.array([0.0, 0.0, rest - bridge[2]])
            if params.get('gripper') == 'open':
                rel = self._bridge() - CRADLE
                self.hung = abs(rel[1]) <= HANG_TOL_M and abs(rel[0]) <= 0.03 and rel[2] <= self.REST + 0.02
                self.let_go = CRADLE + np.array([rel[0], rel[1], self.REST]) if self.hung else None
                self.eef['left']['gripper_opening'] = 1.0
            return {'executed_rows': params['steps']}
        out = super()._call(method, params)
        self._right_held(method, params)
        return out

    def _right_held(self, method, params):
        if method != 'skill_eef' or params.get('arm') != 'right':
            return
        if self.right_reach_y is not None and float(self._tcp_of('right')[1]) > self.right_reach_y:  # out of reach: held back at that y
            self.eef['right']['position'][1] -= float(self._tcp_of('right')[1]) - self.right_reach_y
        if self.right_floor is None:
            return
        tcp = self._tcp_of('right')
        floor = float(CRADLE[2]) + self.right_floor
        if abs(float(tcp[1] - CRADLE[1])) < 0.12 and float(tcp[2]) < floor:  # over the stand only: held up, the hand stays at the floor
            self.eef['right']['position'][2] += floor - float(tcp[2])

    def _read(self, label, cameras):
        if label == 'pole':
            return {'pos': CRADLE.tolist(), 'yaw': [], 'confidence': 0.8, 'views': 1, 'note': 'kept', 'store': {'cradle': CRADLE.tolist()}} if self.pole_seen else None
        if label == 'headset_hang':
            near = self.asked_near
            if not self.headset_seen or (self.hung is not None and not self.hung):  # fallen off: none near the cradle
                return None
            bridge = self._bridge()
            rel = bridge - CRADLE
            # the band's top on the plane ``near`` z: off by the height difference along the camera's slant (1 cm in z reads 1.7 cm in y)
            across = rel[1] - 1.7 * (bridge[2] - near[2]) + self.read_error
            if self.aim_across is None:
                self.aim_across = round(float(across), 4)
            row = int(round(200 - 600 * rel[2] - 360 * rel[1]))
            return {'pos': bridge.tolist(), 'yaw': [], 'confidence': 0.8, 'views': 1, 'note': 'band top',
                    'store': {'cradle': CRADLE.tolist(), 'across_m': round(float(across), 4), 'along_m': round(float(rel[0]), 4), 'top_px': [row, 300]}}
        if label == 'headset_side':
            aim = CRADLE + [0.0, self.aim_across, rs.HANG_FIRST_M]  # aimed at the band as the head first read it, from one of the poses
            assert cameras == ['cam_right_wrist']
            assert min(math.dist(self._tcp_of('right'), rs._view_pose(aim, d, a, y)[0]) for d, a, _, y in rs.HANG_VIEWS) <= rs.HANG_VIEW_TOL_M
            self.side_reads = getattr(self, 'side_reads', 0) + 1
            if not self.side_seen or (self.hung is not None and not self.hung):
                return None
            rel = self._bridge() - CRADLE
            error = self.side_error if not isinstance(self.side_error, list) else self.side_error[min(self.side_reads, len(self.side_error)) - 1]
            store = {'cradle': CRADLE.tolist(), 'across_m': round(float(rel[1] + error), 4), 'across_from': 'head cradle'}
            if self.side_band_z is not None:
                store['band_z'] = round(float(CRADLE[2] + self.side_band_z), 4)
            return {'pos': self._bridge().tolist(), 'yaw': [], 'confidence': 0.9, 'views': 1, 'note': 'side view (head cradle)', 'store': store}
        if label == 'headset':
            if self.hung is None:
                return None
            self.read_whole_table = True
            return {'pos': [-0.5, 0.2, 0.8056], 'yaw': [], 'confidence': 0.8, 'views': 1, 'note': 'table', 'store': {'place': 'table'}}  # out-ht3
        raise AssertionError(label)

    def locate(self, label, cameras=None, near=None, **kw):
        self.asked_near = near
        return super().locate(label, cameras=cameras, near=near, **kw)


def test_the_headphones_are_moved_over_the_cradle_lowered_until_the_band_rests_and_hung():
    api = Stand(across=-0.04)
    out = api.headset_hang_obs()
    assert out['status'] == 'on_stand', out
    assert api.hung
    assert out['passes'][0]['read_at'] == 'hand_over' and 'moved' in out['passes'][0]
    rests = [p for p in out['passes'] if p['read_at'] == 'rest']
    assert rests and all(p['stopped'] == 'band' for p in rests)
    assert abs(rests[-1]['across_m']) <= rs.HANG_ACROSS_OK_M


def test_the_hand_goes_on_down_past_the_rest_but_the_band_stops_it():
    """out-ht2: the cups slide in the fingers, the arm never stalls; the band's top no longer following the hand is the rest."""
    api = Stand(across=0.0)
    out = api.headset_hang_obs()
    rest = out['passes'][1]
    assert rest['stopped'] == 'band' and rest['steps'][-1]['band_down_px'] < rs.HANG_REST_PX
    assert out['status'] == 'on_stand', out


def test_let_go_it_is_read_on_the_stand_near_the_cradle_not_on_the_table():
    """out-ht3: the whole-table read took something else on the table for the headphones, 7 of 7."""
    api = Stand(across=-0.04)
    out = api.headset_hang_obs()
    assert out['status'] == 'on_stand' and out['after']['place'] == 'stand' and not getattr(api, 'read_whole_table', False)


def test_fallen_off_it_is_read_on_the_table():
    api = Stand(across=0.02, read_error=-0.015)  # not moved, on the saddle 2 cm across; resting it reads within the tolerance
    out = api.headset_hang_obs()
    assert api.hung is not None and not api.hung and out['status'] == 'not_on_stand', out


def test_the_arm_stopping_after_the_band_stopped_is_resting():
    api = Stand(across=0.0, floor=0.02)  # the band stops following a step down, the hand is held up the step after
    out = api.headset_hang_obs()
    assert out['passes'][1]['stopped'] == 'arm' and out['status'] == 'on_stand', out


def test_the_arm_stopping_with_the_band_never_still_is_not_let_go():
    """out-ht3: stalls with no still step before them let go 2.7-3.9 cm over the cradle; one A fell turned 25 degrees."""
    api = Stand(across=0.0, floor=0.002)
    start = api._tcp_of('left')[2]
    out = api.headset_hang_obs()
    assert out['status'] == 'not_rested' and api.hung is None, out
    assert [p['stopped'] for p in out['passes'][1:]] == ['blocked'] * (1 + rs.HANG_FIXES)
    assert all(p['moved']['by_m'] == 0.0 for p in out['passes'][1:] if 'moved' in p)  # out-ht4: blocked readings drove it off the saddle
    assert abs(api._tcp_of('left')[2] - start) <= 0.02


def test_from_the_other_side_it_moves_the_other_way():
    out = Stand(across=0.035).headset_hang_obs()
    assert out['status'] == 'on_stand', out


def test_a_reading_off_by_a_cm_still_hangs():
    out = Stand(across=-0.04, read_error=0.012).headset_hang_obs()
    assert out['status'] == 'on_stand', out


def test_a_resting_reading_over_the_tolerance_is_corrected_by_a_limited_move():
    api = Stand(across=-0.04, read_error=-0.02)  # the hand-over move leaves 2 cm; resting, it reads 4 cm
    out = api.headset_hang_obs()
    moves = [p['moved']['by_m'] for p in out['passes'][1:] if 'moved' in p]
    assert moves and all(abs(m) <= rs.HANG_FIX_MAX_M + 1e-9 for m in moves), out


def test_a_blocked_reading_never_moves_the_hand_across():
    """out-ht4, C b1: a blocked pass read +0.9, the hand moved, then -2.9, -4.5 cm, and it slid off the saddle."""
    api = Stand(across=0.0, floor=0.002, read_error=0.03)  # each blocked pass reads 3 cm (the plane unknown); the band is over the cradle
    out = api.headset_hang_obs()
    starts = api._tcp_of('left')
    assert out['status'] == 'not_rested', out
    moves = [p['moved'] for p in out['passes'] if 'moved' in p]
    assert moves[0]['by_m'] == -0.03 and all(m['by_m'] == 0.0 for m in moves[1:]), moves


def test_the_side_view_reads_the_across_where_the_head_camera_is_off_by_the_height():
    """out-ht3: the head camera read 1 cm of height as 1.8 cm across; the right wrist from the side reads the across alone (out-hv2)."""
    head_only = Stand(across=-0.04, read_error=0.025).headset_hang_obs()
    api = Stand(across=-0.04, read_error=0.025, side=True)
    out = api.headset_hang_obs()
    assert out['view']['used'] and api.side_reads >= 2 and out['status'] == 'on_stand' and api.hung, out
    assert all(p['across_from'] == 'side' for p in out['passes'] if 'across_from' in p)
    assert out['right_home'] is True and math.dist(api._tcp_of('right'), Stand()._tcp_of('right')) <= 0.006
    assert head_only['status'] != 'on_stand' or len(head_only['passes']) > len(out['passes'])


def test_held_up_each_time_but_over_the_cradle_from_the_side_it_is_let_go():
    """out-ht5 D g1: three passes stopped at the first step, the official check already counting it hung while held, +0.1 cm across."""
    api = Stand(across=0.0, floor=0.002, side=True)
    out = api.headset_hang_obs()
    assert out.get('let_go_held_up') and api.hung and out['status'] == 'on_stand', out
    assert [p['stopped'] for p in out['passes'][1:]] == ['blocked'] * (1 + rs.HANG_FIXES)


def test_held_up_each_time_and_off_the_cradle_from_the_side_it_is_kept():
    api = Stand(across=0.0, floor=0.002, side=True, side_error=[0.0, 0.02])  # right at the hand-over, then 2 cm off held up
    out = api.headset_hang_obs()
    assert out['status'] == 'not_rested' and api.hung is None and not out.get('let_go_held_up'), out
    assert all(p['moved']['by_m'] == 0.0 for p in out['passes'][1:] if 'moved' in p)  # the side's reading of a blocked pass moves nothing


def test_the_side_view_is_aimed_at_the_band_the_head_camera_read():
    """out-ht5: aimed at the cradle, 4-6 cm farther out, the right hand stopped short 4 of 7; out-hv2 aimed at the band reached 5 of 7."""
    api = Stand(across=-0.05, side=True)
    out = api.headset_hang_obs()
    assert out['view']['used'] and api.aim_across < -0.04 and out['status'] == 'on_stand', out


def test_without_the_headphones_in_the_side_view_the_head_camera_reads():
    out = Stand(across=-0.04, side=True, side_seen=False).headset_hang_obs()
    assert out['view']['used'] and out['status'] == 'on_stand', out
    assert all(p['across_from'] == 'head' for p in out['passes'] if 'across_from' in p)


def test_a_closed_right_hand_is_not_used_for_the_view():
    api = Stand(across=-0.04)
    out = api.headset_hang_obs()
    assert out['view'] == {'used': False, 'why': 'the right hand is closed'} and not getattr(api, 'side_reads', 0)


def test_far_along_the_saddle_the_hand_goes_back_by_a_capped_step():
    """out-ht3/4: A handed over +3.0-4.2 cm along slid off the saddle's end; at +1.9 it hung. The head's along overstates, so capped."""
    api = Stand(across=0.0, along=0.04)
    out = api.headset_hang_obs()
    assert out['passes'][0]['moved']['along_m'] == -rs.HANG_ALONG_FIX_MAX_M and out['status'] == 'on_stand', out
    near = Stand(across=0.0, along=0.02).headset_hang_obs()
    assert 'moved' not in near['passes'][0] and near['status'] == 'on_stand', near


def test_refusals_keep_the_headphones():
    for kw, status in (({'pole_seen': False}, 'no_stand_reading'), ({'headset_seen': False}, 'no_headset_reading'),
                       ({'opening': 1.0}, 'not_holding'), ({'along': 0.1}, 'not_over_stand'), ({'across': 0.1}, 'not_at_stand')):
        api = Stand(**kw)
        out = api.headset_hang_obs()
        assert out['status'] == status, (kw, out)
        assert api.hung is None, (kw, out)  # never let go


def test_lowered_beside_the_saddle_the_hand_goes_back_up_holding():
    api = Stand(along=0.1, across=0.0)
    start = api._tcp_of('left')[2]
    out = api.headset_hang_obs()
    assert out['status'] in ('not_over_stand', 'not_at_stand') and api.hung is None  # followed all the way down, or read off the stand
    assert -0.004 <= api._tcp_of('left')[2] - start <= rs.HANG_LIFT_M + 0.004  # back where the descent began (lifted for the along move)


def test_the_hang_reads_no_truth_and_needs_locate():
    from oeh_policy import rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    store = {'enabled': True, 'primitives': ['locate', 'headset_hang_obs'], 'truth_in_cell': False, 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'pole'}}
    out = rescue_skills.validate_rescue_skills(store, review)
    assert 'headset_hang_obs' in out['primitives']
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in store.items() if k != 'locate'} | {'primitives': ['headset_hang_obs']}, review)
    assert 'api.headset_hang_obs(' in rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})


def test_held_to_part_of_each_step_with_the_band_still_it_rests():
    """out-ht7 rnd g1: the band resting from the first step, the hand 0.3-0.5 cm a step (between the stall and a half step): 20 steps, out of
    rows, never let go."""
    api = Stand(across=0.0, drag=0.4)
    out = api.headset_hang_obs()
    rest = out['passes'][1]
    assert rest['stopped'] == 'band' and len(rest['steps']) <= 4, rest
    assert out['status'] == 'on_stand' and api.hung, out


def test_the_band_under_the_cradle_from_the_side_is_kept_held_and_handed_back():
    """out-ht7 std g0: the side view's band top 5 cm under the cradle at the hand-over, the headphones off the saddle; let go three times."""
    api = Stand(across=0.0, side=True, side_band_z=-0.05)
    start = api._tcp_of('left')
    out = api.headset_hang_obs()
    assert out['status'] == 'below_saddle' and api.hung is None and out['below_saddle_m'] == pytest.approx(0.05, abs=1e-3), out
    assert math.dist(api._tcp_of('left'), start) <= 1e-6 and out['right_home'] is True
    over = Stand(across=0.0, side=True, side_band_z=0.016).headset_hang_obs()  # out-ht7: the five others read 1.6-4.7 cm over
    assert over['status'] == 'on_stand', over


def test_held_up_short_of_the_first_view_it_tries_the_second():
    """out-ht7 std g1/g2: the right hand held up 2.6 and 4.6 cm short of the view; the head camera read alone, B off by +3 cm, and it fell."""
    floor = 0.14  # over the cradle: 2.6 cm over the 30-degree poses' tool centre (+11.4 cm, straight and turned), under the 45-degree one's (+15.7)
    api = Stand(across=-0.04, read_error=0.03, side=True, right_floor=floor)
    out = api.headset_hang_obs()
    assert out['view']['used'] and out['view']['pose'] == 2 and len(out['view']['tries']) == 3, out['view']
    assert out['view']['tries'][0]['residual_m'] > rs.HANG_VIEW_TOL_M
    assert all(p['across_from'] == 'side' for p in out['passes'] if 'across_from' in p) and out['status'] == 'on_stand' and api.hung, out
    assert out['right_home'] is True


def test_the_first_view_past_the_right_arms_reach_it_tries_the_turned_one():
    """Round 3 dev 6 std g1 (and ht8): the view over a stand on the robot's left was 2.5 cm past the right arm's reach, the head camera
    read alone, B off by +3 cm, and it fell. The pose turned toward the arm's base comes next, its tool centre 7.5 cm nearer in y."""
    aim = CRADLE + [0.0, -0.04 + 0.03, rs.HANG_FIRST_M]
    first = rs._view_pose(aim, *rs.HANG_VIEWS[0][:2])[0]
    turned = rs._view_pose(aim, rs.HANG_VIEWS[1][0], rs.HANG_VIEWS[1][1], rs.HANG_VIEWS[1][3])[0]
    assert float(first[1]) - float(turned[1]) >= 0.07, (first, turned)
    api = Stand(across=-0.04, read_error=0.03, side=True, right_reach_y=float(first[1]) - 0.025)
    out = api.headset_hang_obs()
    assert out['view']['used'] and out['view']['pose'] == 1 and len(out['view']['tries']) == 2, out['view']
    assert all(p['across_from'] == 'side' for p in out['passes'] if 'across_from' in p) and out['status'] == 'on_stand' and api.hung, out
    assert out['right_home'] is True


def test_a_first_move_held_up_by_the_stand_goes_higher_and_again(monkeypatch):
    """Round 3 dev 6 std g0 (out-ht9/ht10): the bridge 1.2 cm under the cradle top, 4.8 cm across; lifted 1.5 cm the move across was held
    up by the stand and every pass after stopped. Held up, the hand goes HANG_LIFT_RETRY_M higher and moves again, once."""
    monkeypatch.setattr(rs, "HAND_OVER_TABLE_M", 0.0)  # the fake's hand 10 cm under the bridge: low over its table at this hand-over

    def run():
        api = Stand(across=0.048, height=-0.012, side=True, post_clear=0.02, read_error=-0.063)  # the stand holds it under +2 cm
        return api, api.headset_hang_obs()
    api, out = run()
    moved = out['passes'][0]['moved']
    assert moved['retry_up_m'] == rs.HANG_LIFT_RETRY_M and moved['across'] and not moved['blocked'], out['passes'][0]
    assert api.hung and out['passes'][1]['stopped'] == 'band', out  # hung (its after-read carries the head's constant offset here)
    monkeypatch.setattr(rs, "HANG_LIFT_RETRY_M", 0.0)  # as round 3: held up, not hung
    api, old = run()
    assert old['passes'][0]['moved']['blocked'] and old['status'] != 'on_stand' and not api.hung, old
    free = Stand(across=0.02, side=True).headset_hang_obs()  # a move not held up: no retry
    assert 'retry_up_m' not in free['passes'][0]['moved'] and free['status'] == 'on_stand', free


class Propped(Stand):
    """Round 6 (failures H2/H10, round 5 rnd g0): the band turned on the saddle, a cup on the post holds it ``prop`` over where it rests,
    unless the hand is turned within 5 degrees of ``free_deg`` from where it took the headphones (None: never). Let go propped, it falls. The
    side view reads the band top (``band_z``) at the bridge, as on the random layouts' models."""

    def __init__(self, free_deg=20.0, prop=0.028, **kw):
        super().__init__(side=True, **kw)
        self.free_deg, self.prop = free_deg, prop
        self.h0 = self._heading()

    def _heading(self):
        y = rs._rot(self.eef['left']['quaternion_wxyz'])[:, 1]
        return math.degrees(math.atan2(float(y[1]), float(y[0])))

    def turned_deg(self):
        return (self._heading() - self.h0 + 180.0) % 360.0 - 180.0

    def _rest_z(self, bridge):
        z = super()._rest_z(bridge)
        free = self.free_deg is not None and abs(self.turned_deg() - self.free_deg) <= 5.0
        return z if z < 0 or free else z + self.prop

    def _read(self, label, cameras):
        out = super()._read(label, cameras)
        if label == 'headset_side' and out is not None:
            out['store']['band_z'] = round(float(self._bridge()[2]), 4)
        return out


# The fake's bridge sits 10 cm over the tool centre, so its wrist rests 10 cm under the post top (9.0 cm propped) where the real ones stop
# about at it (round 5: +1.2 cm propped, -1.5..-4.9 resting): the wrist rule is moved by the same 10 cm for the fake.
FAKE_WRIST_SHIFT_M = -0.095


@pytest.fixture
def fake_wrist(monkeypatch):
    monkeypatch.setattr(rs, 'HANG_PROPPED_HAND_M', FAKE_WRIST_SHIFT_M)


@pytest.mark.parametrize('free_deg', [20.0, -20.0])
def test_a_band_propped_up_on_the_post_is_turned_until_it_rests_lower_and_hung(free_deg, fake_wrist):
    api = Propped(across=-0.03, free_deg=free_deg)
    out = api.headset_hang_obs()
    kept = [t for t in out['twists'] if t.get('kept')]
    assert out['status'] == 'on_stand' and api.hung, out
    assert len(kept) == 1 and kept[0]['turn_deg'] == free_deg and kept[0]['side_band_m'] < rs.HANG_PROPPED_M, out['twists']
    assert [t['turn_deg'] for t in out['twists']] == list(rs.HANG_TWISTS_DEG[:rs.HANG_TWISTS_DEG.index(free_deg) + 1])


def test_propped_without_turns_it_is_let_go_held_up_and_falls_as_round_5(monkeypatch):
    monkeypatch.setattr(rs, 'HANG_PROPPED_M', 1.0)  # round 5's skill
    api = Propped(across=-0.03)
    out = api.headset_hang_obs()
    assert 'twists' not in out and api.hung is not None and not api.hung, out


def test_propped_whatever_the_turn_it_goes_back_as_it_was_and_is_let_go_there(fake_wrist):
    api = Propped(across=-0.03, free_deg=None)
    out = api.headset_hang_obs()
    assert [t['turn_deg'] for t in out['twists']] == list(rs.HANG_TWISTS_DEG) and not any(t.get('kept') for t in out['twists']), out
    assert abs(api.turned_deg()) <= 2.0 and api.hung is not None and not api.hung  # turned back, let go where it stopped: as before


def test_a_high_side_reading_with_the_wrist_gone_below_the_post_is_not_turned(monkeypatch):
    """Round 5 standard g0 (a success): the side read 5.1 cm (the A model reads high) but the wrist went 2.6 cm under the post top: let go
    unturned. Here the propped fake's wrist (9.0 cm under, in the fake's frame) is taken as gone below."""
    monkeypatch.setattr(rs, 'HANG_PROPPED_HAND_M', FAKE_WRIST_SHIFT_M + 0.01)
    api = Propped(across=-0.03)
    out = api.headset_hang_obs()
    assert 'twists' not in out and out['passes'][-1]['side_band_m'] >= rs.HANG_PROPPED_M, out


def test_a_band_resting_low_from_the_side_is_not_turned(fake_wrist):
    api = Propped(across=-0.03, prop=0.0)
    out = api.headset_hang_obs()
    assert out['status'] == 'on_stand' and api.hung and 'twists' not in out, out


def test_with_too_few_rows_left_the_propped_band_is_not_turned(fake_wrist):
    """A turn needs HANG_TWIST_ROWS left (its pass, then the release, the rise and the right hand home): short of them, let go as before."""
    api = Propped(across=-0.03, free_deg=-20.0)
    out = api.headset_hang_obs(budget=230)  # 168 rows unturned here, a turn about 60 more
    assert out['twists'] == [{'turn_deg': rs.HANG_TWISTS_DEG[0], 'skipped': 'rows kept for the release'}], out
    assert out['status'] != 'budget_exhausted' and api.hung is not None and not api.hung, out


class Leaning(Stand):
    """Round 9 (class H12): the headphones held by one end of the band, leaning; the head read says so by the band's top standing low over
    the left tool point (``hold_elev``). ``post_clear`` holds a band not lifted clear of the saddle."""

    def __init__(self, hold_elev, **kw):
        super().__init__(**kw)
        self.hold_elev = hold_elev

    def _read(self, label, cameras):
        out = super()._read(label, cameras)
        if label == 'headset_hang' and out is not None and self.hung is None and self.hold_elev is not None:
            out['store']['hold_elev_deg'] = self.hold_elev
        return out


def test_headphones_held_leaning_are_lifted_clear_turned_level_and_hung(monkeypatch):
    """Round 9: standard g0's hand-overs (the band's top 26.5-26.9 degrees over the left tool point): 5.5 cm up, turned by the difference
    to a level hold about the horizontal across the band, read again from the side, then across and down as before."""
    monkeypatch.setattr(rs, "HAND_OVER_TABLE_M", 0.0)
    kw = dict(across=-0.048, height=-0.006, side=True, post_clear=0.045)  # the stand holds a band under +4.5 cm: the old lifts do not clear it
    api = Leaning(26.7, **kw)
    start = np.asarray(api.eef['left']['quaternion_wxyz'], dtype=float)
    out = api.headset_hang_obs()
    level = out['level']
    assert level['turned'] and level['turn_deg'] == pytest.approx(rs.HANG_LEVEL_ELEV_DEG - 26.7, abs=0.05) and level['across_from'] == 'side', level
    turned = math.degrees(rs._angle(start, np.asarray(api.eef['left']['quaternion_wxyz'], dtype=float)))
    assert turned == pytest.approx(level['turn_deg'], abs=2.0), turned
    ax = rs._rot(start)[:, 0]
    assert level['axis'][2] == 0.0 and np.dot(level['axis'][:2], ax[:2]) < 0  # about the horizontal against the gripper's approach
    assert out['status'] == 'on_stand' and api.hung, out
    assert 'twists' not in out or not out['twists']
    old = Leaning(None, **kw)
    was = old.headset_hang_obs()
    assert 'level' not in was and not old.hung, was


def test_turned_level_and_stopped_over_the_cradle_it_is_let_go_at_the_first_pass_and_the_drop_onto_the_saddle_reads_on_the_stand(monkeypatch):
    """Round 9 (out-ht18, round 7's standard g0 hand-over): the hand stopped 7-9 cm over the cradle, the side reading within the tolerance:
    let go there; the band drops onto the saddle (33-42 px in the head view), which is on the stand, not a fall."""
    monkeypatch.setattr(rs, "HAND_OVER_TABLE_M", 0.0)
    api = Leaning(26.7, across=-0.048, height=-0.006, side=True, post_clear=0.045, floor=-0.03)  # the hand held up 3 cm over where it began
    out = api.headset_hang_obs()
    rests = [p for p in out['passes'] if p['read_at'] == 'rest']
    assert out['level']['turned'] and len(rests) == 1 and rests[0]['stopped'] == 'blocked' and out.get('let_go_held_up'), out
    assert api.hung and out['status'] == 'on_stand', out

    class Dropped(Leaning):  # the band's top 40 px lower in the head view once let go: it dropped onto the saddle from where the hand stopped
        def _read(self, label, cameras):
            got = super()._read(label, cameras)
            if label == 'headset_hang' and got is not None and self.hung:
                got['store']['top_px'] = [got['store']['top_px'][0] + 40, got['store']['top_px'][1]]
            return got
    api = Dropped(26.7, across=-0.048, height=-0.006, side=True, post_clear=0.045, floor=-0.03)
    out = api.headset_hang_obs()
    assert api.hung and out['status'] == 'on_stand' and rs.HANG_ON_PX < abs(out['after']['drop_px']) <= rs.HANG_ON_LEVEL_PX, out
    level = Dropped(52.0, across=-0.04, side=True)  # not turned: such a drop is not read as on the stand by the band alone, as before
    assert level.headset_hang_obs()['status'] != 'on_stand'


@pytest.mark.parametrize('elev', [36.3, 52.0, 58.8])
def test_a_hold_that_is_not_leaning_is_hung_as_before(elev):
    """Round 9: the other five cases' hand-overs read 36.3-58.8 degrees and hang without the turn: nothing changes for them."""
    api, same = Leaning(elev, across=-0.04, side=True), Stand(across=-0.04, side=True)
    out, ref = api.headset_hang_obs(), same.headset_hang_obs()
    assert out['level'] == {'hold_elev_deg': elev, 'lean_deg': round(rs.HANG_LEVEL_ELEV_DEG - elev, 1), 'turned': False}
    assert out['status'] == ref['status'] == 'on_stand' and out['rows'] == ref['rows']
    assert api.eef['left']['quaternion_wxyz'] == same.eef['left']['quaternion_wxyz']
