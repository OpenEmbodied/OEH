"""place_digit_obs on a kinematic table: arms that follow their commands, digits that follow fingers closed across their y axis (an x grip
slips on the lift, as the truth-located trial saw), pads that stay. api.locate answers as the arrange locate does (perception/arrange_locate.py)
from what a camera would see: a digit under a hand is not seen. Nothing here hands the skill the truth."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_arrange as ra
from oeh_policy import rescue_skills
from oeh_policy.rescue_skills import SkillMethods, geom

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
         'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.7072, 0.0, 0.0, -0.707]}}
PADS = [(-0.1275 + 0.085 * k, -0.0975) for k in range(4)]
HELD, EMPTY = 0.43, 0.0
FINGER_REACH_M, PAD_FLOOR_M = 0.045, 0.0043  # an open finger from the hand's centre; where a finger on a pad stops the hand over the grip height


def _fingers_deg(quat):
    """The fingers' line in the world for a tool pointing down: ra._tool's yaw."""
    for deg in np.arange(-180.0, 180.5, 0.5):
        if rescue_skills.angle_between(ra._tool(float(deg)), quat) < 0.01:
            return float(deg)
    return None


class Table(SkillMethods):
    def __init__(self, digits, rows=1200, x_grip_holds=True, face_up=None, slip_opening=EMPTY, drop_once_at=None, twist=None, seen_in_hand=False,
                 parked_hides=False, ghost_below_z=None, wrist_sees=True, pad_floor=False):
        self.digits = {v: {'xy': list(xy), 'yaw': yaw, 'z': ra.TABLE_Z + ra.HALF[v]} for v, (xy, yaw) in digits.items()}
        self.face_up = face_up or {}
        self.eef = {a: dict(START[a], gripper_opening=1.0) for a in START}
        self.held = {}  # arm -> (value, offset in the tool frame, yaw offset)
        self.x_grip_holds = x_grip_holds  # at mid-height both grips held (T2 18/18); False: an x grip slips on the lift, as at 1.7 cm in T1
        self.limits, self.rows, self.used_total = LIMITS, rows, 0
        self.asked, self.reads = None, []
        self.slip_opening = slip_opening  # what the opening reads after an x grip slips: 0, or a lagging command that still looks held
        self.drop_once_at = drop_once_at  # (x, y): a held digit falls there once, as a grip loosened in the carry
        self.twist = twist or {}  # value -> degrees the digit turns in the fingers as they close (7 on the debug points: 10-37)
        self.seen_in_hand = seen_in_hand  # the head camera reads a lifted digit in the fingers (else a digit under a hand is not seen)
        self.parked_hides = parked_hides  # a hand waiting high away from home hides the table within 15 cm of it (it is near the head camera)
        self.ghost_below_z = ghost_below_z  # a digit held with the tool centre below this is read where it lay (round 4 random g2, step 306)
        self.lay = {}  # value -> where it lay when the fingers closed on it
        self.wrist_sees = wrist_sees  # a hand's wrist camera reads the digit under it, its heading its own (round-5 wrist calibration)
        self.wrist_reads = []
        self.wrist_shift = (0.0, 0.0)  # where the wrist read puts it, off the truth
        self.pad_floor = pad_floor  # an open finger over a pad stops the hand PAD_FLOOR_M over the grip height (round 6 debug point b)

    def truth(self):
        raise AssertionError('the skill read the truth')

    _poses = truth

    def _tcp_of(self, arm):
        now = self.eef[arm]
        return np.asarray(geom.tool_center({'pos': now['position'], 'quat': now['quaternion_wxyz']}))

    def _call(self, method, params):
        if method == 'state':
            return {'eef': self.eef, 'initial_eef': START, 'home_eef': START, 'remaining_rows': self.rows - self.used_total}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked = params
                return {'delay_rows': 0}
            asked, self.asked = self.asked, None
            self.reads.append(asked['label'])
            return self._read(asked['label'], asked['near'], asked.get('cameras'))
        if method in ('skill_eef', 'skill_hold'):
            steps = params['steps']
            self.used_total += steps
            arm = params.get('arm')
            if method == 'skill_eef':
                assert math.dist(self.eef[arm]['position'], params['position']) <= 0.05 + 1e-6
                self.eef[arm]['position'] = list(params['position'])
                self.eef[arm]['quaternion_wxyz'] = list(params['quaternion_wxyz'])
                self._rest_on_pad(arm)
            for a in ([arm] if arm else list(self.eef)):
                self._gripper(a, params.get('gripper'))
            self._follow()
            return {'executed_rows': steps}
        raise AssertionError(method)

    def _rest_on_pad(self, arm):
        """An open hand whose finger is over a pad stops with the finger on it (the tool points down: link and tool centre move together)."""
        line = _fingers_deg(self.eef[arm]['quaternion_wxyz'])
        if not self.pad_floor or arm in self.held or line is None:
            return
        tcp = self._tcp_of(arm)
        u = np.array([math.cos(math.radians(line)), math.sin(math.radians(line))])
        floor = ra.TABLE_Z + ra.GRIP_ABOVE_M + PAD_FLOOR_M
        if tcp[2] < floor and any(math.dist(tcp[:2] + side * FINGER_REACH_M * u, p) < 0.04 for side in (1, -1) for p in PADS):
            self.eef[arm]['position'][2] += floor - float(tcp[2])

    def _gripper(self, arm, gripper):
        if gripper == 'closed' and arm not in self.held:
            tcp = self._tcp_of(arm)
            for v, d in self.digits.items():
                if math.dist(tcp[:2], d['xy']) < 0.01 and abs(tcp[2] - (d['z'] - ra.HALF[v] + ra.GRIP_ABOVE_M)) < 0.006:
                    line = _fingers_deg(self.eef[arm]['quaternion_wxyz'])
                    across_y = line is not None and abs(math.cos(math.radians(line - d['yaw']))) < 0.3
                    if across_y or self.x_grip_holds:
                        self.held[arm] = (v, tcp - np.array([*d['xy'], d['z']]), d['yaw'] + self.twist.get(v, 0.0) - (line or 0.0))
                        self.lay[v] = list(d['xy'])
                        self.eef[arm]['gripper_opening'] = HELD
                        return
                    self.eef[arm]['gripper_opening'] = 0.12  # an x grip closes on the waist, then slips on the lift
                    self.held[arm] = ('slip', None, None)
                    return
            self.eef[arm]['gripper_opening'] = EMPTY
        elif gripper == 'open':
            self.held.pop(arm, None)
            self.eef[arm]['gripper_opening'] = 1.0

    def _follow(self):
        for arm, (v, offset, dyaw) in list(self.held.items()):
            if v == 'slip':
                if self._tcp_of(arm)[2] > ra.TABLE_Z + 0.03:
                    self.eef[arm]['gripper_opening'] = self.slip_opening
                continue
            tcp = self._tcp_of(arm)
            d = self.digits[v]
            if self.drop_once_at is not None and math.dist(tcp[:2], self.drop_once_at) < 0.03:
                d.update(xy=[float(tcp[0]), float(tcp[1])], z=ra.TABLE_Z + ra.HALF[v])
                self.held[arm] = ('slip', None, None)
                self.eef[arm]['gripper_opening'] = EMPTY
                self.drop_once_at = None
                continue
            d['xy'] = [float(tcp[0] - offset[0]), float(tcp[1] - offset[1])]
            d['yaw'] = ra._wrap(_fingers_deg(self.eef[arm]['quaternion_wxyz']) + dyaw)
            on_pad = any(math.dist(d['xy'], p) < 0.04 for p in PADS)
            d['z'] = max(float(tcp[2] - offset[2]), ra.TABLE_Z + ra.HALF[v] + (ra.PAD_TOP_M if on_pad else 0.0))

    def _hidden(self, xy):
        if self.parked_hides and any(math.dist(self._tcp_of(a)[:2], xy) < 0.15 and math.dist(self.eef[a]['position'], START[a]['position']) > 0.04
                                     for a in self.eef):
            return True
        return any(math.dist(self._tcp_of(a)[:2], xy) < 0.05 and self._tcp_of(a)[2] < ra.TABLE_Z + 0.25 for a in self.eef)

    def _digit(self, v, up_only=False):
        d = self.digits[v]
        return {'pos': [*d['xy'], d['z']], 'yaw': [{'deg': d['yaw'], 'score': 0.8}, {'deg': ra._wrap(d['yaw'] + 180.0), 'score': 0.3}],
                'confidence': 0.9, 'views': 1, 'note': 'clear', 'value': v, 'face_up': True if up_only else self.face_up.get(v, True), 'face_ambiguous': v in (0, 1, 8)}

    def _read(self, label, near, cameras=None):
        parts = label.split()
        if cameras and cameras[0].endswith('_wrist'):
            arm, v = cameras[0].split('_')[1], int(parts[1])
            self.wrist_reads.append((arm, v))
            d = self.digits.get(v)
            if d is None or not self.wrist_sees or math.dist(self._tcp_of(arm)[:2], d['xy']) > 0.05:
                return None
            read = Table._digit(self, v, up_only=len(parts) > 2)  # the wrist reads its own half: a test's head-read override stays the head's
            return {**read, 'pos': [read['pos'][0] + self.wrist_shift[0], read['pos'][1] + self.wrist_shift[1], read['pos'][2]]}
        if parts[0] == 'pads':
            return {'items': [{'pos': [x, y, ra.TABLE_Z], 'yaw': [], 'confidence': 0.9} for x, y in PADS], 'confidence': 0.9, 'views': 1}
        if parts[0] == 'pad':
            x, y = PADS[int(parts[1])]
            return {'pos': [x, y, ra.TABLE_Z], 'yaw': [], 'confidence': 0.9, 'views': 1, 'note': 'clear'}
        if parts[0] == 'digits':
            return {'items': [self._digit(v) for v, d in self.digits.items() if not self._hidden(d['xy'])], 'confidence': 0.9, 'views': 1}
        v = int(parts[1])
        if v not in self.digits:
            return None
        d = self.digits[v]
        lifted = d['z'] > ra.TABLE_Z + ra.HALF[v] + 0.02
        holder = next((a for a, h in self.held.items() if h[0] == v), None)
        if (self.ghost_below_z is not None and holder is not None and self._tcp_of(holder)[2] < self.ghost_below_z
                and near is not None and math.dist(near[:2], self.lay[v]) <= 0.04):
            return {**self._digit(v, up_only=len(parts) > 2), 'pos': [*self.lay[v], ra.TABLE_Z + ra.HALF[v]]}
        if self.seen_in_hand and lifted and (near is None or math.dist(near[:2], d['xy']) <= ra.CHECK_SHIFT_M + 0.02):
            return self._digit(v, up_only=len(parts) > 2)
        if self._hidden(d['xy']) or (near is not None and math.dist(near[:2], d['xy']) > 0.04):
            return None
        return self._digit(v, up_only=len(parts) > 2)


def test_a_digit_goes_onto_its_pad_levelled_and_the_arm_home():
    world = Table({7: ((0.25, -0.18), 25.0)})
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18])
    assert out['status'] == 'placed', out
    d = world.digits[7]
    assert math.dist(d['xy'], PADS[3]) < 0.012 and abs(d['yaw']) < 5.0
    assert out['arms'] == ['right'] and out['turn'] == 90.0 and out['after']['looks_placed']  # across y: across x the pads meet its slanted stroke
    assert math.dist(world.eef['right']['position'], START['right']['position']) <= ra.HOME_TOL_M + 0.005
    assert world.eef['right']['gripper_opening'] == 1.0 and out['rows'] == world.used_total


def test_far_side_goes_by_the_middle_with_both_arms():
    world = Table({9: ((-0.40, -0.15), -30.0)})
    out = ra.place_digit_obs(world, 9, 3, near=[-0.40, -0.15])
    assert out['status'] == 'placed', out
    assert out['arms'] == ['left', 'right']
    assert math.dist(world.digits[9]['xy'], PADS[3]) < 0.012 and abs(world.digits[9]['yaw']) < 5.0


def test_the_first_arm_of_a_handover_waits_beside_the_middle_and_both_go_home_at_the_end():
    world = Table({9: ((-0.40, -0.15), -30.0)})
    out = ra.place_digit_obs(world, 9, 3, near=[-0.40, -0.15])
    assert out['status'] == 'placed', out
    second = next(i for i, e in enumerate(out['log']) if e.get('pick') == 9 and e.get('arm') == 'right')
    assert any(e.get('park') == 'left' for e in out['log'][:second])
    assert not any(e.get('home') == 'left' for e in out['log'][:second])
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005


def test_a_digit_on_its_pad_but_turned_is_set_level_and_one_already_level_is_left_alone():
    world = Table({4: (PADS[1], 70.0), 9: (PADS[0], 8.0)})  # round 1: OpenWAM set 4 on the right pad turned past 45 degrees
    out = ra.place_digit_obs(world, 4, 1, near=list(PADS[1]))
    assert out['status'] == 'placed' and not out['before']['looks_placed'], out
    assert math.dist(world.digits[4]['xy'], PADS[1]) < 0.012 and abs(world.digits[4]['yaw']) < 5.0
    used = world.used_total
    out = ra.place_digit_obs(world, 9, 0, near=list(PADS[0]))
    assert out['status'] == 'already_placed' and out['before']['looks_placed'], out
    assert world.digits[9]['xy'] == list(PADS[0]) and world.used_total - used == out['rows'] < 80  # settling, the wrist's look and the way home


def test_without_near_it_asks_for_one_and_reads_and_moves_nothing():
    """Round 3's observation-only pass: by value alone the head camera read the 8 as 7 (and the 9 as 5): the outline does not tell them apart."""
    world = Table({7: ((0.25, -0.18), 0.0), 8: (PADS[0], 0.0)})
    out = ra.place_digit_obs(world, 7, 1)
    assert out['status'] == 'need_near' and out['rows'] == 0 and world.used_total == 0 and world.reads == []
    assert world.digits[8]['xy'] == list(PADS[0]) and world.digits[7]['xy'] == [0.25, -0.18]


def test_a_near_several_cm_off_finds_the_digit_among_the_shapes_read_nearby():
    world = Table({6: ((0.14, -0.22), 0.0), 5: ((0.30, -0.085), 0.0)})
    out = ra.place_digit_obs(world, 6, 2, near=[0.15, -0.27])  # 5 cm off, as the model's near in round 1 random g0
    assert out['status'] == 'placed', out
    assert any(e.get('read') == 'digits' and e['shapes_within'] >= 1 for e in out['log'])
    assert math.dist(world.digits[6]['xy'], PADS[2]) < 0.012 and world.digits[5]['xy'] == [0.30, -0.085]


@pytest.mark.parametrize('value', [2, 8])
def test_2_and_8_are_gripped_across_their_ends_first(value):
    world = Table({value: ((0.25, -0.18), 10.0)})
    out = ra.place_digit_obs(world, value, 3, near=[0.25, -0.18])
    assert out['status'] == 'placed', out
    assert [e['turn'] for e in out['log'] if 'pick' in e] == [90.0]


@pytest.mark.parametrize('slip_opening', [EMPTY, 0.12])
def test_an_x_grip_that_slips_is_not_called_held_whatever_the_opening_reads(slip_opening):
    world = Table({2: ((0.10, -0.20), 0.0)}, x_grip_holds=False, slip_opening=slip_opening)
    ra_turns = ra.GRIP_TURNS
    try:
        ra.GRIP_TURNS = (0.0,)  # only the grip across the waist
        out = ra.place_digit_obs(world, 2, 1, near=[0.10, -0.20])
    finally:
        ra.GRIP_TURNS = ra_turns
    assert out['status'] == 'grip_miss', out
    picks = [e for e in out['log'] if 'pick' in e]
    assert picks and picks[-1]['stayed'] is True  # the head camera still reads it where it lay
    assert world.digits[2]['xy'] == [0.10, -0.20]


def test_a_digit_dropped_in_the_carry_is_found_and_carried_again():
    world = Table({6: ((0.30, -0.20), 0.0)}, drop_once_at=(0.17, -0.15))
    out = ra.place_digit_obs(world, 6, 2, near=[0.30, -0.20])
    assert out['status'] == 'placed', out
    assert out['tries'] == 2 and any(e.get('slipped') for e in out['log'] if 'carry' in e)
    assert math.dist(world.digits[6]['xy'], PADS[2]) < 0.012


class WeakWristTable(Table):
    """The wrist reads the digit with low confidence (11-05 rerun, random g0 row 428: 0.37, weak outline fit) until the hand is centred on it."""

    def __init__(self, *args, weak_beyond_m=0.0, head_shift=(0.0, 0.0), **kwargs):
        super().__init__(*args, **kwargs)
        self.weak_beyond_m, self.head_shift = weak_beyond_m, head_shift

    def _digit(self, v, up_only=False):  # the head's reading only: the wrist's goes by Table._digit
        read = super()._digit(v, up_only)
        return {**read, 'pos': [read['pos'][0] + self.head_shift[0], read['pos'][1] + self.head_shift[1], read['pos'][2]]}

    def _read(self, label, near, cameras=None):
        read = super()._read(label, near, cameras)
        if read is not None and cameras and cameras[0].endswith('_wrist'):
            arm = cameras[0].split('_')[1]
            if math.dist(self._tcp_of(arm)[:2], self.digits[int(label.split()[1])]['xy']) >= self.weak_beyond_m:
                return {**read, 'confidence': 0.37, 'note': 'weak outline fit 0.66'}
        return read


def test_a_face_the_wrist_reads_only_weakly_is_reported_not_acted_on_and_the_half_turn_is_taken_near_level():
    world = WeakWristTable({5: ((0.10, -0.20), 10.0)}, face_up={5: False})  # read strongly face down, it stops before the grip (test below)
    flipped = world._digit
    world._digit = lambda v, up_only=False: {**flipped(v, up_only), 'yaw': [{'deg': ra._wrap(world.digits[v]['yaw'] + 180.0), 'score': 0.8},
                                                                          {'deg': world.digits[v]['yaw'], 'score': 0.7}]}
    out = ra.place_digit_obs(world, 5, 1, near=[0.10, -0.20])
    assert out['status'] == 'placed' and out['after']['face_up'] is False
    assert abs(world.digits[5]['yaw']) < 5.0 and out['before']['yaw_deg'] == 10.0
    assert any(label == 'digit 5 up' for label in world.reads) and 'digit 5' in world.reads


def test_parked_between_digits_places_both_in_fewer_rows_than_home_each_time():
    digits = {7: ((0.25, -0.18), 25.0), 4: ((0.12, -0.20), -10.0)}
    rows = {}
    for home in (True, False):
        world = Table(digits)
        first = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18], home=home)
        second = ra.place_digit_obs(world, 4, 2, near=[0.12, -0.20], home=home)
        assert first['status'] == second['status'] == 'placed', (first, second)
        assert math.dist(world.digits[7]['xy'], PADS[3]) < 0.012 and math.dist(world.digits[4]['xy'], PADS[2]) < 0.012
        rows[home] = world.used_total
        parked = math.dist(world.eef['right']['position'], START['right']['position']) > ra.HOME_TOL_M + 0.005
        assert parked == (not home) and world.eef['right']['gripper_opening'] == 1.0
    assert rows[False] < rows[True] - 40, rows  # the way home and back out, twice


@pytest.mark.parametrize('twist', [30.0, -25.0])
def test_a_digit_turned_in_the_fingers_is_levelled_by_the_in_hand_reading(twist):
    world = Table({7: ((0.25, -0.18), 20.0)}, twist={7: twist}, seen_in_hand=True)
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18])
    carry = next(e for e in out['log'] if 'carry' in e)
    assert out['status'] == 'placed' and out['tries'] == 1 and carry['levelled_by'] == 'in_hand', out
    assert abs(world.digits[7]['yaw']) < 3.0, world.digits[7]


def test_a_small_turn_in_the_fingers_keeps_the_reading_before_the_grip():
    world = Table({7: ((0.25, -0.18), 20.0)}, twist={7: 8.0}, seen_in_hand=True)
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18])
    carry = next(e for e in out['log'] if 'carry' in e)
    assert out['status'] == 'placed' and carry['levelled_by'] == 'before_grip', out
    assert abs(world.digits[7]['yaw'] - 8.0) < 3.0, world.digits[7]


def test_the_fingers_close_where_the_pads_meet_the_outline_and_the_origin_lands_on_the_pad():
    world = Table({1: ((0.25, -0.18), 0.0)})
    out = ra.place_digit_obs(world, 1, 3, near=[0.25, -0.18])
    pick = next(e for e in out['log'] if 'pick' in e)
    cx, cy = ra.GRIPS[1][pick['turn']][1]
    assert math.dist(pick['grip_xy'], (0.25 + cx, -0.18 + cy)) < 1e-3, pick
    assert out['status'] == 'placed' and math.dist(world.digits[1]['xy'], PADS[3]) < 1e-3, (world.digits[1], out)


def test_a_digit_whose_outline_the_pads_barely_touch_across_x_is_gripped_across_y_first():
    # 7 across x: the 18 mm pads at its area centre meet only the slanted stroke (debug and verify points: turned 28 degrees median in the fingers)
    assert ra.GRIPS[7][0.0][0] < ra.CONTACT_MIN_MM <= ra.GRIPS[7][90.0][0]
    assert [v for v in range(10) if ra._turns(v)[0] == 90.0] == [1, 2, 3, 5, 7, 8]
    assert ra._turns(9) == (0.0, 90.0) and ra.GRIPS[9][0.0][0] >= ra.CONTACT_MIN_MM


def test_home_after_parked_calls_sends_both_arms_back():
    world = Table({7: ((0.25, -0.18), 25.0), 9: ((-0.25, -0.18), -15.0)})
    assert ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18], home=False)['status'] == 'placed'
    assert ra.place_digit_obs(world, 9, 0, near=[-0.25, -0.18], home=True)['status'] == 'placed'
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005, arm


def test_a_reading_with_every_hand_still_since_the_last_one_runs_no_rows():
    world = Table({9: (PADS[0], 8.0)})
    ra.place_digit_obs(world, 9, 0, near=list(PADS[0]))
    out = ra.place_digit_obs(world, 9, 0, near=list(PADS[0]))
    assert out['status'] == 'already_placed' and out['rows'] == 0, out


def test_not_seen_and_out_of_rows_are_values():
    world = Table({4: ((0.10, -0.20), 0.0)})
    assert ra.place_digit_obs(world, 4, 1, near=[-0.3, -0.1])['status'] == 'not_located'
    short = Table({4: ((0.10, -0.20), 0.0)}, rows=40)
    out = ra.place_digit_obs(short, 4, 1, near=[0.10, -0.20])
    assert out['status'] == 'budget_exhausted' and short._skill_budget is None


@pytest.mark.parametrize('rows', [130, 200])  # in the pick; after the carry (a whole place takes 149 here, with 60 held back for going home)
def test_rows_running_out_mid_carry_still_send_both_arms_home(rows):
    world = Table({9: ((0.25, -0.18), 25.0)}, rows=rows)
    out = ra.place_digit_obs(world, 9, 3, near=[0.25, -0.18])
    assert out['status'] == 'budget_exhausted' and 'home_error' not in out, out
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005
    assert world.used_total <= rows and out['rows'] == world.used_total


def test_the_api_names_it_only_when_the_block_lists_it():
    cfg = {'review': {'rescue_skills': {'enabled': True, 'primitives': ['locate', 'place_digit_obs']}, 'takeover_program': {'observed_only': True}}}
    assert 'api.place_digit_obs(value, pad' in rescue_skills.tool_text(cfg)
    cfg['review']['rescue_skills']['primitives'] = ['locate']
    assert 'place_digit_obs' not in rescue_skills.tool_text(cfg)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({'enabled': True, 'primitives': ['place_digit_obs']},
                                             {'rescue_cell': True, 'sim_truth': {'scene': True}, 'guard': {'hold_grip': True, 'even_eef': True}})


def test_observed_only_runs_place_digit_obs_without_sim_truth_only_with_the_perception_locate():
    """L3A carries no review.sim_truth (user 2026-11-02: no round executes with truth read): place_digit_obs reads only api.locate and the arms."""
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    spec = {'enabled': True, 'primitives': ['locate', 'place_digit_obs'], 'model_cells': True,
            'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    rescue_skills.validate_rescue_skills(spec, review)
    with pytest.raises(ValueError, match='sim_truth'):
        rescue_skills.validate_rescue_skills({**spec, 'locate': {'provider': 'dev_stub', 'noise_seed': 3}}, review)


def test_a_parked_hand_that_hides_the_digit_is_sent_home_and_the_digit_read_again():
    """Round 3's observation-only pass: a hand parked beside a pad, near the head camera, hid the digit just set there (random g2) and one
    still to carry (random g1)."""
    world = Table({7: ((0.25, -0.18), 0.0), 4: ((0.30, -0.06), 0.0)}, parked_hides=True)
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18], home=False)
    assert out['status'] == 'placed' and any('cleared' in e for e in out['log']), out
    out = ra.place_digit_obs(world, 4, 2, near=[0.30, -0.06], home=False)
    assert out['status'] == 'placed', out
    assert math.dist(world.digits[7]['xy'], PADS[3]) < 0.012 and math.dist(world.digits[4]['xy'], PADS[2]) < 0.012


def test_only_the_parked_hand_nearer_the_place_goes_home_when_a_read_finds_nothing():
    world = Table({4: ((0.30, -0.06), 0.0)}, parked_hides=True)
    world.eef['left']['position'] = [-0.2995, -0.25, 0.9215]  # parked away from the digit
    world.eef['right']['position'] = [0.30, 0.05, 0.9215]  # its tool centre 15 cm ahead, over the digit: hides it
    out = ra.place_digit_obs(world, 4, 2, near=[0.30, -0.06], home=False)
    assert out['status'] == 'placed', out
    first_pick = next(i for i, e in enumerate(out['log']) if 'pick' in e)
    assert [e['cleared'] for e in out['log'][:first_pick] if 'cleared' in e] == [['right']]
    assert not any(e.get('home') == 'left' for e in out['log'][:first_pick])


def test_the_fit_heading_is_kept_when_it_lies_square_to_level():
    """Round 4 standard g2: the 5 lay at -89 and was read [-93, 87]; the half turn nearer 0 (87) set it down at -176."""
    read = lambda deg: {'yaw': [{'deg': deg, 'score': 0.65}, {'deg': ra._wrap(deg + 180.0), 'score': 0.5}]}
    assert ra._yaw(read(-93.0)) == -93.0 and ra._yaw(read(100.0)) == 100.0
    assert ra._yaw(read(-154.0)) == 26.0 and ra._yaw(read(170.0)) == -10.0 and ra._yaw(read(40.0)) == 40.0
    assert ra._yaw(read(-174.0), expect=-89.0) == -174.0  # square to what is expected: the fit's own


def test_a_digit_lying_square_is_levelled_not_turned_upside_down():
    world = Table({5: ((0.10, -0.20), -95.0)})  # read past square, as the -93 was
    out = ra.place_digit_obs(world, 5, 1, near=[0.10, -0.20])
    assert out['status'] == 'placed', out
    assert math.dist(world.digits[5]['xy'], PADS[1]) < 0.012 and abs(world.digits[5]['yaw']) < 5.0


def test_a_held_digit_read_where_it_lay_is_read_again_higher_and_carried_not_let_go():
    """Round 4 random g2: the 5 lifted 5 cm and 6 cm aside, the opening 0.66, was read 0.8 cm from where it lay; the hand let go."""
    world = Table({5: ((0.10, -0.20), 0.0)}, ghost_below_z=ra.TABLE_Z + ra.HALF[5] + ra.GRIP_ABOVE_M + ra.CLEAR_M + 0.03)
    out = ra.place_digit_obs(world, 5, 1, near=[0.10, -0.20])
    assert out['status'] == 'placed', out
    pick = next(e for e in out['log'] if 'pick' in e)
    assert pick['rechecked'] == {'stayed': False, 'opening': HELD} and pick['stayed'] is False
    assert math.dist(world.digits[5]['xy'], PADS[1]) < 0.012


def test_a_digit_read_turned_35_degrees_on_its_pad_is_left_alone():
    """The check allows 45 degrees; reads of level digits ran over 30 in 7 of 68 (rounds 3-4): not carried again under 40."""
    world = Table({6: (PADS[2], 35.0)})
    out = ra.place_digit_obs(world, 6, 2, near=list(PADS[2]))
    assert out['status'] == 'already_placed', out


@pytest.mark.parametrize('wrist', [True, False])
def test_a_digit_turned_over_is_read_by_the_wrist_camera_and_set_level(wrist):
    """Round 5 standard g0 step 779: OpenWAM left the 2 at -165; the head's two halves were [-165, 15] and the one nearer 0 was taken, so it
    was set down at 173 (debug point b, 0/5). Over it, the wrist camera reads its own half (calibration 66/66)."""
    world = Table({2: ((0.04, -0.12), -165.0)}, wrist_sees=wrist)
    out = ra.place_digit_obs(world, 2, 2, near=[0.04, -0.12])
    assert out['status'] == 'placed', out
    turn = abs(ra._wrap(world.digits[2]['yaw']))
    assert (turn < 5.0) if wrist else (turn > 170.0)
    read = next(e for e in out['log'] if 'wrist_read' in e)
    assert read['arm'] == 'right' and ('yaw' in read) == wrist
    if wrist:  # turned 120 on the first carry (the wrist's limit), the rest on the second
        assert [e['turned_deg'] for e in out['log'] if 'carry' in e] == [120.0, 45.0] and out['tries'] == 2


class WrongHalfWristTable(Table):
    """The wrist fits the digit only weakly and its fit takes the other half (round 5 no-row-limit random g2: a 1 at -37.6, head [-37.5, 142.5],
    the wrist 142.5 at confidence 0.002; it was set down at -158)."""

    def __init__(self, *args, confidence=0.002, **kwargs):
        super().__init__(*args, **kwargs)
        self.confidence = confidence

    def _read(self, label, near, cameras=None):
        read = super()._read(label, near, cameras)
        if read is not None and cameras and cameras[0].endswith('_wrist'):
            deg = read['yaw'][0]['deg']
            return {**read, 'confidence': self.confidence, 'note': 'weak outline fit 0.55',
                    'yaw': [{'deg': ra._wrap(deg + 180.0), 'score': 0.55}, {'deg': deg, 'score': 0.0}]}
        return read


def test_a_weak_wrist_read_keeps_its_heading_but_takes_the_half_turn_nearer_the_head():
    world = WrongHalfWristTable({1: ((0.18, -0.22), -37.6)})
    out = ra.place_digit_obs(world, 1, 3, near=[0.18, -0.22])
    assert out['status'] == 'placed' and abs(ra._wrap(world.digits[1]['yaw'])) < 5.0, out
    read = next(e for e in out['log'] if 'wrist_read' in e)
    assert abs(read['yaw'] + 37.6) < 1.0 and abs(read['weak_kept_half_turn_of'] - 142.4) < 1.0, read
    clear = WrongHalfWristTable({1: ((0.18, -0.22), -37.6)}, confidence=ra.WRIST_YAW_CONF)  # a clear read is the wrist's own, as calibrated
    assert abs(next(e for e in ra.place_digit_obs(clear, 1, 3, near=[0.18, -0.22])['log'] if 'wrist_read' in e)['yaw'] - 142.4) < 1.0


class HeadTurnedOnPadTable(Table):
    """The head reads a digit on a pad 52 degrees off, weakly (round 5 no-row-limit random g2: the 5 set down at 1.9 read -52, fit 0.62;
    185 head reads on pads, 18 over 40, all of digits truly within 6)."""

    def _digit(self, v, up_only=False):
        read = super()._digit(v, up_only)
        if any(math.dist(self.digits[v]['xy'], p) < 0.012 for p in PADS):
            deg = ra._wrap(self.digits[v]['yaw'] - 52.0)
            return {**read, 'confidence': 0.236, 'note': 'weak outline fit 0.62',
                    'yaw': [{'deg': deg, 'score': 0.62}, {'deg': ra._wrap(deg + 180.0), 'score': 0.3}]}
        return read


@pytest.mark.parametrize('wrist', [True, False])
def test_a_level_digit_the_head_reads_turned_on_its_pad_is_left_alone_with_no_arm_sent(wrist):
    """A wrist look first (f719668c3) read nothing 4 times in 5 and once turned the left arm over on its way home from the middle pad."""
    world = HeadTurnedOnPadTable({5: ((-0.30, -0.12), 14.0)}, wrist_sees=wrist)
    out = ra.place_digit_obs(world, 5, 1, near=[-0.30, -0.12])
    assert out['status'] == 'placed' and out['tries'] == 1, out
    assert len([e for e in out['log'] if 'carry' in e]) == 1 and abs(ra._wrap(world.digits[5]['yaw'])) < 5.0, out
    assert abs(out['after']['turn_deg'] - 52.0) < 6.0 and out['after']['head_turn_not_trusted'], out
    carry = max(i for i, e in enumerate(out['log']) if 'carry' in e)
    assert not any('wrist_read' in e for e in out['log'][carry:]), out


def test_a_grasp_stopped_by_a_finger_on_a_pad_closes_there_and_sets_down_as_high():
    """Round 6 debug point b: the 2 lay 2-3 cm in front of its pad, and the y grip's finger toward the pad stopped the hand 4.3 mm over the
    grip height in 10 of 10 trials; the skill went up and tried across x, which let the 2 turn in the fingers."""
    world = Table({2: ((0.04, -0.12), -165.0)}, pad_floor=True)
    out = ra.place_digit_obs(world, 2, 2, near=[0.04, -0.12])
    assert out['status'] == 'placed', out
    picks = [e for e in out['log'] if 'pick' in e]
    assert picks[0]['turn'] == 90.0 and picks[0]['down']['blocked'] and picks[0]['closed_high_m'] == pytest.approx(PAD_FLOOR_M, abs=5e-4)
    carry = next(e for e in out['log'] if 'carry' in e)
    assert carry['down']['reached']  # set down with the hand as high over the pad as it closed over the table
    d = world.digits[2]
    assert math.dist(d['xy'], PADS[2]) < 0.012 and abs(ra._wrap(d['yaw'])) < 5.0


def test_a_grasp_stopped_well_over_its_height_is_not_closed():
    world = Table({2: ((0.04, -0.12), -165.0)}, pad_floor=True)
    ra_floor = ra.SHALLOW_BLOCK_M
    try:
        ra.SHALLOW_BLOCK_M = 0.003  # a stop higher than this: up again, the next grip
        out = ra.place_digit_obs(world, 2, 2, near=[0.04, -0.12])
    finally:
        ra.SHALLOW_BLOCK_M = ra_floor
    picks = [e for e in out['log'] if 'pick' in e]
    assert picks[0]['down']['blocked'] and 'closed_high_m' not in picks[0] and picks[1]['turn'] == 0.0


@pytest.mark.parametrize('value', [0, 8])
def test_0_and_8_are_not_read_by_the_wrist_camera(value):
    world = Table({value: ((0.10, -0.20), 20.0)})
    out = ra.place_digit_obs(world, value, 1, near=[0.10, -0.20])
    assert out['status'] == 'placed', out
    assert world.wrist_reads == [] and not any('wrist_read' in e for e in out['log'])


def test_a_wrist_read_far_from_the_head_read_keeps_the_head_place():
    world = Table({7: ((0.25, -0.18), 25.0)})
    world.wrist_shift = (0.03, 0.0)
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18])
    assert out['status'] == 'placed', out
    read = next(e for e in out['log'] if 'wrist_read' in e)
    assert read['off_m'] > ra.WRIST_NEAR_M
    pick = next(e for e in out['log'] if 'pick' in e)
    assert math.dist(pick['grip_xy'], ra._centre(7, (0.25, -0.18), 25.0, pick['turn'])) < 0.003


def test_a_digit_on_its_pad_turned_half_round_is_caught_by_the_wrist_and_set_level():
    """WallX stage 1 (standard g2, random g1): a 4, a 2 and a 9 set on pads turned about 180 degrees. The head's two halves are [178, -2]
    and the one nearer 0 reads level, so the digit looked placed; over it, the wrist camera reads its own half (calibration 66/66)."""
    world = Table({2: (PADS[1], 178.0)})
    out = ra.place_digit_obs(world, 2, 1, near=list(PADS[1]))
    assert not out['before']['looks_placed'] and abs(out['before']['wrist_turn_deg'] - 178.0) < 1.0, out
    assert out['status'] == 'placed' and out['tries'] == 2 and out['rows'] < ra.SKILL_ROWS - ra.HOME_RESERVE_ROWS, out
    assert math.dist(world.digits[2]['xy'], PADS[1]) < 0.012 and abs(ra._wrap(world.digits[2]['yaw'])) < 45.0


@pytest.mark.parametrize('wrist', [True, False])
def test_a_level_digit_on_its_pad_is_left_alone_after_the_wrist_agrees_or_cannot_read(wrist):
    world = Table({9: (PADS[0], 8.0)}, wrist_sees=wrist)
    out = ra.place_digit_obs(world, 9, 0, near=list(PADS[0]))
    assert out['status'] == 'already_placed', out
    assert world.digits[9]['xy'] == list(PADS[0])
    assert (abs(out['before']['wrist_turn_deg'] - 8.0) < 1.0) if wrist else out['before']['wrist_turn_deg'] is None
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005, arm


@pytest.mark.parametrize('value', [0, 8])
def test_0_and_8_on_their_pads_are_not_checked_by_the_wrist(value):
    world = Table({value: (PADS[2], 178.0)})
    out = ra.place_digit_obs(world, value, 2, near=list(PADS[2]))
    assert out['status'] == 'already_placed' and world.wrist_reads == [], out


def test_a_digit_on_the_wrong_pad_is_set_aside_on_free_table_with_one_arm():
    """WallX stage 1 standard g1: the 3 on mat 1 where the 4 belongs. Set aside, the pad is free for the 4."""
    world = Table({3: (PADS[1], 5.0), 4: (PADS[2], -3.0), 7: ((0.20, -0.22), 10.0)})
    out = ra.set_aside_digit_obs(world, 3, near=list(PADS[1]))
    assert out['status'] == 'set_aside', out
    xy = world.digits[3]['xy']
    assert min(math.dist(xy, p) for p in PADS) >= ra.ASIDE_PAD_M - 0.012
    assert all(math.dist(xy, world.digits[v]['xy']) >= ra.ASIDE_DIGIT_M - 0.012 for v in (4, 7))
    assert len(out['arms']) == 1 and math.dist(xy, out['spot']) < 0.02
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005, arm


def test_a_swap_by_setting_one_aside_puts_both_on_their_pads():
    world = Table({3: (PADS[1], 5.0), 4: (PADS[2], -3.0)}, rows=3000)
    assert ra.set_aside_digit_obs(world, 3, near=list(PADS[1]))['status'] == 'set_aside'
    assert ra.place_digit_obs(world, 4, 1, near=list(PADS[2]))['status'] == 'placed'
    assert ra.place_digit_obs(world, 3, 2, near=list(world.digits[3]['xy']))['status'] == 'placed'
    assert math.dist(world.digits[4]['xy'], PADS[1]) < 0.012 and math.dist(world.digits[3]['xy'], PADS[2]) < 0.012


def test_set_aside_without_near_or_free_table_moves_nothing():
    world = Table({3: (PADS[1], 5.0)})
    assert ra.set_aside_digit_obs(world, 3)['status'] == 'need_near' and world.used_total == 0
    crowded = {3: (PADS[1], 5.0), **{v: (xy, 0.0) for v, xy in zip((1, 2, 4, 5, 6, 7, 9), [(x, y) for x in (-0.25, -0.05, 0.15) for y in (-0.20, -0.26)])}}
    world = Table(crowded)
    out = ra.set_aside_digit_obs(world, 3, near=list(PADS[1]), spots=[(-0.05, -0.20)])
    assert out['status'] == 'no_free_spot' and world.digits[3]['xy'] == list(PADS[1]), out


class NoWristTable(Table):
    """review.rescue_skills.arrange_wrist_check false: the cell's state says so."""

    def _state(self):
        return {**super()._state(), 'arrange_wrist_check': False}


def test_without_the_wrist_check_a_digit_on_its_pad_read_level_is_left_alone_and_no_wrist_look():
    """WallX stage 2 (card manager 11-04): place_digit_obs goes online without the wrist half-turn check until that is prechecked on a WallX state."""
    world = NoWristTable({2: (PADS[1], 178.0)})
    out = ra.place_digit_obs(world, 2, 1, near=list(PADS[1]))
    assert out['status'] == 'already_placed' and 'wrist_turn_deg' not in out['before'], out
    assert not any('wrist_read' in e for e in out['log']) and world.digits[2]['xy'] == list(PADS[1])


def test_without_the_wrist_check_a_digit_on_the_table_is_still_carried_onto_its_empty_pad():
    world = NoWristTable({7: ((0.25, -0.18), 25.0)})
    out = ra.place_digit_obs(world, 7, 3, near=[0.25, -0.18])
    assert out['status'] == 'placed', out
    assert math.dist(world.digits[7]['xy'], PADS[3]) < 0.012 and abs(ra._wrap(world.digits[7]['yaw'])) < 45.0


def test_the_wrist_check_switch_is_a_boolean_and_drops_the_wrist_sentence_from_the_tool_text():
    from oeh_policy import rescue_skills as rs
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True},
              'takeover_program': {'observed_only': True}}
    block = {'enabled': True, 'primitives': ['locate', 'place_digit_obs'], 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert 'arrange_wrist_check' not in rs.validate_rescue_skills(block, review)
    assert rs.validate_rescue_skills({**block, 'arrange_wrist_check': False}, review)['arrange_wrist_check'] is False
    with pytest.raises(ValueError):
        rs.validate_rescue_skills({**block, 'arrange_wrist_check': 'no'}, review)
    on = rs.tool_text({'review': {**review, 'rescue_skills': block}})
    off = rs.tool_text({'review': {**review, 'rescue_skills': {**block, 'arrange_wrist_check': False}}})
    assert rs.PLACE_DIGIT_WRIST_TEXT in on and rs.PLACE_DIGIT_WRIST_TEXT not in off and rs.PLACE_DIGIT_NO_WRIST_TEXT in off


class FlipTable(Table):
    """Records every hand target; closed fingers always read something held (the kinematic table does not model a digit stood on its end)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.targets = []

    def _call(self, method, params):
        if method == 'skill_eef':
            tcp = geom.tool_center({'pos': params['position'], 'quat': params['quaternion_wxyz']})
            self.targets.append((params['arm'], [float(v) for v in tcp], list(params['quaternion_wxyz']), params.get('gripper'),
                                 list(params['position'])))
        return super()._call(method, params)

    def _gripper(self, arm, gripper):
        if gripper in ('closed', 'open'):
            self.eef[arm]['gripper_opening'] = HELD if gripper == 'closed' else 1.0


def _approach(quat):
    v = geom.rot(quat) @ np.asarray(rescue_skills.TCP_OFFSET)
    return v / np.linalg.norm(v)


def test_a_face_down_digit_is_stood_on_its_end_with_the_hand_reaching_out_and_its_top_pushed_toward_the_base():
    pad = PADS[1]
    api = FlipTable({2: ((pad[0] + 0.002, pad[1]), 170.0)}, face_up={2: False})
    out = ra.flip_digit_obs(api, 2, near=pad)
    assert out['status'] == 'still_face_down', out  # the table does not turn it over: the motion is what is checked
    stood = [t for t in api.targets if abs(_approach(t[2])[2]) < 0.2]
    assert stood, 'never stood up'
    arm = stood[0][0]
    base = np.asarray(ra.FLIP_BASES[arm])
    d = _approach(stood[-1][2])  # the turn's own end (the primitives before it turn part of the way)
    assert abs(d[2]) < 0.02  # a quarter turn: the hand level
    assert float(d[:2] @ (np.asarray(pad) - base)) > 0.0  # the hand reaches away from its base
    for *_, link in stood:
        assert link[2] > ra.TABLE_Z + 0.025  # the wrist level with the tool centre, 3 cm or more over the table
    pushes = [t for t in api.targets if t[3] == 'closed' and abs(_approach(t[2])[2] + 1.0) < 0.05 and t[1][2] < ra.TABLE_Z + 0.08]
    assert len(pushes) >= 2
    assert out['log'][1]['turn'] == 0.0  # the 2 stands on its longer side: the fingers across x
    moved = np.asarray(pushes[-1][1][:2]) - np.asarray(pushes[0][1][:2])
    inward = (base - np.asarray(pad)) / np.linalg.norm(base - np.asarray(pad))
    assert float(moved @ inward) > 0.04  # the top is pushed toward the base, the way it falls on over
    for a in START:
        assert math.dist(api.eef[a]['position'], START[a]['position']) < 0.03


def test_flip_without_near_or_on_a_face_up_digit_moves_nothing():
    pad = PADS[2]
    api = FlipTable({5: (pad, 0.0)})
    assert ra.flip_digit_obs(api, 5)['status'] == 'need_near'
    assert ra.flip_digit_obs(api, 5, near=pad)['status'] == 'face_up_already'
    assert api.targets == []


def test_flip_v2_turns_what_the_program_calls_it_on_parks_beside_and_looks_first_where_the_digit_should_have_fallen():
    """Round 5 precheck: the head camera read a face-down 2 as face up twice and the flip did nothing; 2 flipped digits were never seen again."""
    pad = PADS[2]
    api = FlipTable({5: (pad, 0.0)})  # the camera reads it face up; the program judged it face down
    out = ra.flip_digit_obs(api, 5, near=pad, stand_deg=100.0, check=False, home=False)
    assert out['status'] != 'face_up_already' and api.targets, out
    parks = [e for e in out['log'] if 'park' in e]
    assert parks and not [e for e in out['log'] if 'home' in e], out['log']
    reads = [e for e in out['log'] if e.get('read') == 'digit 5']
    after = reads[1:]  # the first is the look before the grip
    assert after and after[0]['near'] != [round(pad[0], 4), round(pad[1], 4)], after  # the landing spot first, then where it lay
    assert 0.008 < math.dist(after[0]['near'], pad) < 0.06, after[0]


def test_drop_mode_lets_go_high_turned_past_a_quarter_and_pushes_nothing():
    pad = PADS[1]
    api = FlipTable({6: ((pad[0], pad[1] - 0.05), 30.0)}, face_up={6: False})
    out = ra.flip_digit_obs(api, 6, near=(pad[0], pad[1] - 0.05), mode='drop', stand_deg=120.0)
    assert out['status'] == 'still_face_down', out
    let_go = max((t for t in api.targets if t[3] == 'open' and _approach(t[2])[2] > 0.3), key=lambda t: t[1][2])
    assert let_go[1][2] > ra.TABLE_Z + ra.FLIP_DROP_M - 0.01
    assert not [t for t in api.targets if t[3] == 'closed' and abs(_approach(t[2])[2] + 1.0) < 0.05 and t[1][2] < ra.TABLE_Z + 0.06
                and t is not api.targets[0]][3:]


class HeadSaysUpTable(Table):
    """The head camera reads every digit face up (rounds 3-4: three digits WallX had turned over); the wrist camera reads the true face."""

    def _digit(self, v, up_only=False):
        return {**super()._digit(v, up_only), 'face_up': True}


def test_the_wrist_tells_a_face_down_digit_the_head_reads_face_up_and_the_hand_is_parked_beside():
    world = HeadSaysUpTable({2: ((0.12, -0.10), 30.0), 8: (PADS[0], 0.0)}, face_up={2: False})
    out = ra.read_face_obs(world, 2, near=[0.12, -0.10])
    assert out['status'] == 'face_down' and out['head']['face_up'] is True and out['wrist']['face_up'] is False, out
    assert world.wrist_reads and out['rows'] <= ra.FACE_ROWS and any('park' in e for e in out['log']), out
    assert ra.read_face_obs(world, 8, near=PADS[0])['status'] == 'face_unknown'  # no face check for 8
    assert ra.read_face_obs(Table({2: ((0.12, -0.10), 0.0)}, wrist_sees=False), 2, near=[0.12, -0.10])['status'] == 'not_seen_by_wrist'
    assert ra.read_face_obs(world, 2)['status'] == 'need_near'
    from oeh_policy import rescue_skills as rs
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': {'observed_only': True}}
    block = {'enabled': True, 'primitives': ['locate', 'place_digit_obs', 'read_face_obs'], 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert 'api.read_face_obs(value, near=None)' in rs.tool_text({'review': {**review, 'rescue_skills': block}})
    with pytest.raises(ValueError):
        rs.validate_rescue_skills({'enabled': True, 'primitives': ['read_face_obs'], 'model_cells': True}, review)


def test_the_face_read_sends_home_a_hand_that_hides_the_digit_from_the_head_first():
    """Wrist face probe, random g0 row 428: WallX left an arm over the table, the head read nothing and the hand never went to look."""
    world = Table({2: ((0.30, -0.06), 0.0)}, parked_hides=True, face_up={2: False})
    world.eef['right']['position'] = [0.30, 0.05, 0.9215]  # its tool centre 15 cm ahead, over the digit: hides it
    out = ra.read_face_obs(world, 2, near=[0.30, -0.06])
    assert out['status'] == 'face_down' and [e['cleared'] for e in out['log'] if 'cleared' in e] == [['right']], out
    assert out['rows'] <= ra.FACE_ROWS, out


def test_a_weak_wrist_face_read_is_looked_at_again_centred_and_never_turns_into_a_flip_while_still_weak():
    near = [0.12, -0.10]
    world = WeakWristTable({2: ((0.12, -0.10), 30.0)}, face_up={2: False}, weak_beyond_m=0.0)  # weak wherever the hand is
    out = ra.read_face_obs(world, 2, near=near)
    assert out['status'] == 'face_unknown' and len(world.wrist_reads) == 2 and any('wrist_weak' in e for e in out['log']), out
    # the head read 1.5 cm off: the first look is weak, the second, centred on where the wrist put it, is clear
    world = WeakWristTable({2: ((0.12, -0.10), 30.0)}, face_up={2: False}, weak_beyond_m=0.01, head_shift=(0.015, 0.0))
    out = ra.read_face_obs(world, 2, near=near)
    assert out['status'] == 'face_down' and len(world.wrist_reads) == 2 and out['wrist']['confidence'] == 0.9, out
    assert out['rows'] <= ra.FACE_ROWS, out


def test_place_stops_before_the_grip_on_a_digit_the_wrist_reads_face_down_and_carries_it_once_flipped():
    """Rounds 3-4: WallX turned three digits face down; the head read them face up and place_digit_obs set them on their pads face down."""
    world = HeadSaysUpTable({2: ((0.12, -0.10), 30.0)}, face_up={2: False})
    out = ra.place_digit_obs(world, 2, 2, near=[0.12, -0.10], home=False)
    assert out['status'] == 'face_down' and not world.held and any('park' in e for e in out['log']), out
    assert math.dist(world.digits[2]['xy'], (0.12, -0.10)) < 1e-6 and out['rows'] < 80, out
    world.face_up[2] = True  # turned over by flip_digit_obs
    out = ra.place_digit_obs(world, 2, 2, near=[0.12, -0.10])
    assert out['status'] == 'placed' and math.dist(world.digits[2]['xy'], PADS[2]) < 0.012, out
    on_pad = HeadSaysUpTable({3: (PADS[2], 0.0)}, face_up={3: False})  # set on its pad face down (round 4 random g0 row 751)
    assert ra.place_digit_obs(on_pad, 3, 2, near=PADS[2])['status'] == 'face_down'
    weak = WeakWristTable({2: ((0.12, -0.10), 30.0)}, face_up={2: False})  # a weak face read is carried as before, never stopped on
    assert ra.place_digit_obs(weak, 2, 2, near=[0.12, -0.10])['status'] == 'placed'
    one = HeadSaysUpTable({1: ((0.12, -0.10), 30.0)}, face_up={1: False})  # 1 has no face check
    assert ra.place_digit_obs(one, 1, 2, near=[0.12, -0.10])['status'] == 'placed'


class WristDownHomeTable(Table):
    """review.rescue_skills.arrange_home_wrist false: the cell's state says so."""

    def _state(self):
        return {**super()._state(), 'arrange_home_wrist': False}


def test_home_with_the_wrist_kept_down_reaches_the_start_position_in_fewer_rows_and_keeps_the_tool_pointing_down():
    """The task does not check the arms' pose; with the wrist kept down the home spends no rows turning it."""
    usual, kept = Table({7: ((0.25, -0.18), 25.0)}), WristDownHomeTable({7: ((0.25, -0.18), 25.0)})
    for world in (usual, kept):  # a slow wrist (the crawl of random g2 round 4, under 1 degree a row) so that the turn shows in the rows
        world.limits = {**LIMITS, 'row_max_rotation_rad': 0.015, 'correction_max_rotation_rad': 0.06}
    a, b = (ra.place_digit_obs(w, 7, 3, near=[0.25, -0.18], budget=2000) for w in (usual, kept))
    assert a['status'] == b['status'] == 'placed', (a, b)
    assert math.dist(kept.digits[7]['xy'], PADS[3]) < 0.012
    tcp_home = geom.tool_center({'pos': START['right']['position'], 'quat': START['right']['quaternion_wxyz']})
    assert math.dist(kept._tcp_of('right'), tcp_home) <= ra.HOME_TOL_M + 0.005
    assert rescue_skills.angle_between(kept.eef['right']['quaternion_wxyz'], START['right']['quaternion_wxyz']) > 0.5  # not turned back
    assert any(e.get('wrist') == 'kept' for e in b['log'] if 'home' in e)
    assert b['rows'] < a['rows'] - 100, (a['rows'], b['rows'])


def test_the_home_wrist_switch_is_a_boolean_and_changes_only_the_home_sentence():
    from oeh_policy import rescue_skills as rs
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': {'observed_only': True}}
    block = {'enabled': True, 'primitives': ['locate', 'place_digit_obs'], 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert 'arrange_home_wrist' not in rs.validate_rescue_skills(block, review)
    assert rs.validate_rescue_skills({**block, 'arrange_home_wrist': False}, review)['arrange_home_wrist'] is False
    with pytest.raises(ValueError):
        rs.validate_rescue_skills({**block, 'arrange_home_wrist': 0}, review)
    on = rs.tool_text({'review': {**review, 'rescue_skills': block}})
    off = rs.tool_text({'review': {**review, 'rescue_skills': {**block, 'arrange_home_wrist': False}}})
    assert rs.PLACE_DIGIT_HOME_TEXT in on and rs.PLACE_DIGIT_HOME_KEPT_TEXT not in on and rs.PLACE_DIGIT_HOME_KEPT_TEXT in off
    assert off.replace(rs.PLACE_DIGIT_HOME_KEPT_TEXT, rs.PLACE_DIGIT_HOME_TEXT) == on


def test_the_place_rows_setting_gives_the_carrying_calls_their_rows_in_the_text_the_cell_limit_and_the_default_budget():
    """review.rescue_skills.arrange_place_rows: a program's place_digit_obs and set_aside_digit_obs get the rows the scripted
    precheck gave them (700, ae539c27e) instead of CELL_ROWS; absent, nothing changes."""
    from oeh_policy import rescue_skills as rs
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': {'observed_only': True}}
    block = {'enabled': True, 'primitives': ['locate', 'place_digit_obs', 'set_aside_digit_obs', 'flip_digit_obs'], 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert 'arrange_place_rows' not in rs.validate_rescue_skills(block, review)
    assert rs.validate_rescue_skills({**block, 'arrange_place_rows': 700}, review)['arrange_place_rows'] == 700
    for bad in (399, 701, 700.0, True, '700'):
        with pytest.raises(ValueError):
            rs.validate_rescue_skills({**block, 'arrange_place_rows': bad}, review)
    on = rs.tool_text({'review': {**review, 'rescue_skills': block}})
    wide = rs.tool_text({'review': {**review, 'rescue_skills': {**block, 'arrange_place_rows': 700}}})
    assert on.count('Up to 700 rows') == 0 and wide.count('Up to 700 rows') == 2  # the two carrying skills; flip keeps 400
    assert wide.replace('Up to 700 rows', 'Up to 400 rows') == on
    wide_review = {**review, 'takeover_program': {'observed_only': True, 'max_cell_rows': 3000}}
    assert rs.cell_row_limit({'review': {**wide_review, 'rescue_skills': block}}, 400) == (ra.CELL_ROWS, 3000)
    assert rs.cell_row_limit({'review': {**wide_review, 'rescue_skills': {**block, 'arrange_place_rows': 700}}}, 400) == (700, 3000)

    class Calls(SkillMethods):
        def __init__(self, state):
            self.state, self.seen = state, []

        def _state(self):
            return self.state

    for state, rows in (({}, ra.CELL_ROWS), ({'arrange_place_rows': 700}, 700)):
        api = Calls(state)
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(ra, 'place_digit_obs', lambda a, v, p, near=None, budget=None, home=True: budget)
            mp.setattr(ra, 'set_aside_digit_obs', lambda a, v, near=None, budget=None, home=True: budget)
            assert api.place_digit_obs(3, 1) == api.set_aside_digit_obs(3) == rows
            assert api.place_digit_obs(3, 1, budget=120) == 120


def test_flip_is_offered_to_programs_as_variant_b_and_needs_locate():
    from oeh_policy import rescue_skills as rs
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': {'observed_only': True}}
    block = {'enabled': True, 'primitives': ['locate', 'place_digit_obs', 'flip_digit_obs'], 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert rs.validate_rescue_skills(block, review)['primitives'][-1] == 'flip_digit_obs'
    with pytest.raises(ValueError):
        rs.validate_rescue_skills({'enabled': True, 'primitives': ['flip_digit_obs'], 'model_cells': True}, review)
    assert 'api.flip_digit_obs(value, near=None, home=False)' in rs.tool_text({'review': {**review, 'rescue_skills': block}})
    world = FlipTable({2: ((0.12, -0.10), 0.0)}, face_up={2: False})
    out = world.flip_digit_obs(2, near=[0.12, -0.10])
    assert out['skill'] == 'flip_digit_obs' and out['params']['stand_deg'] == 100.0 and out['params']['push'] is True, out
    assert out['params']['check'] is False and any('park' in e for e in out['log']), out['log']



class TwinTable(Table):
    """Look-alike values: ``fits[(camera, asked, true)]`` is the IoU of the asked value's outline on a digit of another true value (head or wrist)."""

    def __init__(self, digits, fits, **kw):
        super().__init__(digits, **kw)
        self.fits = fits

    def _read(self, label, near, cameras=None):
        parts = label.split()
        if parts[0] != 'digit' or len(parts) < 2 or int(parts[1]) in self.digits:
            return super()._read(label, near, cameras)
        cam = 'wrist' if cameras and cameras[0].endswith('_wrist') else 'head'
        for true, d in self.digits.items():
            score = self.fits.get((cam, int(parts[1]), true))
            if score is not None and near is not None and math.dist(near[:2], d['xy']) <= 0.04:
                if cam == 'wrist' and math.dist(self._tcp_of(cameras[0].split('_')[1])[:2], d['xy']) > 0.05:
                    return None
                return {**self._digit(true, up_only=True), 'value': int(parts[1]), 'yaw': [{'deg': d['yaw'], 'score': score}]}
        return None


def test_a_1_read_as_7_is_seen_as_1_by_the_wrist_and_the_reads_are_ranked_from_there():
    """GPT read random g2's 1 as 7 in four fresh reads of four: the 7's outline fits nothing in the head image, the wrist sees the 1."""
    world = TwinTable({1: ((0.18, -0.22), 5.0), 5: ((-0.30, -0.13), 0.0)}, {('head', 7, 1): None, ('wrist', 7, 1): 0.55})
    out = ra.check_values_obs(world, {7: [0.184, -0.227], 5: [-0.30, -0.13]})
    assert out['status'] == 'checked', out
    assert out['values'][7]['status'] == 'seen' and out['values'][7]['seen_value'] == 1 and out['values'][5]['status'] == 'not_checked'
    assert out['reads'] == {1: [0.184, -0.227], 5: [-0.30, -0.13]} and out['pending'] == []
    assert out['rows'] == world.used_total > 0 and world.digits[1]['xy'] == [0.18, -0.22]
    assert all(abs(world.eef[a]['position'][0]) >= ra.CLEAR_X_M - ra.HOME_TOL_M for a in START)  # both hands end out of the head camera's view


def test_a_6_read_right_is_confirmed_by_the_head_image_alone_and_a_7_by_the_wrist():
    """11-05 calibration: at true 7s the head image fitted the 1 0.05 better, so a 7 is never settled there; the wrist fitted the 7 0.056 better or more."""
    world = TwinTable({7: ((0.25, -0.18), 25.0), 6: ((-0.25, -0.18), 0.0)},
                      {('head', 1, 7): 0.85, ('wrist', 1, 7): 0.8 - ra.WRIST_MARGIN - 0.01, ('head', 9, 6): 0.8 + ra.HEAD_MARGIN - 0.02})
    out = ra.check_values_obs(world, {7: [0.25, -0.18], 6: [-0.25, -0.18]})
    assert out['values'][7]['status'] == 'confirmed' and out['values'][6]['status'] == 'confirmed', out
    assert out['values'][7]['head'] == {7: 0.8, 1: 0.85} and 'wrist' in out['values'][7] and 'wrist' not in out['values'][6]
    assert out['reads'] == {7: [0.25, -0.18], 6: [-0.25, -0.18]} and out['rows'] == world.used_total > 0 and not world.held


def test_a_7_the_wrist_cannot_settle_stays_pending_as_read():
    world = TwinTable({7: ((0.25, -0.18), 25.0)}, {('head', 1, 7): 0.7, ('wrist', 1, 7): 0.8 - ra.WRIST_MARGIN + 0.02})
    out = ra.check_values_obs(world, {7: [0.25, -0.18]})
    assert out['values'][7]['status'] == 'pending' and out['pending'] == [7] and out['reads'] == {7: [0.25, -0.18]}, out


def test_a_9_its_look_alike_fits_clearly_better_in_the_head_image_is_pending_without_a_wrist_look():
    world = TwinTable({9: ((0.25, -0.18), 175.0)}, {('head', 6, 9): 0.8 + ra.HEAD_MARGIN + 0.01})
    out = ra.check_values_obs(world, {9: [0.25, -0.18]})
    assert out['values'][9]['status'] == 'pending' and 'wrist' not in out['values'][9] and not world.wrist_reads, out


def test_a_6_that_fits_nothing_stays_pending_for_the_caller_with_no_wrist_look():
    world = TwinTable({9: ((0.25, -0.18), 175.0)}, {('head', 6, 9): None})
    out = ra.check_values_obs(world, {6: [0.25, -0.18]})
    assert out['values'][6]['status'] == 'pending' and 'wrist' not in out['values'][6] and out['pending'] == [6], out
    assert not world.wrist_reads


def test_a_call_with_no_episode_row_limit_gets_700_rows_while_a_model_cell_keeps_400_so_its_range_stays_valid():
    assert ra.SKILL_ROWS - ra.HOME_RESERVE_ROWS > 399  # round 5: two handover calls ran out at 398 and 399 of 400
    for name in ('place_digit_obs', 'set_aside_digit_obs', 'flip_digit_obs'):  # cell_row_limit's lowest is the largest of these
        assert rescue_skills.SKILL_ROWS[name] == ra.CELL_ROWS <= rescue_skills.MAX_CELL_ROWS


class UnreadTable(TwinTable):
    """The wrist reads any value when asked for 'digit' (no value): the digit's own value best, ``runner`` next."""

    def __init__(self, digits, fits, runner=7, **kw):
        super().__init__(digits, fits, **kw)
        self.runner, self.any_reads = runner, []

    def _read(self, label, near, cameras=None):
        if label == 'digit' and cameras and cameras[0].endswith('_wrist'):
            arm = cameras[0].split('_')[1]
            self.any_reads.append(arm)
            for v, d in self.digits.items():
                if near is not None and math.dist(near[:2], d['xy']) <= 0.04 and math.dist(self._tcp_of(arm)[:2], d['xy']) <= 0.05:
                    return {**self._digit(v), 'values': [{'value': v, 'face_up': True, 'score': 0.8}, {'value': self.runner, 'face_up': True, 'score': 0.78}]}
            return None
        return super()._read(label, near, cameras)


def test_fewer_values_read_than_pads_finds_the_unread_digit_with_the_wrist_and_adds_it():
    """Round 6 dev standard g2 l20: the row-0 read gave a second 7 for the 1, three values for four pads; the 1 was never placed."""
    digits = {7: ((0.054, -0.23), 0.0), 1: ((0.16, -0.24), 0.0), 2: ((-0.28, -0.085), 0.0), 6: ((-0.08, -0.205), 0.0)}
    world = UnreadTable(digits, {('head', 1, 7): 0.79, ('wrist', 1, 7): 0.76})
    out = ra.check_values_obs(world, {7: [0.054, -0.23], 2: [-0.28, -0.085], 6: [-0.08, -0.205]})
    assert out['status'] == 'checked' and out['count'] == {'pads': 4, 'values': 3}, out
    assert out['values'][1]['status'] == 'found' and out['reads'][1] == [0.16, -0.24] and sorted(out['reads']) == [1, 2, 6, 7]
    assert world.any_reads == ['right'] and out['rows'] == world.used_total > 0 and not world.held
    assert all(abs(world.eef[a]['position'][0]) >= ra.CLEAR_X_M - ra.HOME_TOL_M for a in START)  # both hands end out of the head camera's view


def test_as_many_values_read_as_pads_looks_for_nothing_more():
    digits = {v: ((x, -0.2), 0.0) for v, x in zip((9, 5, 3, 2), (-0.3, -0.1, 0.1, 0.3))}
    world = UnreadTable(digits, {})
    out = ra.check_values_obs(world, {v: [d[0][0], d[0][1]] for v, d in digits.items()})
    assert out['count'] == {'pads': 4, 'values': 4} and not world.any_reads and not any('unread' in e for e in out['log']), out


def test_clear_view_moves_each_hand_straight_out_in_x_keeping_its_height_and_heading_and_once_out_moves_nothing():
    world = Table({5: ((0.1, -0.2), 0.0)})
    out = ra.clear_view_obs(world)
    assert out['status'] == 'cleared' and out['rows'] == world.used_total > 0, out
    for a in START:
        side = 1.0 if a == 'right' else -1.0
        now = world.eef[a]
        assert abs(now['position'][0] - side * ra.CLEAR_X_M) <= ra.HOME_TOL_M
        assert math.dist(now['position'][1:], START[a]['position'][1:]) < 0.01
        assert rescue_skills.angle_between(now['quaternion_wxyz'], START[a]['quaternion_wxyz']) < 0.03
        assert now['gripper_opening'] == 1.0
    used = world.used_total
    again = ra.clear_view_obs(world)
    assert again['status'] == 'cleared' and world.used_total - used <= 2 * ra.SETTLE_HOLDS * 2, again


def test_from_the_clear_spot_the_hands_shadow_seen_by_the_head_camera_falls_outside_every_digit_seen():
    """The head camera (pose_geometry.head_view) sees a hand point P over the table where its ray through P meets the table. From the clear
    spot every point of the hand, its wrist to the tool centre, 4 cm either side across and 7 cm under to 4 cm over, lands beyond |x| = 0.42
    (the digits of 21 layouts lay within |x| <= 0.40, 4 cm each across)."""
    pytest.importorskip("cv2")
    from oeh_policy.perception import pose_geometry as pg
    cam = np.asarray(pg.head_view().pos, dtype=float)
    world = Table({5: ((0.1, -0.2), 0.0)})
    ra.clear_view_obs(world)
    for a in START:
        link = np.asarray(world.eef[a]['position'], dtype=float)
        tcp = world._tcp_of(a)
        for f in np.linspace(0.0, 1.0, 6):
            p0 = link + f * (tcp - link)
            for dx in (-0.04, 0.0, 0.04):
                for dz in (-0.07, 0.0, 0.04):
                    p = p0 + np.array([dx, 0.0, dz])
                    q = cam + (p - cam) * (cam[2] - ra.TABLE_Z) / (cam[2] - p[2])
                    assert abs(q[0]) > 0.42, (a, p, q)


# ------------------------------------------------------------------------------------------------ arrange_all_obs and the held digit (round 8)

class HandoverTable(Table):
    """A start as the robot policy leaves it: the state carries each gripper's command, a hand may hold a digit in the air. A digit let go
    stays where it is let go (the test reads how high that was)."""

    def __init__(self, digits, held=None, blind_until_others_placed=None, knock_when_released=None, values_read=(), **kwargs):
        super().__init__(digits, **kwargs)
        self.released, self.blind, self.knock = [], blind_until_others_placed, knock_when_released
        self.values_read = None if values_read is None else dict(values_read)  # {true value: the value the model read}; None: the read fails
        for arm in self.eef:
            self.eef[arm]['gripper_command'] = 1.0
        for arm, (value, tcp) in (held or {}).items():
            quat = ra._tool(0.0)
            self.eef[arm].update(position=list(ra._geom().link_for_tcp(list(tcp), quat)), quaternion_wxyz=list(quat), gripper_command=0.3, gripper_opening=0.3)
            offset = np.array([0.0, 0.0, ra.GRIP_ABOVE_M - ra.HALF[value]])
            self.digits[value].update(xy=[tcp[0], tcp[1]], z=float(tcp[2] - offset[2]))
            self.held[arm] = (value, offset, self.digits[value]['yaw'])

    def _gripper(self, arm, gripper):
        if gripper == 'open' and arm in self.held and self.held[arm][0] != 'slip':
            value = self.held[arm][0]
            self.released.append((value, round(self.digits[value]['z'] - ra.TABLE_Z - ra.HALF[value], 4)))
            self.digits[value]['z'] = ra.TABLE_Z + ra.HALF[value]
            if self.knock and self.knock[0] == value and any(math.dist(self.digits[value]['xy'], p) < 0.02 for p in PADS):
                other, shift = self.knock[1], self.knock[2]
                self.digits[other]['xy'] = [self.digits[other]['xy'][0] + shift[0], self.digits[other]['xy'][1] + shift[1]]
                self.knock = None
        super()._gripper(arm, gripper)
        if gripper in ('open', 'closed'):
            self.eef[arm]['gripper_command'] = 1.0 if gripper == 'open' else 0.0

    def _read(self, label, near, cameras=None):
        parts = label.split()
        if label == 'digit values':  # the service's model read of the lettered head image: every digit a hand does not hide
            if self.values_read is None:
                return {'items': [], 'confidence': 0.0, 'views': 1, 'note': 'no login answered'}
            seen = [(self.values_read.get(v, v), d) for v, d in sorted(self.digits.items()) if not self._hidden(d['xy'])]
            return {'items': [{'value': v, 'pos': [*d['xy'], ra.TABLE_Z], 'confidence': 1.0, 'views': 1} for v, d in seen], 'confidence': 1.0, 'views': 1,
                    'note': f'{len(seen)} of {len(seen)} lettered shapes read as digits'}
        if self.blind is not None and parts[0] == 'digit' and len(parts) > 1 and int(parts[1]) == self.blind:
            others = [v for v in self.digits if v != self.blind]
            if any(min(math.dist(self.digits[v]['xy'], p) for p in PADS) > 0.02 for v in others):
                return None
        return super()._read(label, near, cameras)


def _on_pads(world, order):
    return all(math.dist(world.digits[v]['xy'], PADS[k]) < 0.012 and abs(world.digits[v]['yaw']) < 5.0 for k, v in enumerate(order))


def test_a_hand_that_holds_a_digit_is_lowered_to_the_table_before_it_opens_and_an_open_hand_is_left_alone():
    """Round 7 dev random g1: the program opened the left hand 16 cm up and the 8 fell. clear_view_obs (and every carry) now sets it down first."""
    held_at = (-0.12, -0.20, ra.TABLE_Z + 0.16)  # over bare table
    world = HandoverTable({8: ((0.0, 0.0), 20.0), 9: ((-0.26, -0.17), 10.0)}, held={'left': (8, held_at)}, rows=3000)
    out = ra.clear_view_obs(world)
    assert out['status'] == 'cleared', out
    assert world.released == [(8, pytest.approx(0.0, abs=0.004))], world.released  # let go on the table, not in the air
    assert math.dist(world.digits[8]['xy'], held_at[:2]) < 0.005 and abs(world.digits[8]['yaw'] - 20.0) < 1.0  # where the hand was, its heading kept
    assert [e['set_down'] for e in out['log'] if 'set_down' in e] == ['left']
    assert all(world.eef[a]['gripper_opening'] == 1.0 for a in world.eef)
    rows = world.used_total
    again = ra.clear_view_obs(world)
    assert again['status'] == 'cleared' and not [e for e in again['log'] if 'set_down' in e] and world.used_total - rows <= 6


def test_arrange_all_places_every_digit_largest_first_from_an_untouched_table_and_ends_with_the_arms_home():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}
    world = HandoverTable(digits, rows=3000)
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    assert out['status'] == 'arranged' and out['order'] == [9, 5, 4, 2] and out['left'] == [], out
    assert _on_pads(world, [9, 5, 4, 2])
    assert [s['value'] for s in out['steps'] if s['skill'] == 'place_digit_obs'] == [9, 5, 4, 2] and world.released and all(h <= 0.012 for _, h in world.released)
    assert all(out['off_m'][v] is not None and out['off_m'][v] <= ra.OFF_PAD_M for v in digits)
    for arm in ('left', 'right'):
        assert math.dist(world.eef[arm]['position'], START[arm]['position']) <= ra.HOME_TOL_M + 0.005 and world.eef[arm]['gripper_opening'] == 1.0
    assert out['rows'] == world.used_total and out['remaining_rows'] == 3000 - world.used_total


def test_arrange_all_from_a_hand_over_sets_the_held_digit_down_clears_the_pad_it_lies_on_and_places_all():
    """The round-7 state: the robot policy holds the 8 over the first pad, where the 9 belongs."""
    digits = {9: ((-0.26, -0.17), 12.0), 8: ((0.0, 0.0), 30.0), 7: ((0.29, -0.09), 22.0), 1: ((-0.24, -0.20), -9.0)}
    held_at = (PADS[0][0], PADS[0][1], ra.TABLE_Z + 0.16)
    world = HandoverTable(digits, held={'left': (8, held_at)}, rows=3000)
    reads = {9: [-0.26, -0.17], 8: [held_at[0], held_at[1]], 7: [0.29, -0.09], 1: [-0.24, -0.20]}
    out = ra.arrange_all_obs(world, reads)
    assert out['status'] == 'arranged' and out['order'] == [9, 8, 7, 1], out
    assert world.released[0][0] == 8 and world.released[0][1] <= 0.012  # on the pad's top at most, never from the carry height
    assert all(h <= 0.012 for _, h in world.released)
    assert out['steps'][0]['set_down'] == ['left'] and any(s['skill'] == 'set_aside_digit_obs' and s['value'] == 8 for s in out['steps'])
    assert _on_pads(world, [9, 8, 7, 1])


def test_arrange_all_with_fewer_values_than_pads_carries_nothing_and_says_so():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0)}
    world = HandoverTable(digits, rows=3000)
    before = {v: list(d['xy']) for v, d in world.digits.items()}
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    assert out['status'] == 'values_short' and out['count'] == {'pads': 4, 'values': 3}, out
    assert {v: d['xy'] for v, d in world.digits.items()} == before and not world.released
    assert ra.arrange_all_obs(world, {})['status'] == 'need_reads' and ra.arrange_all_obs(world, {12: [0.0, -0.2]})['status'] == 'need_reads'


def test_arrange_all_gives_a_digit_its_first_call_did_not_place_a_second_call_after_the_others():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}
    world = HandoverTable(digits, rows=3000, blind_until_others_placed=5)
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    calls = [(s['value'], s['status'], s['try']) for s in out['steps'] if s['skill'] == 'place_digit_obs']
    assert calls[1] == (5, 'not_located', 1) and calls[-1] == (5, 'placed', 2), calls
    assert out['status'] == 'arranged' and _on_pads(world, [9, 5, 4, 2]), out


def test_arrange_all_carries_once_more_a_digit_the_last_look_reads_off_its_pad():
    """Round 6 random g1: the 7 on its pad was knocked 5.4 cm while the last digit was carried past it."""
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}
    world = HandoverTable(digits, rows=3000, knock_when_released=(2, 5, (0.0, -0.054)))  # past the locate's 4 cm around the pad's centre
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    look = next(s for s in out['steps'] if s['skill'] == 'last_look')
    assert look['off_m'][5] == pytest.approx(0.054, abs=0.004), look
    assert out['steps'][-2]['skill'] == 'place_digit_obs' and out['steps'][-2]['value'] == 5 and out['steps'][-2]['try'] == 'after the last look'
    assert out['status'] == 'arranged' and _on_pads(world, [9, 5, 4, 2]), out


def test_arrange_all_is_named_to_programs_only_when_listed_needs_locate_and_reads_no_truth():
    base = {'guard': {'rules': {'hold_grip': {}, 'even_eef': {}}}, 'rescue_cell': {}, 'rescue_cell_rows': 3000}
    listed = {'enabled': True, 'primitives': ['locate', 'place_digit_obs', 'set_aside_digit_obs', 'check_values_obs', 'clear_view_obs', 'arrange_all_obs'],
              'model_cells': True, 'truth_in_cell': False, 'locate': {'provider': 'perception', 'socket': '/tmp/x.sock'}}
    assert 'arrange_all_obs' in rescue_skills.PRIMITIVES and 'arrange_all_obs' in rescue_skills.READ_NO_TRUTH
    text = rescue_skills.tool_text({'review': {**base, 'rescue_skills': listed}})
    assert 'api.arrange_all_obs(reads=None)' in text and 'set down, not dropped' in text and 'api.read_values_obs()' not in text
    assert 'api.read_values_obs()' in rescue_skills.tool_text({'review': {**base, 'rescue_skills': {**listed, 'primitives': listed['primitives'] + ['read_values_obs']}}})
    without = {**listed, 'primitives': [p for p in listed['primitives'] if p != 'arrange_all_obs']}
    assert 'arrange_all_obs' not in rescue_skills.tool_text({'review': {**base, 'rescue_skills': without}})
    assert callable(getattr(SkillMethods, 'arrange_all_obs'))


def test_arrange_all_without_reads_takes_the_values_and_places_from_the_lettered_read_with_the_hands_clear():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}
    world = HandoverTable(digits, rows=3000)
    out = ra.arrange_all_obs(world)
    first = out['steps'][0]
    assert first['skill'] == 'read_values_obs' and first['status'] == 'read' and sorted(first['reads']) == [2, 4, 5, 9], first
    assert world.reads[0] == 'digit values' and out['status'] == 'arranged' and _on_pads(world, [9, 5, 4, 2]), out


def test_the_lettered_read_from_a_hand_over_sets_the_held_digit_down_first_so_the_head_camera_sees_it():
    digits = {9: ((-0.26, -0.17), 12.0), 8: ((0.0, 0.0), 30.0), 7: ((0.29, -0.09), 22.0), 1: ((-0.24, -0.20), -9.0)}
    world = HandoverTable(digits, held={'left': (8, (PADS[0][0], PADS[0][1], ra.TABLE_Z + 0.16))}, rows=3000)
    seen = ra.read_values_obs(world)
    assert seen['status'] == 'read' and sorted(seen['reads']) == [1, 7, 8, 9] and world.released[0][0] == 8 and world.released[0][1] <= 0.012, seen
    assert math.dist(seen['reads'][8], PADS[0]) < 0.01
    out = ra.arrange_all_obs(world)
    assert out['status'] == 'arranged' and _on_pads(world, [9, 8, 7, 1]), out


def test_a_1_the_lettered_read_gives_as_7_is_settled_by_the_wrist_look_before_the_ranking():
    digits = {7: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 1: ((0.20, -0.22), -9.0)}

    class Twin(HandoverTable):  # the outlines as the wrist fits them: a 1 read as 7 fits the 1 clearly better from above
        def _read(self, label, near, cameras=None):
            parts = label.split()
            if parts[0] == 'digit' and len(parts) > 1 and parts[1] in ('1', '7') and near is not None:
                true = next((v for v in (1, 7) if v in self.digits and math.dist(near[:2], self.digits[v]['xy']) < 0.04), None)
                if true is not None and (not cameras or math.dist(self._tcp_of(cameras[0].split('_')[1])[:2], self.digits[true]['xy']) < 0.05):
                    read = Table._digit(self, true, up_only=True)
                    score = 0.85 if int(parts[1]) == true else (0.75 if not cameras else 0.55)
                    return {**read, 'value': int(parts[1]), 'yaw': [{'deg': read['yaw'][0]['deg'], 'score': score}, {'deg': read['yaw'][1]['deg'], 'score': 0.3}]}
            return super()._read(label, near, cameras)

    world = Twin(digits, rows=3000, values_read={1: 7})  # two 7s read: the second shape is taken as the 1, and the wrist looks say which is which
    out = ra.arrange_all_obs(world)
    assert out['steps'][0]['twice'] == {7: [[0.2, -0.22], [-0.26, -0.17]]} and out['steps'][1].get('swapped') == [1, 7], out['steps'][:2]
    assert out['status'] == 'arranged' and out['order'] == [7, 5, 4, 1] and _on_pads(world, [7, 5, 4, 1]), out


def test_arrange_all_says_read_failed_when_the_lettered_read_gives_nothing_and_carries_nothing():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0)}
    world = HandoverTable(digits, rows=3000, values_read=None)
    out = ra.arrange_all_obs(world)
    assert out['status'] == 'read_failed' and out['error'] == 'no login answered' and not world.released, out
    assert {v: d['xy'] for v, d in world.digits.items()} == {v: list(xy) for v, (xy, _) in digits.items()}


class WrongLineWristTable(Table):
    """The wrist reads the digit's line far off and unsure (a digit lying on a pad, round-8 precheck random g2 row 179); the head reads it well."""

    def __init__(self, *args, wrist_off_deg=100.0, wrist_confidence=0.23, head_confidence=0.83, **kwargs):
        super().__init__(*args, **kwargs)
        self.off, self.wc, self.hc = wrist_off_deg, wrist_confidence, head_confidence

    def _read(self, label, near, cameras=None):
        read = super()._read(label, near, cameras)
        if read is None or "yaw" not in read or not read["yaw"]:
            return read
        if cameras and cameras[0].endswith("_wrist"):
            deg = ra._wrap(read["yaw"][0]["deg"] + self.off)
            return {**read, "yaw": [{"deg": deg, "score": 0.62}, {"deg": ra._wrap(deg + 180.0), "score": 0.0}], "confidence": self.wc}
        return {**read, "confidence": self.hc}


def test_a_wrist_heading_far_from_the_heads_line_and_less_sure_is_not_taken_and_the_surer_wrist_still_is():
    world = WrongLineWristTable({6: ((-0.15, -0.20), 9.0)}, rows=1200)
    out = ra.place_digit_obs(world, 6, 0, near=[-0.15, -0.20])
    assert out["status"] == "placed" and abs(world.digits[6]["yaw"]) < 5.0, (out["status"], world.digits[6])
    assert any("wrist_line_not_taken" in e for e in out["log"])
    world = WrongLineWristTable({6: ((-0.15, -0.20), 9.0)}, rows=1200, wrist_confidence=0.9, head_confidence=0.1)  # the wrist the surer: its heading is used
    out = ra.place_digit_obs(world, 6, 0, near=[-0.15, -0.20])
    assert not any("wrist_line_not_taken" in e for e in out["log"]) and abs(abs(world.digits[6]["yaw"]) - 100.0) < 6.0, world.digits[6]


def test_a_digit_this_call_has_set_level_is_picked_as_level_when_the_wrist_reads_nothing_whatever_heading_the_head_gives():
    """Round-8 precheck 3: a 3 standing level on its pad after its carry was read by the head at 105 degrees (0.2) and set down 114 round."""
    world = WrongLineWristTable({3: ((0.0, -0.0975), -1.0)}, wrist_sees=False, head_confidence=0.2)
    world._digit = lambda v, up_only=False: {**Table._digit(world, v, up_only), "yaw": [{"deg": 105.0, "score": 0.6}, {"deg": -75.0, "score": 0.0}]}
    log = []
    held = ra._pick(world, "left", 3, [0.0, -0.0975], [0.0, -0.3], log, level_known=True)
    assert held["object_yaw"] == 0.0 and any(e.get("head_heading_not_taken") == 105.0 for e in log), (held, log)
    world = WrongLineWristTable({3: ((0.0, -0.0975), -1.0)}, wrist_sees=False, head_confidence=0.2)
    world._digit = lambda v, up_only=False: {**Table._digit(world, v, up_only), "yaw": [{"deg": 105.0, "score": 0.6}, {"deg": -75.0, "score": 0.0}]}
    assert ra._pick(world, "left", 3, [0.0, -0.0975], [0.0, -0.3], [])["object_yaw"] == 105.0  # a first pick: the head's heading as before


def test_the_last_look_does_not_act_on_a_weak_read_and_acts_on_a_sure_one_of_a_digit_turned_round():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}

    class Late(HandoverTable):  # once every digit is on its pad the head reads the 5 as told (place and heading and how sure)
        def __init__(self, *args, told=None, **kwargs):
            super().__init__(*args, **kwargs)
            self.told = told

        def _digit(self, v, up_only=False):
            read = super()._digit(v, up_only)
            if v == 5 and self.told and all(min(math.dist(d['xy'], p) for p in PADS) < 0.02 for d in self.digits.values()) and not self.held:
                shift, yaw, sure = self.told
                self.told_used = True
                return {**read, 'pos': [read['pos'][0] + shift, read['pos'][1], read['pos'][2]], 'confidence': sure,
                        'yaw': [{'deg': yaw, 'score': 0.8}, {'deg': ra._wrap(yaw + 180.0), 'score': 0.0}]}
            return read

    reads = {v: list(xy) for v, (xy, _) in digits.items()}
    weak = Late(digits, rows=3000, told=(0.025, 0.0, 0.14))
    out = ra.arrange_all_obs(weak, dict(reads))
    assert out['steps'][-2]['skill'] == 'last_look' and 'acted_on' not in out['steps'][-2] and _on_pads(weak, [9, 5, 4, 2]), out['steps'][-3:]
    turned = Late(digits, rows=3000, told=(0.0, 95.0, 0.8))
    out = ra.arrange_all_obs(turned, dict(reads))
    look = next(s for s in out['steps'] if s['skill'] == 'last_look')
    assert look['acted_on'][5]['turn_deg'] == 95.0 and out['steps'][-2]['try'] == 'after the last look', out['steps'][-3:]


def test_arrange_all_asks_for_the_pad_row_again_when_a_reading_comes_back_empty():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}

    class Late(HandoverTable):  # the service answers the second 'pads' request too late (a timeout reads as nothing)
        pad_asks = 0

        def _read(self, label, near, cameras=None):
            if label == 'pads':
                self.pad_asks += 1
                if self.pad_asks == 2:
                    return None
            return super()._read(label, near, cameras)

    world = Late(digits, rows=3000)
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    assert out['status'] == 'arranged' and world.pad_asks >= 3 and _on_pads(world, [9, 5, 4, 2]), out


def test_the_last_look_carries_again_a_digit_found_beside_its_pad_however_weak_that_read_is():
    """Round-8 precheck 4, random g1 row 68: the 7 knocked 4.8 cm while the 1 went past was read beside its pad at confidence 0.27."""
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}

    class Weak(HandoverTable):
        def _digit(self, v, up_only=False):
            read = super()._digit(v, up_only)
            return {**read, 'confidence': 0.27} if v == 5 and self.knock is None else read

    world = Weak(digits, rows=3000, knock_when_released=(2, 5, (0.0, -0.048)))
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    look = next(s for s in out['steps'] if s['skill'] == 'last_look')
    assert look['acted_on'][5]['confidence'] == 0.27 and out['status'] == 'arranged' and _on_pads(world, [9, 5, 4, 2]), (look, out['status'])


def test_the_value_check_reads_every_look_alike_from_the_head_before_any_hand_goes_over_a_1_or_7():
    """Round-8 precheck 5, random g2 from row 0: the right hand over the 7 for its wrist look hid the 6 read next, 10 cm away."""
    digits = {7: ((0.18, -0.23), 5.0), 6: ((0.28, -0.10), 10.0), 5: ((-0.36, -0.13), 0.0), 3: ((-0.20, -0.20), 0.0)}
    world = HandoverTable(digits, rows=3000, parked_hides=True)
    out = ra.check_values_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    labels = [r for r in world.reads if r.startswith('digit')]
    first_wrist = next(i for i, (arm, v) in enumerate(world.wrist_reads))
    assert out['values'][6]['status'] == 'confirmed' and out['pending'] == [], out['values']
    assert labels[:6] == ['digit 7 up', 'digit 1 up', 'digit 6 up', 'digit 9 up', 'digit 7 up', 'digit 1 up'], labels[:6]  # head, head, then the wrist's two


def test_arrange_all_keeps_a_value_of_its_own_read_whose_check_reading_failed_and_drops_one_of_the_callers_that_fits_nothing():
    digits = {9: ((-0.26, -0.17), 12.0), 5: ((0.29, -0.09), 22.0), 4: ((-0.12, -0.18), 34.0), 2: ((0.20, -0.22), -9.0)}

    class Blind(HandoverTable):  # the check's head readings of the 9 and its look-alike come back empty once (a reading not answered in time)
        misses = 2

        def _read(self, label, near, cameras=None):
            if label in ('digit 9 up', 'digit 6 up') and self.misses > 0 and not cameras:
                self.misses -= 1
                return None
            if label == 'digit' and cameras:  # the count's wrist look at an unread shape: nothing settled
                return None
            return super()._read(label, near, cameras)

    world = Blind(digits, rows=3000)
    out = ra.arrange_all_obs(world)
    assert out['status'] == 'arranged' and out['order'] == [9, 5, 4, 2] and 'left_out' not in out['steps'][1], out['steps'][:2]
    world = Blind(digits, rows=3000)
    out = ra.arrange_all_obs(world, {v: list(xy) for v, (xy, _) in digits.items()})
    assert out['steps'][0].get('left_out') == [9] and out['status'] == 'values_short', out['steps'][:2]


def test_a_descent_stopped_3_mm_high_and_4_mm_beside_its_target_closes_there_and_keeps_its_grip():
    """Round-8 precheck 6: the grip along a 1's length at the hand-over spot was given up for this, and the other grip let the 1 tip over."""

    class Short(Table):  # the hand cannot go lower than 3 mm over the grip height, and stands 4 mm beside where it was sent
        def _call(self, method, params):
            if method == 'skill_eef':
                floor = ra.TABLE_Z + ra.GRIP_ABOVE_M + 0.003 + (params['position'][2] - float(geom.tool_center({'pos': params['position'], 'quat': params['quaternion_wxyz']})[2]))
                if params['position'][2] < floor:
                    params = {**params, 'position': [params['position'][0] + 0.004, params['position'][1], floor]}
            return super()._call(method, params)

    world = Short({1: ((0.0, -0.19), 0.0)}, rows=1200)
    out = ra.place_digit_obs(world, 1, 3, near=[0.0, -0.19])
    picks = [e for e in out['log'] if 'pick' in e]
    assert out['status'] == 'placed' and len(picks) == 1 and picks[0].get('closed_high_m', 0) >= 0.002, (out['status'], picks)
