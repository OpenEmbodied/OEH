"""hang_mug_obs and restage_mug_obs on a kinematic table: arms that follow their commands, mugs that follow a hand closed on their wall (pinched where
the skill aims, within 1 cm), a tree with pegs that stays. A released mug hangs when its handle's hole is within 1.2 cm of the peg's seat, else
falls upright on the table below. api.locate answers as the hang locate does (perception/hang_locate.py) from what a camera would see: a mug
under a hand is not seen. Nothing here hands the skill the truth."""
import math

import numpy as np

from oeh_policy import rescue_hang as rh
from oeh_policy import rescue_skills
from oeh_policy.rescue_skills import SkillMethods, geom

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5,
          'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
START = {'left': {'position': [-0.2995, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]},
         'right': {'position': [0.3005, -0.3523, 0.9215], 'quaternion_wxyz': [0.707, 0.0, 0.0, 0.7072]}}  # both tools forward, as the sim reads them
HELD, EMPTY = 0.025, 0.0  # a pinch on a mug's wall reads 0.019-0.031 on the robot (HangTrial v2)
MUG = {'r_body': 0.037, 'height': 0.0686, 'hole_radial': 0.0525, 'hole_z': 0.0}  # mug 00005's published shape (perception/hang_assets.json)
MUGLIKE = dict(MUG)
RACK = (0.14, 0.005, -20.0)


def _rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _pegs(x, y, yaw):
    """Holder 00000's pegs, turned and placed: support point, tip, direction (low and high pegs along the tree's x; middle ones along y)."""
    rot = np.array([[math.cos(math.radians(yaw)), -math.sin(math.radians(yaw)), 0], [math.sin(math.radians(yaw)), math.cos(math.radians(yaw)), 0], [0, 0, 1]])
    base = np.array([x, y, 0.9394])
    out = []
    for k, (point, d, level) in enumerate((((0.055, 0, -0.01), (1, 0, 0), 0), ((-0.05, 0, -0.012), (-1, 0, 0), 0), ((0, -0.055, 0.075), (0, -1, 0), 1),
                                           ((0, 0.05, 0.07), (0, 1, 0), 1), ((0.045, 0, 0.15), (1, 0, 0), 2), ((-0.045, 0, 0.155), (-1, 0, 0), 2))):
        p, dv = rot @ np.array(point) + base, rot @ np.array(d, dtype=float)
        axis = dv * math.cos(math.radians(22)) + np.array([0, 0, math.sin(math.radians(22))])
        out.append({'k': k, 'point': p.tolist(), 'tip': (p + axis * 0.035).tolist(), 'dir': dv.tolist(), 'axis': axis.tolist(), 'level': level,
                    'scoring': abs(d[0]) > 0.9})
    return out


class Table(SkillMethods):
    def __init__(self, mugs, rows=1200, grip_holds=True, slide_off_m=0.0, head_yaw_error=0.0, wrist_sees=True, wrist_unsure=False, rack=RACK):
        # each mug: axis xy, handle heading (deg), place 'table' or 'hook k'
        self.mugs = [{'axis': list(xy), 'yaw': yaw, 'z0': rh.TABLE_Z, 'place': 'table'} for xy, yaw in mugs]
        self.rack = rack
        self.pegs = _pegs(*rack)
        self.eef = {a: dict(START[a], gripper_opening=1.0) for a in START}
        self.held = {}  # arm -> (mug index, axis offset from tcp xy, handle yaw minus fingers, bottom below tcp)
        self.hole_in_hand = {}
        self.grip_holds, self.slide_off_m = grip_holds, slide_off_m
        self.limits, self.rows, self.used_total = LIMITS, rows, 0
        self.asked, self.reads = None, []
        self.head_yaw_error, self.wrist_sees = head_yaw_error, wrist_sees  # the head camera may misread the handle; a wrist looking down does not
        self.wrist_unsure = wrist_unsure  # ... unless its heading has a rival as good (the robot's wrist readings in HangTrial v2)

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
            return self._read(asked['label'], asked['near'], asked['cameras'])
        if method in ('skill_eef', 'skill_hold'):
            steps = params['steps']
            self.used_total += steps
            arm = params.get('arm')
            if method == 'skill_eef':
                assert math.dist(self.eef[arm]['position'], params['position']) <= 0.05 + 1e-6
                self.eef[arm]['position'] = list(params['position'])
                self.eef[arm]['quaternion_wxyz'] = list(params['quaternion_wxyz'])
            for a in ([arm] if arm else list(self.eef)):
                self._gripper(a, params.get('gripper'))
            self._follow()
            return {'executed_rows': steps}
        raise AssertionError(method)

    def _pinch_point(self, m):
        handle = np.array([math.cos(math.radians(m['yaw'])), math.sin(math.radians(m['yaw']))])
        return np.asarray(m['axis']) - handle * (MUG['r_body'] - rh.WALL_IN_M)

    def _gripper(self, arm, gripper):
        if gripper == 'closed' and arm not in self.held:
            tcp = self._tcp_of(arm)
            for i, m in enumerate(self.mugs):
                if m['place'] != 'table':
                    continue
                if math.dist(tcp[:2], self._pinch_point(m)) < 0.01 and 0.0 < tcp[2] - m['z0'] < MUG['height']:
                    if self.grip_holds:
                        # the mug rides rigidly with the hand: its bottom centre and its turn in the hand's frame
                        hand = geom.rot(self.eef[arm]['quaternion_wxyz'])
                        self.held[arm] = (i, hand.T @ (np.array([*m['axis'], m['z0']]) - tcp), hand.T @ _rz(m['yaw']))
                        # the hole rides rigidly with the hand (pitched too): its offset from the tool centre in the hand's frame
                        self.hole_in_hand[arm] = geom.rot(self.eef[arm]['quaternion_wxyz']).T @ (self._hole(m) - tcp)
                        self.eef[arm]['gripper_opening'] = HELD
                        m['place'] = 'hand'
                        return
            self.eef[arm]['gripper_opening'] = EMPTY
        elif gripper == 'open' and arm in self.held:
            i, *_ = self.held.pop(arm)
            hole = self._tcp_of(arm) + geom.rot(self.eef[arm]['quaternion_wxyz']) @ self.hole_in_hand.pop(arm)
            self._release(self.mugs[i], hole)
            self.eef[arm]['gripper_opening'] = 1.0
        elif gripper == 'open':
            self.eef[arm]['gripper_opening'] = 1.0

    def _hole(self, m):
        handle = np.array([math.cos(math.radians(m['yaw'])), math.sin(math.radians(m['yaw']))])
        xy = np.asarray(m['axis']) + handle * MUG['hole_radial']
        return np.array([*xy, m['z0'] + MUG['height'] / 2 + MUG['hole_z']])

    def _release(self, m, hole):
        for p in self.pegs:
            seat = np.asarray(p['point']) - np.array([0, 0, rh.SEAT_M])
            if math.dist(hole, seat) < 0.012:
                m['place'] = f"hook {p['k']}"
                return
        m['z0'] = rh.TABLE_Z
        m['place'] = 'table'

    def _follow(self):
        for arm, (i, bottom, turn) in self.held.items():
            hand = geom.rot(self.eef[arm]['quaternion_wxyz'])
            at, mug = self._tcp_of(arm) + hand @ bottom, hand @ turn
            m = self.mugs[i]
            m['axis'], m['z0'], m['rot'] = at[:2].tolist(), max(float(at[2]), rh.TABLE_Z), mug
            if mug[2, 2] > 0.95:  # upright: the handle's heading is read off its x axis
                m['yaw'] = rh._wrap(math.degrees(math.atan2(mug[1, 0], mug[0, 0])))

    def _hidden(self, xy):
        return any(math.dist(self._tcp_of(a)[:2], xy) < 0.05 and self._tcp_of(a)[2] < rh.TABLE_Z + 0.12 for a in self.eef)  # a hand at the mug

    def _mug(self, m, error=0.0):
        if m['place'] == 'table':
            handle = np.array([math.cos(math.radians(m['yaw'])), math.sin(math.radians(m['yaw']))])
            pos = np.asarray(m['axis']) + handle * 0.012
            yaw = rh._wrap(m['yaw'] + error)
            return {'pos': [*pos, rh.TABLE_Z + MUG['height'] / 2], 'yaw': [{'deg': yaw, 'score': 0.9}, {'deg': rh._wrap(yaw + 180), 'score': 0.7}],
                    'confidence': 0.9, 'views': 1, 'note': 'upright on the table', 'place': 'table', 'axis': list(m['axis']), 'r_body': MUG['r_body'],
                    'height': MUG['height'], 'hole_radial': MUG['hole_radial'], 'hole_z': MUG['hole_z'], 'outline': 'mug 00005',
                    'handle': list(self._hole(m))}
        if m['place'] == 'hand':
            # as the hang locate reads a mug at a gripper above the table: the tool centre stands for its position, no heading
            arm = next(a for a, h in self.held.items() if self.mugs[h[0]] is m)
            return {'pos': self._tcp_of(arm).tolist(), 'yaw': [], 'confidence': 0.3, 'views': 1, 'note': 'at the gripper', 'place': 'hand'}
        if m['place'].startswith('hook'):
            k = int(m['place'].split()[1])
            return {'pos': self.pegs[k]['tip'], 'yaw': [], 'confidence': 0.6, 'views': 1, 'note': 'at a peg', 'place': m['place']}
        return None

    def _read(self, label, near, cameras=None):
        if cameras:
            # a wrist camera looking down: only the mug under it, from its own arm's hand, and only from above
            arm = cameras[0].split('_')[1]
            tcp = self._tcp_of(arm)
            under = [m for m in self.mugs if m['place'] == 'table' and math.dist(m['axis'], near[:2]) < 0.05]
            if not self.wrist_sees or not under or tcp[2] < rh.TABLE_Z + 0.2:
                return None
            seen = dict(self._mug(under[0], 60.0 if self.wrist_unsure else 0.0), camera=cameras[0])
            if self.wrist_unsure:
                seen['yaw'] = [seen['yaw'][0], dict(seen['yaw'][1], score=seen['yaw'][0]['score'] - 0.01)]
            return seen
        if label == 'rack':
            return {'pos': [self.rack[0], self.rack[1], 0.9394], 'yaw': [{'deg': self.rack[2], 'score': 0.9}], 'confidence': 0.9, 'views': 1, 'note': 'fixed',
                    'hooks': [dict(p, occupied=any(m['place'] == f"hook {p['k']}" for m in self.mugs)) for p in self.pegs]}
        visible = [m for m in self.mugs if m['place'] == 'hand' or not self._hidden(m['axis'])]
        seen = [r for m in visible for r in [self._mug(m, self.head_yaw_error)] if r is not None]
        for r, m in zip(seen, visible):
            if m.get('maybe_hook') is not None and r.get('place') == 'table':
                r['maybe_hook'] = m['maybe_hook']
        if label == 'mugs':
            return {'items': seen, 'confidence': 0.6, 'views': 1, 'note': f'{len(seen)} found'} if seen else None
        if label == 'mug':
            if not seen:
                return None
            return seen[0] if near is None else min(seen, key=lambda r: math.dist(r['pos'][:2], near[:2]))
        raise AssertionError(label)


def test_hang_on_the_right_low_peg_pinches_opposite_the_handle_and_reads_it_hung():
    table = Table([((0.30, -0.15), 100.0), ((-0.12, -0.15), 120.0)])
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'hung', out
    assert out['arm'] == 'right' and out['peg'] == 0
    assert table.mugs[0]['place'] == 'hook 0'
    assert out['rows'] <= rh.SKILL_ROWS
    pick = next(e for e in out['log'] if 'pick' in e)
    assert pick['opening_aside'] > rh.HELD_OPENING and pick['stayed'] is False
    # the hole's axis along the peg (the tree turned -20 degrees), the handle across it, up over the body and away from the robot
    peg_dir = np.array([*table.pegs[0]['dir'][:2], 0.0])
    mug = table.mugs[0]['rot']
    assert abs(float(mug[:, 1] @ peg_dir)) > 0.99
    assert abs(float(mug[:, 0] @ peg_dir)) < 0.05 and mug[2, 0] > 0.5 and mug[1, 0] > 0


def test_the_left_arm_hangs_on_a_peg_pointing_minus_x():
    table = Table([((-0.30, -0.12), 40.0)])
    out = table.hang_mug_obs([-0.30, -0.12])
    assert out['status'] == 'hung', out
    assert out['arm'] == 'left' and out['peg'] == 1


def test_a_named_peg_that_is_not_scoring_is_refused():
    table = Table([((0.30, -0.15), 100.0)])
    out = table.hang_mug_obs([0.30, -0.15], peg=2)
    assert out['status'] == 'peg_not_offered' and table.eef['right']['position'] == START['right']['position']  # only the reads' still holds


def test_an_occupied_peg_is_skipped_for_the_next_free_one():
    table = Table([((0.30, -0.15), 100.0)])
    table.mugs.append({'axis': [0.2, 0.0], 'yaw': 0.0, 'z0': 0.9, 'place': 'hook 0'})
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['peg'] == 4, out


def test_a_grip_that_does_not_hold_is_a_grip_miss_by_what_the_camera_sees():
    table = Table([((0.30, -0.15), 100.0)], grip_holds=False)
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'grip_miss', out
    assert table.mugs[0]['place'] == 'table'


def test_a_mug_not_read_upright_is_refused_without_moving():
    table = Table([((0.30, -0.15), 100.0)])
    table.mugs[0]['place'] = 'unknown'
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'not_located' and table.eef['right']['position'] == START['right']['position']


def test_restage_sets_the_mug_upright_in_front_with_the_handle_away():
    table = Table([((0.25, -0.08), 10.0), ((-0.3, -0.15), 90.0)])
    out = table.restage_mug_obs([0.25, -0.08])
    assert out['status'] == 'restaged', out
    m = table.mugs[0]
    assert m['place'] == 'table' and abs(rh._wrap(m['yaw'] - 90.0)) < 2.0
    assert math.dist(m['axis'], out['to']) < 0.01
    assert abs(m['axis'][1] - rh.RESTAGE_Y) < 0.07


def test_the_skills_never_read_the_truth_and_stay_within_their_rows():
    table = Table([((0.30, -0.15), 100.0)], rows=150)
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] in ('budget_exhausted', 'hung')
    assert table.used_total <= 150


def test_both_skills_are_primitives_that_need_locate():
    assert {'hang_mug_obs', 'restage_mug_obs'} <= set(rescue_skills.PRIMITIVES)
    text = rescue_skills.TOOL_TEXT_MORE
    assert 'api.hang_mug_obs(' in text['hang_mug_obs'] and 'api.restage_mug_obs(' in text['restage_mug_obs']


def test_the_wrist_looking_down_picks_between_the_heads_two_headings():
    table = Table([((0.30, -0.15), 100.0)], head_yaw_error=180.0)
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'hung', out
    look = next(e for e in out['log'] if 'look' in e)
    assert look['used'] == 'wrist' and abs(look['wrist_deg'] - 100.0) < 1.0 and abs(look['head_deg'] + 80.0) < 1.0
    assert look['at'][0] > 0.30  # the hand to the mug's +x, away from the tree's foot


def test_a_wrist_heading_with_a_rival_as_good_does_not_replace_the_heads():
    table = Table([((0.30, -0.15), 100.0)], wrist_unsure=True)
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'hung', out
    look = next(e for e in out['log'] if 'look' in e)
    assert look['used'].startswith('head') and abs(look['wrist_deg'] - 160.0) < 1.0


def test_a_wall_pinch_reading_a_low_opening_is_held_and_seen_in_the_hand():
    table = Table([((0.30, -0.15), 100.0)])
    out = table.hang_mug_obs([0.30, -0.15])
    pick = next(e for e in out['log'] if 'pick' in e)
    assert out['status'] == 'hung', out
    assert pick['opening_aside'] == HELD < 0.05 and pick['seen_in_hand'] is True and pick['held_by'] == 'co-motion'


def test_a_mug_seen_in_the_hand_is_held_whatever_the_opening_reads():
    table = Table([((0.30, -0.15), 100.0)])
    real = table._gripper

    def low(arm, gripper):  # the opening reads 0 though the mug went with the hand: co-motion decides at the pick
        real(arm, gripper)
        if arm in table.held:
            table.eef[arm]['gripper_opening'] = 0.0
    table._gripper = low
    out = table.hang_mug_obs([0.30, -0.15])
    pick = next(e for e in out['log'] if 'pick' in e)
    assert pick['seen_in_hand'] is True and pick['held_by'] == 'co-motion' and pick['opening_aside'] == 0.0
    assert out['status'] == 'slipped_in_carry'  # the carry's check is the opening alone (no camera on the way): 0 there reads as a slip


def test_without_a_wrist_reading_the_head_one_is_used():
    table = Table([((0.30, -0.15), 100.0)], wrist_sees=False)
    out = table.hang_mug_obs([0.30, -0.15])
    assert out['status'] == 'hung', out
    assert next(e for e in out['log'] if 'look' in e)['used'] == 'head'


def test_a_mug_that_may_be_hanging_is_not_reached_for_unless_the_wrist_sees_it_standing():
    table = Table([((0.30, -0.18), 100.0)], wrist_sees=False)  # near the right shoulder: a look down from 18 cm over the rim is reached
    table.mugs[0]['maybe_hook'] = 0
    out = table.hang_mug_obs([0.30, -0.18])
    assert out['status'] == 'maybe_hanging', out
    assert not any('pick' in e for e in out['log']) and table.mugs[0]['place'] == 'table'
    seen = Table([((0.30, -0.18), 100.0)])
    seen.mugs[0]['maybe_hook'] = 0
    assert next(e for e in seen.hang_mug_obs([0.30, -0.18])['log'] if 'look' in e)['used'] == 'wrist'


def test_both_skills_run_without_review_sim_truth_under_observed_only():
    assert {'locate', 'hang_mug_obs', 'restage_mug_obs'} <= set(rescue_skills.READ_NO_TRUTH)


def test_a_tree_on_the_left_is_reached_by_the_right_arm_pitched():
    # random g0 l0: the tree at x -0.195, the mug at x 0.31; pointing down the right arm stalled carrying it to the +x peg (HangTrial v3)
    table = Table([((0.31, -0.15), 40.0)], rack=(-0.195, 0.022, -6.0))
    out = table.hang_mug_obs([0.31, -0.15])
    assert out['status'] == 'hung' and out['arm'] == 'right' and out['peg'] == 0, out
    carry = next(e for e in out['log'] if 'carry_z' in e)
    assert carry['pitch']['reached'] and carry['across']['reached']


def test_a_peg_only_the_other_arm_reaches_is_hung_after_a_set_down_both_reach():
    # a tree at x 0.2 turned 25 degrees: the left arm reaches none of its -x pegs, so the right arm hangs a mug only the left arm picks
    table = Table([((-0.33, -0.15), 90.0)], rack=(0.2, 0.03, 25.0))
    first = table.hang_mug_obs([-0.33, -0.15])
    assert first['status'] == 'restage_first' and first['arm'] == 'right' and first['restage_arm'] == 'left', first
    assert not any('pick' in e for e in first['log'])
    assert rh._pick_reached('right', first['restage_to'], MUGLIKE) and rh._pick_reached('left', first['restage_to'], MUGLIKE)
    moved = table.restage_mug_obs([-0.33, -0.15], to=first['restage_to'], handle_deg=first['restage_handle_deg'])
    assert moved['status'] == 'restaged' and moved['arm'] == 'left', moved
    out = table.hang_mug_obs(first['restage_to'])
    assert out['status'] == 'hung' and out['arm'] == 'right', out
    assert abs(out['turn_deg']) < 5.0  # set down with the handle as the hang wants it


def test_a_mug_lifted_near_the_shoulder_is_carried_forward_before_the_hand_pitches():
    # standard g0 l23 (layout): pitched where it was lifted the left link6 would swing back to y -0.46 (offline IK: link2-link6 collision)
    table = Table([((-0.235, -0.26), 52.0)], rack=(-0.188, 0.012, 21.0))
    out = table.hang_mug_obs([-0.235, -0.26])
    assert out['status'] == 'hung' and out['arm'] == 'left', out
    carry = next(e for e in out['log'] if 'carry_z' in e)
    assert carry['forward']['reached'] and carry['leave_across']['reached']


def test_reach_is_the_sims_ik_reach():
    # link6 positions solved (or not) by ik_reach.py with cuRobo's collision spheres: the table is within 2 cm of them
    assert rh._link_reached('right', (0.30, -0.10, 0.96), 'down')  # over a mug in front of the right arm
    assert not rh._link_reached('left', (-0.532, -0.011, 1.164), 'down')  # the look over mug (-0.42, -0.01): no IK (HangTrial plan)
    assert not rh._link_reached('right', (0.163, -0.076, 1.149), 'down')  # HangTrial v3 random: solved only in self-collision
    assert rh._link_reached('left', (0.042, -0.211, 1.145), 'pitched') and not rh._link_reached('left', (0.042, -0.211, 1.145), 'down')
    assert rh._link_reached('right', (-0.10, -0.10, 0.96), 'down') == rh._link_reached('left', (0.10, -0.10, 0.96), 'down')  # mirrored


def test_the_fingers_are_chosen_near_each_arms_wrist_middle():
    assert rh._fingers_for(105.0, -34.0, 'right') == -75.0  # not 105: 195 degrees from the right wrist's middle (HangTrial v3 stalled)
    assert rh._fingers_for(33.0, 40.0, 'left') == 33.0
