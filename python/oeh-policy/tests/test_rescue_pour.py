"""bottle_acquire and pour_into on a small kinematic stand-in (experiments/review-ladder/pour/README.md): arms that reach their target exactly, a bottle carried rigidly
once a closing finds its body, and a locate that returns the true origins. Like the perception service's bottle reading, it fits the standing shape: a lifted bottle
is read (with its height in ``lifted_m``) only when ``near`` asks for that height; otherwise it reads poorly."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_pour as pour
from oeh_policy import rescue_skills
from oeh_policy.rescue_skills import SkillMethods, geom

LIMITS = {'correction_max_translation_m': 0.05, 'correction_max_rotation_rad': 0.35, 'correction_max_steps': 5, 'row_max_translation_m': 0.02, 'row_max_rotation_rad': 0.1}
HOME = {'left': [-0.3, -0.25, 0.95], 'right': [0.3, -0.25, 0.95]}
HOME_Q = [math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5)]
MUG = [-0.0138, -0.0082, 0.8031]  # standard g0 l0's mug16 origin
GOBLET = [0.0476, -0.001, 0.7637]


class World(SkillMethods):
    def __init__(self, bottle_xy, cup=MUG, rows=1000):
        self.limits = LIMITS
        self.eef = {a: {'position': list(HOME[a]), 'quaternion_wxyz': list(HOME_Q), 'gripper_command': 1.0, 'gripper_opening': 1.0} for a in HOME}
        self.initial = {a: {'position': list(HOME[a]), 'quaternion_wxyz': list(HOME_Q)} for a in HOME}
        self.bottle = {'pos': np.array([bottle_xy[0], bottle_xy[1], 0.825]), 'rot': np.eye(3)}
        self.cup = list(cup)
        self.held = {}  # arm -> bottle pose in the link frame
        self.rows, self.used = rows, 0
        self.reads = []
        self.memo = None
        self.cell = 'rescue-0000'  # the program now running, as the host's memo reply names it

    def hold_with(self, arm, tcp_short=0.022):
        """Put the bottle in ``arm`` as OpenWAM grasps it: link z along the bottle axis tipped 12 degrees, closed at tool centre z 0.862."""
        quat, x = pour._grasp_quat(arm, self.bottle['pos'][:2])
        level = np.array([x[0], x[1], 0.0]) / math.hypot(x[0], x[1])
        tcp = np.array([*self.bottle['pos'][:2], pour.GRASP_TCP_Z]) - tcp_short * level
        self.eef[arm].update(position=list(geom.link_for_tcp(tcp, quat)), quaternion_wxyz=list(quat), gripper_command=0.0, gripper_opening=0.69)
        self._attach(arm)

    def _attach(self, arm):
        p, r = np.asarray(self.eef[arm]['position']), geom.rot(self.eef[arm]['quaternion_wxyz'])
        self.held[arm] = (r.T @ (self.bottle['pos'] - p), r.T @ self.bottle['rot'])

    def _carry(self, arm):
        if arm in self.held:
            p, r = np.asarray(self.eef[arm]['position']), geom.rot(self.eef[arm]['quaternion_wxyz'])
            local_p, local_r = self.held[arm]
            self.bottle = {'pos': p + r @ local_p, 'rot': r @ local_r}

    def mouth(self):
        return self.bottle['pos'] + pour.MOUTH_ALONG_M * self.bottle['rot'][:, 2]

    def _grip(self, arm, gripper):
        now = self.eef[arm]
        if gripper == 'closed' and arm not in self.held:
            tcp = geom.tool_center({'pos': now['position'], 'quat': now['quaternion_wxyz']})
            axis_d = math.dist(tcp[:2], self.bottle['pos'][:2])
            hit = axis_d < 0.045 and 0.80 < tcp[2] < 0.92
            now['gripper_command'], now['gripper_opening'] = 0.0, (0.69 if hit else 0.0)
            if hit:
                self._attach(arm)
        elif gripper == 'open':
            now['gripper_command'], now['gripper_opening'] = 1.0, 1.0
            self.held.pop(arm, None)

    def _call(self, method, params):
        if method == 'skill_memo':  # the host's episode memo (review_rescue_cell._memo_reply); absent unless a test gives the world one
            if self.memo is None:
                raise ValueError('no memo')
            if 'value' in params:  # the host stamps the program it was stored in
                self.memo[params['key']] = {**params['value'], 'cell_id': self.cell}
            return {'value': self.memo.get(params['key']), 'cell_id': self.cell}
        if method == 'state':
            return {'eef': {a: dict(v) for a, v in self.eef.items()}, 'initial_eef': self.initial, 'remaining_rows': self.rows - self.used, 'locked': {}}
        if method == 'skill_locate':
            if params['phase'] == 'observe':
                self.asked, self.near = params['label'], params['near']
                return {'delay_rows': 0}
            self.reads.append(self.asked)
            if self.asked != 'bottle':
                return {'pos': [float(v) for v in self.cup], 'yaw': [{'deg': 0.0, 'score': 0.8}], 'confidence': 0.9, 'views': 2, 'note': 'clear'}
            pos, lift = self.bottle['pos'], float(self.bottle['pos'][2]) - 0.825
            asked_lift = None if self.near is None else float(self.near[2]) - 0.825
            seen = lift < 0.015 or (asked_lift is not None and abs(asked_lift - lift) < 0.02)
            return {'pos': [float(v) for v in pos], 'top': [float(v) for v in self.mouth()], 'lifted_m': round(lift, 4) if lift >= 0.015 else 0.0,
                    'yaw': [{'deg': 0.0, 'score': 0.8}], 'confidence': 0.9 if seen else 0.3, 'views': 2, 'note': 'clear' if seen else 'weak silhouette fit'}
        steps = params['steps']
        self.used += steps
        if method == 'skill_hold':
            if params.get('gripper'):
                self._grip(params['arm'], params['gripper'])
        else:
            arm = params['arm']
            self.eef[arm].update(position=list(params['position']), quaternion_wxyz=list(params['quaternion_wxyz']))
            if params['gripper'] != 'keep':
                self._grip(arm, params['gripper'])
            self._carry(arm)
        return {'executed_rows': steps}


def _cup_frame(world, cup_kind, heading_deg):
    kind = pour.CUPS[cup_kind]
    centre = np.array([world.cup[0] + kind['mouth_dx_m'], world.cup[1], pour.TABLE_Z + kind['rim_m']])
    h = np.array([math.cos(math.radians(heading_deg)), math.sin(math.radians(heading_deg)), 0.0])
    rel = world.mouth() - centre
    return -float(rel @ h), float(rel[2])


def test_a_held_bottle_is_poured_through_the_table_and_comes_back_upright():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    seen = []
    original = pour._settle

    def watch(api, arm):
        original(api, arm)
        seen.append((pour._tilt_deg(world.bottle['rot'][:, 2]), *_cup_frame(world, 'mug', 0.0)))

    pour._settle = watch
    try:
        axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))  # this grasp's own axis; the default is OpenWAM's, 2-3 degrees off it
        out = world.pour_into('left', cup_kind='mug', axis_in_link=axis)
    finally:
        pour._settle = original
    assert out['status'] == 'poured', out
    assert 140 <= out['max_tilt_deg'] <= 150 and out['tilt_at_end_deg'] < 15
    assert out['rows_above_100'] > 80 and out['rows'] <= 300
    assert out['cup_moved_m'] == 0.0 and out['opening_after'] == pytest.approx(0.69)
    assert all(s['mouth_err_mm'] <= 5.0 for s in out['stages']), out['stages']
    # at the 98 degree stage the mouth sits 3.9 cm behind the mug's mouth centre (POUR's 4.4 less the mug's 0.5 nearer) and 4 cm above its rim (5 less its 1 lower)
    near = min(seen, key=lambda s: abs(s[0] - 98.0))
    assert near[1] == pytest.approx(0.039, abs=0.005) and near[2] == pytest.approx(0.040, abs=0.005)
    assert out['cup_mouth']['nearer_m'] == 0.005 and out['cup_mouth']['lower_m'] == 0.010
    assert world.reads[:2] == ['bottle', 'cup']


def test_the_right_arm_pours_toward_minus_x_into_a_goblet_above_its_higher_rim():
    world = World([0.263, -0.151], cup=GOBLET)
    world.hold_with('right')
    out = world.pour_into('right', cup_kind='goblet')
    assert out['status'] == 'poured' and out['cup_mouth']['rim_z'] == pytest.approx(0.865) and out['cup_mouth']['nearer_m'] == 0.0
    assert out['max_tilt_deg'] > 140


def test_an_empty_hand_is_reported_and_nothing_moves():
    world = World([-0.218, -0.056])
    out = world.pour_into('left')
    assert out['status'] == 'not_held' and out['rows'] == 5  # one hold of the closing, then nothing


def test_the_standing_bottle_is_grasped_from_its_side_lifted_and_its_axis_returned():
    world = World([0.128, -0.011])
    out = world.bottle_acquire()
    assert out['status'] == 'held' and out['arm'] == 'right', out
    assert out['opening_closed'] == pytest.approx(0.69) and out['follows'] is True
    assert out['bottle_rise_m'] == pytest.approx(out['hand_rise_m'], abs=0.002)
    axis = np.asarray(out['axis_in_link'])
    assert axis[2] > 0.95  # the link's z is close to the bottle's axis, as in OpenWAM's grasps
    poured = world.pour_into(out['arm'], cup_kind='mug', axis_in_link=out['axis_in_link'])
    assert poured['status'] == 'poured' and poured['max_tilt_deg'] > 140


def test_a_closing_on_nothing_opens_and_backs_off():
    world = World([0.128, -0.011])
    real = world._call

    def moved(method, params):  # the reading is 8 cm off: the fingers close in front of the bottle
        reply = real(method, params)
        if method == 'skill_locate' and params['phase'] == 'read' and world.asked == 'bottle' and 'grip' not in world.reads:
            world.reads.append('grip')
            reply = {**reply, 'pos': [reply['pos'][0] - 0.08, reply['pos'][1], reply['pos'][2]]}
        return reply

    world._call = moved
    out = world.bottle_acquire()
    assert out['status'] == 'grip_miss' and world.eef['right']['gripper_opening'] == 1.0


def test_pour_and_acquire_are_primitives_that_need_locate():
    review = {'rescue_cell': True, 'sim_truth': {'scene': True}, 'guard': {'hold_grip': True, 'even_eef': True}}
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({'enabled': True, 'primitives': ['pour_into'], 'model_cells': True}, review)
    block = rescue_skills.validate_rescue_skills({'enabled': True, 'primitives': ['locate', 'pour_into', 'bottle_acquire'], 'model_cells': True,
                                                  'locate': {'provider': 'dev_stub_independent', 'noise_m': 0.0, 'noise_deg': 0.0, 'flip_p': 0.0}}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': block, 'takeover_program': {'observed_only': True}}})
    assert 'api.pour_into(' in text and 'api.bottle_acquire(' in text
    obs = rescue_skills.validate_rescue_skills({'enabled': True, 'primitives': ['locate', 'pour_into_obs', 'bottle_acquire_obs'], 'model_cells': True,
                                                'locate': {'provider': 'perception', 'socket': '/tmp/locate.sock'}}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': obs, 'takeover_program': {'observed_only': True}}})
    assert 'api.pour_into_obs(' in text and 'api.bottle_acquire_obs(' in text and 'api.pour_into(' not in text
    assert rescue_skills.SKILL_ROWS['pour_into'] == 300 and rescue_skills.SKILL_ROWS['bottle_acquire'] == 120


# ---------------------------------------------------------------------------------------------- the observed versions

def test_observed_acquire_reads_the_bottle_move_with_the_hand_and_pour_uses_the_mouth_it_measured():
    world = World([0.128, -0.011])
    out = world.bottle_acquire_obs()
    assert out['status'] == 'held' and out['arm'] == 'right' and out['follows'] is True, out
    assert out['hand_moved_m'] == pytest.approx(pour.SHIFT_M, abs=0.004) and out['moved_m'] == pytest.approx(out['hand_moved_m'], abs=0.003)
    p, r = np.asarray(world.eef['right']['position']), geom.rot(world.eef['right']['quaternion_wxyz'])
    assert np.allclose(out['mouth_in_link'], r.T @ (world.mouth() - p), atol=0.002)  # what it measured while the bottle stood is where the mouth is
    poured = world.pour_into_obs('right', cup_kind='mug', axis_in_link=out['axis_in_link'], mouth_in_link=out['mouth_in_link'])
    assert poured['status'] == 'poured' and poured['mouth_from'] == 'acquire' and poured['max_tilt_deg'] > 140, poured
    assert poured['tilt_at_end_deg'] < 15


def test_observed_acquire_says_when_the_bottle_stayed_where_it_stood():
    world = World([0.128, -0.011])
    real = world._grip

    def slips(arm, gripper):  # the fingers close to the bottle's width but carry nothing
        real(arm, gripper)
        world.held.pop(arm, None)

    world._grip = slips
    out = world.bottle_acquire_obs()
    assert out['status'] == 'not_following' and out['follows'] is False and out['moved_m'] < 0.005, out


def test_a_later_pour_not_given_the_grasp_uses_the_last_acquire_on_the_same_arm_while_the_hand_still_holds():
    """Main node 2026-11-02 after round 1: every pour that counted took grasp_prior because the program did not pass the grasp's numbers."""
    world = World([0.128, -0.011])
    world.memo = {}
    out = world.bottle_acquire_obs()
    assert out['status'] == 'held' and world.memo['pour_grasp']['mouth_in_link'] == out['mouth_in_link'], world.memo
    assert world.pour_into_obs('left', cup_kind='mug').get('mouth_from') != 'last_acquire'  # another arm: not this grasp
    poured = world.pour_into_obs('right', cup_kind='mug')
    assert poured['status'] == 'poured' and poured['mouth_from'] == 'last_acquire' and poured['mouth_in_link'] == out['mouth_in_link'], poured
    assert poured['bottle_reading']['still_held']['by'] == 'acquire_comotion'  # the acquire saw it move with the hand
    world.memo['pour_grasp']['follows'] = None  # held_unverified: the hand rises and the bottle is looked for where the grasp puts it
    again = world.pour_into_obs('right', cup_kind='mug')
    check = again['bottle_reading']['still_held']
    assert again['mouth_from'] == 'last_acquire' and check['by'] == 'comotion_now' and check['held'] and check['mouth_off_m'] <= pour.COMOVE_M, again
    other = World([-0.218, -0.056])  # OpenWAM's grasp on the left, and a remembered grasp that no longer matches it: the bottle is not seen where it says
    other.hold_with('left')
    r = geom.rot(other.eef['left']['quaternion_wxyz'])
    p = np.asarray(other.eef['left']['position'])
    wrong = list(r.T @ (other.mouth() + np.array([0.06, 0.0, 0.0]) - p))
    other.memo = {'pour_grasp': {'arm': 'left', 'axis_in_link': list(r.T @ np.array([0.0, 0.0, 1.0])), 'mouth_in_link': wrong, 'follows': None}}
    stale = other.pour_into_obs('left', cup_kind='mug')
    assert stale['mouth_from'] != 'last_acquire' and stale['bottle_reading']['still_held']['held'] is False, stale
    plain = World([0.128, -0.011])  # no memo on the host (a scripted driver): as before
    plain.bottle_acquire_obs()
    assert plain.pour_into_obs('right', cup_kind='mug')['mouth_from'] != 'last_acquire'


def test_a_weak_cup_reading_near_the_clear_one_the_acquire_took_stands_for_that_cup_and_one_far_from_it_does_not():
    """Round 2, random g0: one cup reading of 0.46 (another near-best cup 16 mm away) kept pour_into_obs from starting; rounds 1-2 weaker readings near the clear one."""
    def weak_after_first(world, off_m, weak=0.46):
        real, seen = world._call, []

        def perceived(method, params):
            reply = real(method, params)
            if method == 'skill_locate' and params['phase'] == 'read' and world.asked == 'cup':
                seen.append(reply['confidence'])
                if len(seen) > 1:  # the hand and bottle near it now
                    return {**reply, 'confidence': weak, 'pos': [reply['pos'][0] + off_m, reply['pos'][1], reply['pos'][2]], 'note': 'near-best instances disagree by 16 mm'}
            return reply
        world._call = perceived
        return seen

    near = World([0.128, -0.011])
    near.memo = {}
    weak_after_first(near, 0.008)
    acquired = near.bottle_acquire_obs()
    assert acquired['cup_seen'] == {'read': True, 'confidence': 0.9, 'kept': True} and near.memo['pour_cup']['pos'] == [float(v) for v in MUG]
    assert near.memo['pour_cup']['cell_id'] == 'rescue-0000'
    poured = near.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    agree = poured['cup_reading']['agree']
    assert poured['status'] == 'poured' and agree['used'] == 'last_clear' and agree['off_m'] == pytest.approx(0.008) and agree['weak_confidence'] == 0.46, poured
    assert agree['same_program'] and min(agree['hand_to_cup_m'].values()) >= pour.CUP_CLEAR_M
    assert poured['cup_reading']['pos'] == pytest.approx(MUG)  # the clear reading's place, not the weak one's
    later = World([0.128, -0.011])  # OpenWAM ran between the clear reading and the pour (another program): the cup may have been touched
    later.memo = {}
    weak_after_first(later, 0.008, weak=0.35)  # under CUP_PAIR_MIN: the pair rule stays out of it
    acquired = later.bottle_acquire_obs()
    later.cell = 'rescue-0040'
    moved_on = later.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert moved_on['status'] == 'no_cup_reading' and moved_on['cup_reading']['agree']['same_program'] is False, moved_on
    close = World([0.128, -0.011])  # the other hand rests by the cup
    close.memo = {}
    weak_after_first(close, 0.008)
    acquired = close.bottle_acquire_obs()
    close.eef['left']['position'] = list(geom.link_for_tcp(np.array([MUG[0] + 0.05, MUG[1], 0.85]), close.eef['left']['quaternion_wxyz']))
    touched = close.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert touched['status'] == 'no_cup_reading' and touched['cup_reading']['agree']['hand_to_cup_m']['left'] < pour.CUP_CLEAR_M, touched
    far = World([0.128, -0.011])
    far.memo = {}
    weak_after_first(far, 0.03, weak=0.35)
    acquired = far.bottle_acquire_obs()
    refused = far.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert refused['status'] == 'no_cup_reading' and refused['cup_reading']['agree']['used'] == 'none', refused
    plain = World([0.128, -0.011])  # no memo on the host: a weak reading is not used, as before
    weak_after_first(plain, 0.008, weak=0.35)  # under CUP_PAIR_MIN: the pair rule stays out of it
    acquired = plain.bottle_acquire_obs()
    assert plain.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])['status'] == 'no_cup_reading'


def test_with_no_clear_cup_reading_two_weaker_ones_that_agree_with_the_hands_away_give_their_mean():
    """Round 2 random g0: OpenWAM pushed the cup 13 cm; its two later readings (0.46, 0.52) lay 7.9 and 7.3 mm from it, and no clear one came."""
    def all_weak(world, confidences, offsets):
        real, n = world._call, [0]

        def perceived(method, params):
            reply = real(method, params)
            if method == 'skill_locate' and params['phase'] == 'read' and world.asked == 'cup':
                k = min(n[0], len(confidences) - 1)
                n[0] += 1
                return {**reply, 'confidence': confidences[k], 'pos': [reply['pos'][0] + offsets[k], reply['pos'][1], reply['pos'][2]]}
            return reply
        world._call = perceived

    agreeing = World([0.128, -0.011])
    agreeing.memo = {}
    all_weak(agreeing, [0.46, 0.46, 0.52], [0.0, 0.004, -0.004])  # the acquire's look, the pour's first, the second after the rise
    acquired = agreeing.bottle_acquire_obs()
    assert acquired['cup_seen']['kept'] is False and 'pour_cup' not in agreeing.memo
    poured = agreeing.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    agree = poured['cup_reading']['agree']
    assert poured['status'] == 'poured' and agree['used'] == 'pair' and agree['pair']['off_m'] == pytest.approx(0.008), poured
    assert poured['cup_reading']['pos'][0] == pytest.approx(MUG[0]) and poured['cup_reading']['confidence'] == 0.46
    apart = World([0.128, -0.011])
    apart.memo = {}
    all_weak(apart, [0.46, 0.46, 0.52], [0.0, 0.0, 0.03])
    acquired = apart.bottle_acquire_obs()
    out = apart.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert out['status'] == 'no_cup_reading' and out['cup_reading']['agree']['used'] == 'none', out
    faint = World([0.128, -0.011])
    faint.memo = {}
    all_weak(faint, [0.35, 0.35, 0.35], [0.0, 0.0, 0.0])
    acquired = faint.bottle_acquire_obs()
    out = faint.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert out['status'] == 'no_cup_reading' and 'second_confidence' not in out['cup_reading']['agree']['pair'], out
    cleared = World([0.128, -0.011])  # the new view is clear: that reading
    cleared.memo = {}
    all_weak(cleared, [0.46, 0.46, 0.9], [0.0, 0.0, 0.0])
    acquired = cleared.bottle_acquire_obs()
    out = cleared.pour_into_obs('right', cup_kind='mug', axis_in_link=acquired['axis_in_link'], mouth_in_link=acquired['mouth_in_link'])
    assert out['status'] == 'poured' and out['cup_reading']['agree']['used'] == 'second_clear', out


def test_observed_pour_reads_the_mouth_from_the_bottle_while_it_still_stands_in_openwams_grasp():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = world.pour_into_obs('left', cup_kind='mug', axis_in_link=axis)
    assert out['status'] == 'poured' and out['mouth_from'] == 'reading_standing', out
    assert all(s['mouth_err_mm'] <= 5.0 for s in out['stages'])
    lifted = World([-0.218, -0.056])
    lifted.hold_with('left')
    lifted.eef['left']['position'][2] += 0.25  # carried high: the tool centre is no longer on a standing bottle's body
    lifted._carry('left')
    assert lifted.pour_into_obs('left', cup_kind='mug')['mouth_from'] == 'grasp_prior'


def test_a_pour_stopped_part_way_brings_the_bottle_back_upright():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    real = world._call

    def guarded(method, params):  # something refuses every target past 125 degrees
        if 'quaternion_wxyz' in params and 'left' in world.held:
            tilt = pour._tilt_deg((geom.rot(params['quaternion_wxyz']) @ world.held['left'][1])[:, 2])
            if tilt > 125.0:
                raise RuntimeError('primitive not completed: refused for the test')
        return real(method, params)

    world._call = guarded
    out = world.pour_into_obs('left', cup_kind='mug')
    assert out['status'] == 'refused' and 'refused for the test' in out['stopped'], out
    assert out['way_back']['stages'] and out['tilt_at_end_deg'] < 15 and pour._tilt_deg(world.bottle['rot'][:, 2]) < 15
    assert 110 <= out['max_tilt_deg'] <= 125


def test_the_cup_mouth_follows_the_handle_side_the_reading_gives():
    world = World([-0.218, -0.056])
    real = world._call
    world._call = lambda m, p: ({**real(m, p), 'yaw': [{'deg': 180.0, 'score': 0.9}]} if m == 'skill_locate' and p['phase'] == 'read' else real(m, p))
    target, note = pour.cup_mouth(world, 'cup', 'mug')
    assert note['yaw_deg'] == 180.0 and target['xy'][0] == pytest.approx(MUG[0] - pour.CUPS['mug']['mouth_dx_m'])


def test_the_cup_reading_s_top_and_instance_give_the_mouth_and_kind_and_a_doubtful_bottle_reading_is_not_used():
    world = World([-0.218, -0.056], cup=GOBLET)
    world.hold_with('left')
    real = world._call

    def perceived(method, params):
        reply = real(method, params)
        if method == 'skill_locate' and params['phase'] == 'read':
            if world.asked == 'cup':
                return {**reply, 'instance': 'goblet_6', 'top': [GOBLET[0], GOBLET[1], 0.8653]}
            return {**reply, 'confidence': 0.35}  # the bottle just after a closure: not trusted
        return reply

    world._call = perceived
    out = world.pour_into_obs('left')
    assert out['cup_reading']['kind'] == 'goblet' and out['cup_reading']['from'] == 'top' and out['cup_mouth']['rim_z'] == pytest.approx(0.8653)
    assert out['mouth_from'] == 'grasp_prior' and out['bottle_reading']['confidence'] == 0.35
    assert out['bottle_reading']['low_confidence'] and out['bottle_reading']['look']['rise_m'] == pytest.approx(pour.LOOK_LIFT_M, abs=0.002)


def test_a_bottle_hidden_by_the_hand_is_lifted_and_read_again_and_that_reading_gives_the_mouth():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    real = world._call
    first = []

    def hidden_once(method, params):  # the first look at the bottle in the hand is poor; after the lift it is clear
        reply = real(method, params)
        if method == 'skill_locate' and params['phase'] == 'read' and world.asked == 'bottle' and not first:
            first.append(True)
            return {**reply, 'confidence': 0.3, 'pos': [reply['pos'][0] + 0.03, reply['pos'][1], reply['pos'][2]]}
        return reply

    world._call = hidden_once
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = world.pour_into_obs('left', cup_kind='mug', axis_in_link=axis)
    look = out['bottle_reading']['look']
    assert out['mouth_from'] == 'reading_lifted' and look['came_along'] is True and look['lifted_m'] == pytest.approx(look['rise_m'], abs=0.002), out['bottle_reading']
    assert out['status'] == 'poured' and all(s['mouth_err_mm'] <= 5.0 for s in out['stages'])


def test_a_bottle_that_left_the_hand_stops_the_pour_without_a_way_back():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    real = world._call

    def slips(method, params):  # past 60 degrees the bottle falls out
        reply = real(method, params)
        if 'quaternion_wxyz' in params and 'left' in world.held and pour._tilt_deg((geom.rot(params['quaternion_wxyz']) @ world.held['left'][1])[:, 2]) > 60.0:
            world.held.pop('left')
            world.eef['left']['gripper_opening'] = 0.0
        return reply

    world._call = slips
    out = world.pour_into_obs('left', cup_kind='mug')
    assert out['status'] == 'dropped' and out['way_back'] is None and out['stages'][-1]['opening'] == 0.0, out


def test_a_bottle_the_hand_already_lifted_is_read_where_it_is_held():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    world.eef['left']['position'][2] += 0.026  # OpenWAM lifted it 2.6 cm before the program took over (R08 std g1)
    world._carry('left')
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = world.pour_into_obs('left', cup_kind='mug', axis_in_link=axis)
    assert out['mouth_from'] == 'reading_held' and out['bottle_reading']['lifted_m'] == pytest.approx(0.026, abs=0.002), out['bottle_reading']
    assert out['status'] == 'poured' and all(s['mouth_err_mm'] <= 5.0 for s in out['stages'])


def test_a_cup_pushed_by_the_stream_is_read_again_and_the_stream_follows_it():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    real = world._call

    def pushed(method, params):  # once the stream runs the cup slides 2 cm along the pour
        reply = real(method, params)
        if 'left' in world.held and pour._tilt_deg(world.bottle['rot'][:, 2]) > 100.0 and world.cup[0] == MUG[0]:
            world.cup = [MUG[0] + 0.02, MUG[1], MUG[2]]
        return reply

    world._call = pushed
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = world.pour_into_obs('left', cup_kind='mug', axis_in_link=axis)
    assert out['status'] == 'poured', out
    assert any(t['moved_m'] == pytest.approx(0.02, abs=0.002) for t in out['cup_track']), out['cup_track']
    # the last stage's mouth sits behind the cup where it went, not where it was (the mug's nearer holds on the way back too)
    assert _cup_frame(world, 'mug', 0.0)[0] == pytest.approx(pour.BACK[-1][1] - pour.CUPS['mug']['nearer_m'], abs=0.01)


def test_a_pour_short_of_rows_ends_its_tilt_early_and_still_comes_back_upright():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = pour.pour_into_obs(world, 'left', cup_kind='mug', axis_in_link=axis, budget=200)
    assert out['status'] == 'poured' and out.get('cut_at_deg') is not None and out['max_tilt_deg'] < 140, out
    assert out['tilt_at_end_deg'] < 15 and out['rows'] <= 200


def test_a_pour_cut_short_comes_back_from_the_tilt_it_reached_without_tipping_further():
    world = World([-0.218, -0.056])
    world.hold_with('left')
    axis = list(geom.rot(world.eef['left']['quaternion_wxyz']).T @ np.array([0.0, 0.0, 1.0]))
    out = pour.pour_into_obs(world, 'left', cup_kind='mug', axis_in_link=axis, budget=150)
    assert out['status'] == 'poured' and out.get('cut_at_deg') is not None and out['cut_at_deg'] < 100, out
    reached = max(s['tilt'] for s in out['stages'] if s['name'].startswith('pour'))
    back = [s for s in out['stages'] if s['name'].startswith('back')]
    assert back and all(s['tilt_target'] < reached for s in back), (reached, back)
    assert out['tilt_at_end_deg'] < 15 and out['rows'] <= 150


class TableWorld(World):
    """World with a table under the bottle: carried below standing height, it stops on the table and slides up between the fingers."""

    def _carry(self, arm):
        super()._carry(arm)
        if arm in self.held and float(self.bottle['pos'][2]) < 0.825:
            self.bottle['pos'][2] = 0.825
            self._attach(arm)


def test_a_bottle_held_by_another_grasp_is_stood_back_on_the_table_and_grasped_again_and_the_pour_uses_what_that_grasp_measured():
    world = TableWorld([-0.218, -0.056])
    world.memo = {}
    world.hold_with('left', tcp_short=0.045)  # an untypical grasp: the typical one would put the mouth 2 cm off
    lift = np.asarray(world.eef['left']['position']) + [0.0, 0.0, 0.03]  # and lifted 3 cm, as OpenWAM does before it tips
    world.eef['left']['position'] = list(lift)
    world._carry('left')
    got = world.bottle_regrasp_obs('left')
    down = got['set_down']
    assert down['status'] == 'set_down' and down['opening_before'] == pytest.approx(0.69) and down['opening_released'] == 1.0, down
    assert down['tcp_down_above_table_m'] == pytest.approx(pour.SET_DOWN_TCP_Z - pour.TABLE_Z, abs=0.004)
    assert got['status'] == 'held' and got['arm'] == 'left' and got['rows'] <= rescue_skills.SKILL_ROWS['bottle_regrasp_obs'], got
    assert got['skill'] == 'bottle_regrasp_obs' and world.memo['pour_grasp']['mouth_in_link'] == got['mouth_in_link']
    p, r = np.asarray(world.eef['left']['position']), geom.rot(world.eef['left']['quaternion_wxyz'])
    # the measured mouth is where the mouth is, to the 2-3 degrees the stand-in leaves the bottle tipped on the table (no physics settles it on its base)
    assert np.linalg.norm(p + r @ np.asarray(got['mouth_in_link']) - world.mouth()) < 0.01
    out = world.pour_into_obs('left')
    assert out['status'] == 'poured' and out['mouth_from'] == 'last_acquire', out


def test_a_bottle_held_near_the_cup_is_set_down_clear_of_it_and_an_empty_hand_sets_nothing_down():
    world = TableWorld([0.0, -0.09])  # 8 cm from the mug
    world.hold_with('left')
    got = world.bottle_regrasp_obs('left')
    assert got['set_down']['cup_gap_m'] < pour.SET_DOWN_CUP_M
    assert math.dist(world.bottle['pos'][:2], world.cup[:2]) >= pour.SET_DOWN_CUP_M - 0.005
    empty = World([-0.218, -0.056])
    out = empty.bottle_regrasp_obs('right')
    assert out['status'] == 'not_held' and out['rows'] == 0


def test_with_no_heading_given_the_pour_tips_along_the_fingers_closing_line_the_way_nearer_the_arms_side():
    world = World([-0.218, -0.056])
    world.hold_with('left')  # approached from the left arm's base, 78 deg: the fingers close along -12 / 168 deg
    approach = math.degrees(math.atan2(-0.056 + 0.45, -0.218 + 0.3))
    out = world.pour_into('left', cup_kind='mug')
    assert out['status'] == 'poured' and out['heading_deg'] == pytest.approx(approach - 90.0, abs=0.5)
    given = World([-0.218, -0.056])
    given.hold_with('left')
    assert given.pour_into('left', cup_kind='mug', heading_deg=0.0)['heading_deg'] == 0.0
    right = World([0.263, -0.151], cup=GOBLET)
    right.hold_with('right')
    assert abs((right.pour_into('right', cup_kind='goblet')['heading_deg'] % 360.0) - 180.0) < 90.0  # toward -x, as the right arm's default
