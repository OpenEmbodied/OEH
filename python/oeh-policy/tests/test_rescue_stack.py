"""stack_blocks_obs on a kinematic table: arms that follow their commands, blocks that follow a hand closed low over them and land where they
are let go, on top of whatever block is there. api.locate('blocks') answers as the block locate does (perception/block_locate.py): one place
per stack. Nothing here hands the skill the truth. The block locator itself is checked on synthetic masks through the public head camera."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_stack as rs
from oeh_policy.perception.pose_geometry import HEAD_POSITION
from test_rescue_fold import LIMITS, START, TCP_OFFSET, Table as _FoldTable, _rot

PINCH_M = 0.02  # along the closing fingers
PINCH_ACROSS_M = 0.03  # across them: the fingers are 6.1 cm wide (X5A link7/link8 meshes)
TIP_M = 0.0076  # the fingertips reach this far past the tool centre (X5A: finger mesh to x 0.071 from joint7 at 0.0866 on link6; TCP 0.15)
SAME_M = 0.02
TABLE_Z, CUBE_M = 0.765, 0.035  # stack round 8 truth: a table block's centre 0.7825, a pair's top 0.8175
CLOSE_PER_ROW = 0.2  # the opening closes this much a row (the command is clamped to the measured opening +-0.2): an empty close from
                     # 1.0 read 0.178 after 4 rows (stack round 8 debug, standard g0 step 191), a 3.5 cm block stops it at 0.30
PAD = (-0.008, 0.02)  # the finger pads' span about the tool centre: a table grasp at Z_GRASP clears the table, a close at 0.805 caught a
                      # table block's top edge (0.80; standard g0 step 191)


class BlockTable(_FoldTable):
    def __init__(self, blocks, seen=True, rows=550, level=None):
        super().__init__(seen=seen, rows=rows)
        self.blocks = [np.array(b, dtype=float) for b in blocks]
        self.level = list(level) if level else [0] * len(self.blocks)
        self.held = {}
        self.below = {}  # held block's centre height below the tool centre
        self.pressed = []  # blocks let go lower than what they land on (pushed into it: on the sim they scatter)
        self.swept = []  # blocks a hand moving sideways ran into, its fingertips below their top (on the sim they are knocked off)

    def _gripper(self, arm, gripper):
        tcp = self.tcp(arm)
        if gripper == 'closed' and arm not in self.held:  # the top block of a place, its side under the pads by 2 mm or more
            pads = (tcp[2] + PAD[0], tcp[2] + PAD[1])
            bottom = lambda i: TABLE_Z + CUBE_M * self.level[i]
            fy = _rot(self.eef[arm]['quaternion_wxyz'])[:2, 1]
            fy = fy / np.linalg.norm(fy)
            pinch = lambda d: abs(d @ fy) < PINCH_M and abs(d[0] * fy[1] - d[1] * fy[0]) < PINCH_ACROSS_M
            free = [i for i, b in enumerate(self.blocks) if i not in self.held.values() and pinch(b - tcp[:2])
                    and self.level[i] == max(self.level[j] for j, c in enumerate(self.blocks) if math.dist(c, b) < SAME_M)
                    and min(pads[1], bottom(i) + CUBE_M) - max(pads[0], bottom(i)) >= 0.002]
            if free:
                self.held[arm] = free[0]
                self.below[arm] = tcp[2] - (bottom(free[0]) + CUBE_M / 2)
        if gripper == 'closed':
            now = self.eef[arm]['gripper_opening']
            self.eef[arm]['gripper_opening'] = 0.3 if arm in self.held else max(0.0, now - CLOSE_PER_ROW * self._rows)
        if gripper == 'open' and arm in self.held:
            i = self.held.pop(arm)
            under = [self.level[j] for j, c in enumerate(self.blocks) if j != i and j not in self.held.values()
                     and math.dist(c, tcp[:2]) < 0.025]
            self.level[i] = 1 + max(under) if under else 0
            if tcp[2] - self.below.pop(arm) - CUBE_M / 2 < TABLE_Z + CUBE_M * self.level[i] - 0.004:
                self.pressed.append(i)
        if gripper == 'open':
            self.eef[arm]['gripper_opening'] = 1.0

    def _call(self, method, params):
        self._rows = params.get('steps', 1) if isinstance(params, dict) else 1
        assert method not in ('skill_eef', 'skill_hold') or 1 <= self._rows <= LIMITS['correction_max_steps'], 'a skill step takes 1..5 rows'
        arm = params.get('arm') if isinstance(params, dict) else None
        before = self.tcp(arm) if method == 'skill_eef' else None
        out = super()._call(method, params)
        if before is not None:
            self._sweep(arm, before, self.tcp(arm))
        for arm, i in self.held.items():
            self.blocks[i] = self.tcp(arm)[:2].copy()
        return out

    def _sweep(self, arm, a, b):
        """A step that moves the hand 1 cm or more sideways with its fingertips below a free block's top, ending within 5 cm of it,
        knocks that block off whatever it stands on."""
        if math.dist(a[:2], b[:2]) < 0.01:
            return
        for i, c in enumerate(self.blocks):
            top = TABLE_Z + CUBE_M * (self.level[i] + 1)
            if i not in self.held.values() and min(a[2], b[2]) - TIP_M < top - 0.002 and math.dist(c, b[:2]) < 0.05:
                self.swept.append(i)

    def move_to(self, *args, **kwargs):
        """The sim's arm ends its moves within 2.5 mm of the target (round 8 err_m); this table's arm stops where the chain's last
        primitive put it, up to the 1.2 cm tolerance short, which would move every grasp."""
        kwargs.setdefault('tolerance_m', 0.003)
        return super().move_to(*args, **kwargs)

    def _read(self):
        if not self.seen:
            return None
        places = []
        for i in sorted(range(len(self.blocks)), key=lambda i: -self.level[i]):
            if i in self.held.values():
                continue
            if all(math.dist(self.blocks[i], p['at']) > SAME_M for p in places):  # as the head camera: the top block's centre on the
                cx, cy, cz = HEAD_POSITION                                             # ray, put at the read's height
                k = (cz - rs.READ_Z) / (cz - (TABLE_Z + CUBE_M * (self.level[i] + 0.5)))
                xy = [cx + (self.blocks[i][0] - cx) * k, cy + (self.blocks[i][1] - cy) * k]
                places.append({'at': self.blocks[i], 'xy': [round(float(v), 4) for v in xy], 'across_m': 0.03, 'px': 300, 'score': 0.9})
        for p in places:
            del p['at']
        if not places:
            return None
        return {'pos': [0.0, 0.0, 0.78], 'confidence': 0.9, 'views': ['cam_head'], 'note': f'{len(places)} blocks', 'blocks': places,
                'other_boxes': 0}

    def stacked(self):
        """True when the three blocks stand one on another (levels 0, 1, 2 within 1.5 cm), none pushed into what it landed on."""
        return not self.pressed and not self.swept and sorted(self.level) == [0, 1, 2] and max(math.dist(a, b) for a in self.blocks for b in self.blocks) < 0.015


def test_stacks_on_a_base_out_to_the_side_through_the_middle_relay():
    t = BlockTable([(-0.25, -0.10), (0.20, -0.10), (0.30, -0.05)])
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    assert out['plan']['base'] == pytest.approx([0.20, -0.10], abs=0.002) and 'spot' not in out['plan']
    assert [p['level'] for p in out['placements']] == [1, 0, 2]  # (0.30) on the base; (-0.25) staged in the middle, then on top
    staged = out['placements'][1]
    assert staged['staged'] and staged['arm'] == 'left' and staged['onto_xy'] == [0.0, -0.10] and staged['moves'][-1]['tag'] == 'clear'
    assert out['placements'][2]['arm'] == 'right'
    assert t.stacked() and math.dist(t.blocks[0], (0.20, -0.10)) < 0.015
    assert set(t.reads) == {'blocks'} and out['rows'] <= rs.STACK_ROWS


def test_a_base_near_the_middle_is_first_set_out_on_the_side_with_more_blocks():
    t = BlockTable([(-0.10, -0.10), (0.0, -0.15), (0.12, -0.05)])
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    assert out['plan']['spot'] == [rs.SPOT_X, pytest.approx(-0.10, abs=0.002)] and out['plan']['moved_base_from'] == pytest.approx([0.12, -0.05], abs=0.002)
    assert out['placements'][0]['level'] == 0 and out['placements'][0]['arm'] == 'right'
    assert t.stacked() and math.dist(t.blocks[2], (rs.SPOT_X, -0.10)) < 0.015


def test_a_stage_beside_a_block_moves_toward_the_robot():
    spot, arm, first = rs.build_spot([(-0.10, -0.10), (0.0, -0.15), (0.21, -0.12)])
    assert arm == 'right' and first == (0.21, -0.12) and spot == [rs.SPOT_X, pytest.approx((-0.10 - 0.15 - 0.12) / 3 - rs.SPOT_SHIFT)]
    assert rs.carry_arm((-0.25, -0.1), (0.2, -0.1)) is None and rs.carry_arm((0.3, -0.1), (0.2, -0.1)) == 'right'


def test_two_reads_a_pair_in_the_middle_and_a_block_end_stacked_at_the_spot():
    """Stack round 8, standard g0 step 191: OpenWAM had stacked two blocks near x = 0 (read as one place) and left the third out right."""
    t = BlockTable([(0.0, -0.19), (0.0, -0.19), (0.38, -0.166)], level=[0, 1, 0])
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    plan = out['plan']
    assert plan['mode'] == 'two_reads' and plan['spot_arm'] == 'right' and plan['spot'][0] == rs.SPOT_X and plan['levels'] == 2
    assert [(p['level'], p['took']) for p in out['placements']] == [(0, 'table'), (1, 'top'), (2, 'table')]
    assert out['placements'][0]['block_xy'] == pytest.approx([0.38, -0.166], abs=0.002) and out['placements'][0]['top_opening'] == 0.0
    assert t.stacked() and math.dist(t.blocks[2], plan['spot']) < 0.015 and out['rows'] <= rs.STACK_ROWS


def test_two_reads_with_the_pair_out_first_take_its_top_then_its_lower_block():
    t = BlockTable([(0.30, -0.12), (0.30, -0.12), (0.05, -0.15)], level=[0, 1, 0])
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    assert [(p['level'], p['took']) for p in out['placements']] == [(0, 'top'), (1, 'table'), (2, 'table')]
    assert t.stacked() and out['rows'] <= rs.STACK_ROWS


def test_the_round_8_first_debug_pass_scattered_the_blocks(monkeypatch):
    """Stack round 8 debug, standard g0 step 191, first pass (0 of 2): probe at PAIR_DZ 0.03 at the read, over at Z_CLEAR."""
    monkeypatch.setattr(rs, 'PAIR_DZ', 0.03)
    monkeypatch.setattr(rs, 'top_xy', lambda xy: tuple(xy))
    monkeypatch.setattr(rs, 'Z_OVER_PAIR', rs.Z_CLEAR)
    t = BlockTable([(0.0, -0.19), (0.0, -0.19), (0.38, -0.166)], level=[0, 1, 0])
    t.stack_blocks_obs()
    assert not t.stacked()


def test_coming_over_the_pair_at_z_clear_sweeps_its_top_block(monkeypatch):
    """Stack round 8 debug, passes 2-5: the hand came over the pair at Z_CLEAR (its top at 0.835) and knocked the top block off."""
    monkeypatch.setattr(rs, 'Z_OVER_PAIR', rs.Z_CLEAR)
    t = BlockTable([(-0.0007, -0.1971), (-0.0019, -0.2084), (0.378, -0.169)], level=[0, 1, 0])
    t.stack_blocks_obs()
    assert 1 in t.swept and not t.stacked()


def test_the_pair_top_is_probed_on_the_camera_ray_at_its_own_height():
    """Stack round 8 debug, tree-s8d: the pair read (-0.0032, -0.1917), its top block at (-0.0019, -0.2084) and the probe at the read
    took nothing."""
    assert math.dist(rs.top_xy((-0.0032, -0.1917)), (-0.0019, -0.2084)) < 0.002
    t = BlockTable([(-0.0007, -0.1971), (-0.0019, -0.2084), (0.378, -0.169)], level=[0, 1, 0])
    out = t.stack_blocks_obs()
    assert [(p['level'], p['took']) for p in out['placements']] == [(0, 'table'), (1, 'top'), (2, 'table')]
    assert t.stacked()


def _hand_at(t, arm, tcp, q):
    t.eef[arm]['quaternion_wxyz'] = list(q)
    t.eef[arm]['position'] = (np.asarray(tcp, dtype=float) - _rot(q) @ np.asarray(TCP_OFFSET)).tolist()


def test_both_arms_are_home_before_the_first_read():
    """Stack round 8 validation, standard g0 steps 160-175: OpenWAM handed over with the right hand raised over the middle (parts of a
    raised arm read as blocks, and the hand hid one) and the left one low beside a block; the program reads only with both home."""
    t = BlockTable([(0.0, -0.19), (0.0, -0.19), (0.38, -0.166)], level=[0, 1, 0])
    _hand_at(t, 'right', [0.07, -0.05, 1.0], rs.TOP_Q)
    _hand_at(t, 'left', [-0.06, -0.19, 0.80], rs.TOP_Q)  # fingertips below the pair's top, 6 cm off it
    at_read = []
    read = t._read
    t._read = lambda: at_read.append({a: t.tcp(a).copy() for a in ('left', 'right')}) or read()
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    assert all(math.dist(at_read[0][a], rs.HOME[a]) < 0.01 for a in ('left', 'right'))
    assert [(c['arm'], [m['tag'] for m in c['moves']]) for c in out['cleared']] == [('left', ['rise', 'home']), ('right', ['home'])]
    assert t.stacked() and out['rows'] <= rs.STACK_ROWS  # stacked() also fails on a block the left hand swept going home


def test_a_neighbour_on_the_fingers_line_turns_the_wrist():
    """Stack round 8, standard g2 step 327: three blocks 3.4-3.9 cm apart; the fingers close along x."""
    reads = [(-0.0329, -0.2598), (-0.0304, -0.1847), (0.0078, -0.1955)]
    assert rs.wrist_for(reads[1], reads, 'left') == rs.ACROSS_Q['left']
    assert rs.wrist_for(reads[2], reads, 'right') == rs.ACROSS_Q['right']
    assert rs.wrist_for(reads[0], reads, 'left') is rs.TOP_Q  # 7.5 cm along y from the others
    assert rs.wrist_for((0.0, -0.2), [(0.0, -0.2), (0.04, -0.2), (0.0, -0.165)], 'left') is rs.TOP_Q  # in the way both ways: as before
    t = BlockTable([(-0.0329, -0.2598), (-0.0304, -0.1847), (0.0078, -0.1955)])
    out = t.stack_blocks_obs()
    assert out['status'] == 'placed', out
    assert out['placements'][0]['wrist'] == 'across' and t.stacked()


def test_one_read_stops_before_moving():
    t = BlockTable([(0.20, -0.10)])
    out = t.stack_blocks_obs()
    assert out['status'] == 'blocks_not_seen' and out['placements'] == [] and out['rows'] == 0
    t = BlockTable([(-0.25, -0.10), (0.20, -0.10), (0.30, -0.05)], seen=False)
    assert t.stack_blocks_obs()['status'] == 'blocks_not_seen'


def test_too_few_rows_ends_budget_exhausted():
    t = BlockTable([(-0.25, -0.10), (0.20, -0.10), (0.30, -0.05)], rows=60)
    assert t.stack_blocks_obs()['status'] == 'budget_exhausted'


def test_stack_runs_under_observed_only_without_sim_truth_and_is_described():
    from oeh_policy import rescue_locate, rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    stack = {'enabled': True, 'primitives': ['locate', 'stack_blocks_obs'], 'truth_in_cell': False, 'model_cells': True,
             'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'blocks'}}
    out = rescue_skills.validate_rescue_skills(stack, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in stack.items() if k != 'locate'} | {'primitives': ['stack_blocks_obs']}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})
    assert 'api.stack_blocks_obs(' in text and "api.locate('blocks')" in text
    assert {'blocks', 'other_boxes'} <= set(rescue_locate.READING_MORE)
    assert rescue_skills.cell_row_limit({'review': {'rescue_skills': out}}, 100)[0] == rs.STACK_ROWS


# ------------------------------------------------------------------------------------------ the block locate

class _Masks:
    def __init__(self, masks):
        self.list = masks

    def masks(self, name, cam):
        assert (name, cam) == ('blocks', 'cam_head')
        return self.list


def _square(view, xy, side, z):
    import cv2
    x, y = xy
    h = side / 2
    px = np.array([view.project([x + dx, y + dy, z])[:2] for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h))], dtype=float)
    mask = np.zeros((480, 640), np.uint8)
    cv2.fillPoly(mask, [np.round(px[:, ::-1]).astype(np.int32)], 1)
    return mask.astype(bool)


def test_block_locator_keeps_block_sized_boxes_and_merges_repeats():
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate as bl
    loc = bl.BlockLocator()
    sq = lambda xy, s: _square(loc.view, xy, s, bl.Z_MID)
    masks = [(sq((-0.15, -0.10), 0.03), 0.9), (sq((0.05, -0.05), 0.03), 0.85), (sq((0.20, -0.12), 0.035), 0.8),
             (sq((0.05, -0.05), 0.03), 0.6), (sq((0.30, 0.10), 0.08), 0.95)]
    loc.observe(0, {}, _Masks(masks))
    r = loc.locate('blocks')
    assert r['other_boxes'] == 1 and len(r['blocks']) == 3
    for b, xy in zip(sorted(r['blocks'], key=lambda b: b['xy'][0]), [(-0.15, -0.10), (0.05, -0.05), (0.20, -0.12)]):
        assert math.dist(b['xy'], xy) < 0.01 and bl.ACROSS_M[0] <= b['across_m'] <= bl.ACROSS_M[1]
    assert loc.locate('garment') is None
    loc.observe(1, {}, _Masks([]))
    assert loc.locate('blocks') is None


def test_block_locator_skips_the_left_arms_light_part():
    """Stack round 8, standard g0 step 191: the left wrist (commanded pose) and where its light grey part read as a block."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate as bl
    loc = bl.BlockLocator()
    left = [-0.4329, -0.2129, 0.9302, 0.5, -0.5, 0.5, 0.5]
    left = np.asarray(left, float)
    row, col, _ = loc.view.project(left[:3] + bl.geo.quat_matrix(left[3:7]) @ bl.CAP_EE['left'])
    part = loc.view.on_plane(row, col, bl.Z_MID)[:2]
    sq = lambda xy: _square(loc.view, xy, 0.03, bl.Z_MID)
    masks = [(sq((0.0, -0.19)), 0.81), (sq((0.38, -0.166)), 0.75), (sq(part), 0.34)]
    loc.observe(191, {'left_ee_pose': left}, _Masks(masks))
    r = loc.locate('blocks')
    assert [b['xy'] for b in r['blocks']] == [pytest.approx([0.0, -0.19], abs=0.01), pytest.approx([0.38, -0.166], abs=0.01)]
    assert len(r['arm_boxes']) == 1 and r['arm_boxes'][0]['arm'] == 'left' and loc.detail['arm_boxes'] == 1
    loc.observe(192, {}, _Masks(masks))  # no arm state: nothing is taken for an arm
    assert len(loc.locate('blocks')['blocks']) == 3


def test_block_locator_skips_the_raised_right_arms_light_cap():
    """Stack round 8 validation, standard g0 step 170: the right arm raised on its way home (its pose from the row file) and the place
    where its light cap read as a block 4.6 cm across; the pair and the single block are where the truth had them."""
    pytest.importorskip('cv2')
    from oeh_policy.perception import block_locate as bl
    loc = bl.BlockLocator()
    right = np.array([0.2030, -0.2575, 1.0614, 0.5461, -0.2304, 0.3857, 0.7070])
    sq = lambda xy, s=0.03: _square(loc.view, xy, s, bl.Z_MID)
    masks = [(sq((-0.003, -0.192)), 0.88), (sq((0.381, -0.166)), 0.85), (sq((0.2529, 0.0875), 0.04), 0.7)]
    loc.observe(170, {'right_ee_pose': right}, _Masks(masks))
    r = loc.locate('blocks')
    assert [b['xy'] for b in r['blocks']] == [pytest.approx([-0.003, -0.192], abs=0.01), pytest.approx([0.381, -0.166], abs=0.01)]
    assert [a['arm'] for a in r['arm_boxes']] == ['right']
    loc.observe(171, {}, _Masks(masks))  # no arm state: the cap counts as a block, as before the fix
    assert len(loc.locate('blocks')['blocks']) == 3


@pytest.mark.parametrize('service, label', [('block_locate_service', 'blocks'), ('garment_locate_service', 'garment')])
def test_each_step_of_a_long_campaign_attempt_saves_and_sends_its_own_frame(tmp_path, monkeypatch, service, label):
    """Stack round 7: the saved frame's name lost the step on a campaign attempt's long path, and SharedSam3 writes a frame only when its
    file is missing, so every read after step 0 sent SAM3 the step-0 frame. Each step must save and send the frame it was asked with."""
    pytest.importorskip('cv2')
    import base64
    import importlib
    import sys
    from oeh_policy.perception import locate_service as core
    mod = importlib.import_module(f'oeh_policy.perception.{service}')
    sent = []
    # D4 / D5: the garment and the block service's SharedSam3 is the definition's (the block service's was toast_locate_service's
    # until D5); patch the _ask of the module that service's SharedSam3 lives in
    home = sys.modules[mod.SharedSam3.__module__]
    assert home.__name__ == {'block_locate_service': 'oeh_policy.perception.locate_definition',
                             'garment_locate_service': 'oeh_policy.perception.locate_definition'}[service]
    monkeypatch.setattr(home, '_ask', lambda sock, request: (sent.append(request['png_b64']), {'candidates': {}})[1])
    attempt = ('/root/wrs/oeh-campaign/campaign/ladder-L3N5S-holdout-r7/policy-runtime/robodojo/stack_blocks__random__g1__l22/'
               'oeheval-stack_blocks_random-1-openwam_oeh_review')
    locator = mod.BlockLocator if service == 'block_locate_service' else mod.GarmentLocator
    episodes = core.Episodes(locator)
    for t, shade in ((0, 40), (116, 200), (198, 120)):
        frame = np.full((480, 640, 3), shade, np.uint8)
        params = {'attempt': attempt, 't': t, 'label': label, 'cameras': None, 'near': None, 'crops': False}
        mod.answer(episodes, params, {'vision': {'cam_head': {'color': frame}}, 'state': {}}, {'socket': '/x.sock', 'looks': str(tmp_path)})
    assert len(list(tmp_path.iterdir())) == 3 and len(set(sent)) == 3
    import cv2
    assert [int(cv2.imdecode(np.frombuffer(base64.b64decode(b), np.uint8), cv2.IMREAD_GRAYSCALE)[0, 0]) for b in sent] == [40, 200, 120]
    other = attempt.replace('random-1', 'random-2')
    assert mod.look_name(other, 116) != mod.look_name(attempt, 116)
