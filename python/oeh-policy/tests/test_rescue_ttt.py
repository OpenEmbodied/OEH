"""ring_to_cell_obs on a kinematic table: arms that follow their commands, rings that follow a hand closed low over them (within GRIP_M of
the ring's centre) and land where they are let go. api.locate('board') answers as the board locate does (perception/ttt_locate.py): board,
cells, rings and crosses, nothing while a hand is low over the board. Nothing here hands the skill the truth. The board locator itself is
checked on synthetic head images (test_ttt_locate.py) and on round-0 handover frames (the level-1 fixture check)."""
import math

import numpy as np
import pytest

from oeh_policy import rescue_ttt as rt
from oeh_policy.perception import ttt_locate as tl
from test_rescue_fold import LIMITS, Table as _FoldTable

BOARD = (0.0, -0.075)
GRIP_M = 0.008      # round 0: OpenWAM's ring grasps closed 1.2-6.9 mm from the ring's centre
CELLS = tl.cell_centres(np.array(BOARD), 0.0)


def cell(k):
    return [float(CELLS[k][0]), float(CELLS[k][1])]


class RingTable(_FoldTable):
    def __init__(self, rings, crosses=(), seen=True, grip_m=GRIP_M, rows=1100, right_at=None):
        super().__init__(seen=seen, rows=rows)
        self.rings = [np.array(r, dtype=float) for r in rings]
        self.crosses = [np.array(c, dtype=float) for c in crosses]
        self.grip_m, self.held, self.offset, self.moved = grip_m, {}, {}, set()
        if right_at is not None:  # the right hand low over the board, as OpenWAM leaves it after a place
            q = rt.Q['right']
            from oeh_policy.rescue_skills import geom
            self.eef['right']['quaternion_wxyz'] = q
            self.eef['right']['position'] = list(geom.link_for_tcp(np.asarray(right_at, dtype=float), q))

    def _gripper(self, arm, gripper):
        tcp = self.tcp(arm)
        if gripper == 'closed' and arm not in self.held:
            near = [i for i, r in enumerate(self.rings) if i not in self.held.values() and math.dist(r, tcp[:2]) < self.grip_m
                    and tcp[2] < rt.Z_GRASP + 0.004]
            if near:
                self.held[arm] = near[0]
                self.offset[arm] = self.rings[near[0]] - tcp[:2]
                self.moved.add(near[0])
        if gripper == 'closed':
            self.eef[arm]['gripper_opening'] = 0.3 if arm in self.held else 0.0
        if gripper == 'open':
            self.held.pop(arm, None)
            self.eef[arm]['gripper_opening'] = 1.0

    def _call(self, method, params):
        out = super()._call(method, params)
        for arm, i in self.held.items():
            self.rings[i] = self.tcp(arm)[:2] + self.offset[arm]
        return out

    def move_to(self, *args, **kwargs):
        kwargs.setdefault('tolerance_m', 0.003)
        return super().move_to(*args, **kwargs)

    def _read(self):
        if not self.seen:
            return None
        if any(self.tcp(a)[2] < 0.88 and abs(self.tcp(a)[0]) < 0.16 and -0.20 < self.tcp(a)[1] < 0.05 for a in self.eef):
            return None  # a hand low over the board hides it (round-0 frames: no board read)
        return reading(self.rings, self.crosses, skip=set(self.held.values()))

    def off(self, i, k):
        return math.dist(self.rings[i], CELLS[k])


def reading(rings, crosses, skip=()):
    def piece(xy):
        d = np.hypot(CELLS[:, 0] - xy[0], CELLS[:, 1] - xy[1])
        on = abs(xy[0] - BOARD[0]) < tl.BOARD_SIDE / 2 + 0.01 and abs(xy[1] - BOARD[1]) < tl.BOARD_SIDE / 2 + 0.01
        p = {'xy': [round(float(xy[0]), 4), round(float(xy[1]), 4)], 'on_board': bool(on), 'px': 900, 'across_m': 0.05}
        if on:
            p.update(cell=int(np.argmin(d)), offset_m=round(float(d.min()), 4))
        return p
    rs = [piece(r) for i, r in enumerate(rings) if i not in skip]
    cs = [piece(c) for c in crosses]
    cells = []
    for k, xy in enumerate(CELLS):
        near = sorted([(p, 'ring') for p in rs if p['on_board'] and p['cell'] == k] + [(p, 'cross') for p in cs if p['on_board'] and p['cell'] == k],
                      key=lambda pk: pk[0]['offset_m'])
        cells.append({'index': k, 'xy': cell(k), 'piece': near[0][1] if near else None, 'offset_m': near[0][0]['offset_m'] if near else None})
    return {'pos': [BOARD[0], BOARD[1], tl.BOARD_TOP], 'confidence': 1.0, 'views': ['cam_head'], 'note': 'board',
            'ttt': {'board': {'center': list(BOARD), 'yaw_deg': 0.0, 'side_m': tl.BOARD_SIDE}, 'cells': cells, 'rings': rs, 'crosses': cs}}


def _home(t):
    return all(math.dist(t.tcp(a), rt.HOME[a]) < rt.HOME_NEAR + 0.005 for a in ('left', 'right'))


def test_centres_the_first_ring_released_4_cm_off_the_far_middle_cell():
    # round 0 l0: OpenWAM let the first ring go at (-0.0305, -0.0463) region, 43 mm from cell 7's centre
    start = [cell(7)[0] - 0.030, cell(7)[1] - 0.031]
    t = RingTable([start, (-0.10, -0.25), (0.0, -0.25)])
    out = t.ring_to_cell_obs()
    assert out['status'] == 'placed', out
    assert out['cell'] == 7 and out['arm'] == 'left'
    assert t.off(0, 7) < 0.004, t.rings[0]
    assert t.moved == {0}, 'only the ring on the board was touched'
    assert out['rows'] <= rt.SKILL_ROWS
    assert _home(t), 'both arms back at their start poses so the opponent can move'
    assert out['before']['rings'][0]['cell'] == 7 and out['after']['rings'][0]['offset_m'] < 0.004
    assert t.reads and set(t.reads) == {'board'}


def test_a_ring_within_centre_ok_is_left_alone():
    t = RingTable([[cell(4)[0] + 0.004, cell(4)[1]]])
    out = t.ring_to_cell_obs()
    assert out['status'] == 'already_centred' and not t.moved and out['attempts'] == []


def test_ring_on_a_grid_line_goes_to_the_nearest_free_cell():
    # on the line between cells 7 and 8, 8 taken by a cross: cell 7
    line = [BOARD[0] + tl.LINE_AT, cell(7)[1]]
    t = RingTable([line], crosses=[cell(8)])
    out = t.ring_to_cell_obs()
    assert out['status'] == 'placed' and out['cell'] == 7, out
    assert t.off(0, 7) < 0.004


def test_named_cell_moves_the_ring_nearest_it():
    t = RingTable([[cell(3)[0] + 0.02, cell(3)[1] + 0.012], [cell(5)[0] - 0.03, cell(5)[1]]])
    out = t.ring_to_cell_obs(cell=3)
    assert out['status'] == 'placed' and out['cell'] == 3
    assert t.off(0, 3) < 0.004 and t.moved == {0}


def test_a_close_on_nothing_stops_not_held_and_goes_home():
    start = [cell(7)[0] - 0.03, cell(7)[1] - 0.03]
    t = RingTable([start], grip_m=0.0)
    out = t.ring_to_cell_obs()
    assert out['status'] == 'not_held', out
    assert not t.moved and np.allclose(t.rings[0], start) and _home(t)


def test_hand_over_the_board_is_cleared_before_reading():
    start = [cell(7)[0] - 0.02, cell(7)[1] - 0.02]
    t = RingTable([start], right_at=[0.05, -0.05, 0.80])
    assert t._read() is None
    out = t.ring_to_cell_obs()
    assert out['status'] == 'placed' and out['cleared'] and out['cleared'][0]['arm'] == 'right'
    assert t.off(0, 7) < 0.004


def test_board_not_seen_stops_before_touching_anything():
    t = RingTable([[0.0, -0.04]], seen=False)
    out = t.ring_to_cell_obs()
    assert out['status'] == 'board_not_seen' and not t.moved


def test_no_ring_on_the_board_returns_without_moving():
    t = RingTable([(-0.10, -0.25)])
    assert t.ring_to_cell_obs()['status'] == 'no_ring_on_board' and not t.moved


def test_choose_statuses():
    r = reading([[cell(7)[0] + 0.02, cell(7)[1]]], [cell(4)])['ttt']
    assert rt.choose(r, cell=4) == 'no_ring_near_cell' or rt.choose(r, cell=4) == 'cell_taken'
    assert rt.choose(r, cell=0) == 'no_ring_near_cell'
    ring, k = rt.choose(r)
    assert k == 7
    r2 = reading([[cell(7)[0] + 0.02, cell(7)[1]]], [cell(7)])['ttt']
    ring, k = rt.choose(r2)
    assert k != 7  # the cross holds cell 7: the nearest free cell


def test_bad_cell_is_refused():
    with pytest.raises(ValueError):
        RingTable([[0.0, -0.04]]).ring_to_cell_obs(cell=9)


def test_too_few_rows_ends_budget_exhausted():
    t = RingTable([[cell(7)[0] - 0.03, cell(7)[1] - 0.03]], rows=40)
    assert t.ring_to_cell_obs()['status'] == 'budget_exhausted'


def test_ring_skill_is_registered_observed_only_without_sim_truth():
    from oeh_policy import rescue_locate, rescue_skills
    observed = {'advisory': True, 'lock_mode': 'advise', 'observed_only': True}
    review = {'rescue_cell': True, 'guard': {'hold_grip': True, 'even_eef': True}, 'takeover_program': observed}
    spec = {'enabled': True, 'primitives': ['locate', 'ring_to_cell_obs'], 'truth_in_cell': False, 'model_cells': True,
            'locate': {'provider': 'perception', 'socket': '/tmp/x.sock', 'prime_label': 'board'}}
    out = rescue_skills.validate_rescue_skills(spec, review)
    with pytest.raises(ValueError, match='need locate'):
        rescue_skills.validate_rescue_skills({k: v for k, v in spec.items() if k != 'locate'} | {'primitives': ['ring_to_cell_obs']}, review)
    text = rescue_skills.tool_text({'review': {'rescue_skills': out, 'takeover_program': observed}})
    assert 'api.ring_to_cell_obs(' in text and "api.locate('board')" in text
    assert 'ttt' in rescue_locate.READING_MORE
    assert rescue_skills.cell_row_limit({'review': {'rescue_skills': out}}, 100)[0] == rt.SKILL_ROWS
    assert LIMITS['correction_max_steps'] == 5
