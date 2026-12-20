"""The board locate (perception/ttt_locate.py) on synthetic head images: the scene drawn through the public head camera (pose_geometry.head_view)
in the colours round-0 frames show (ladder-L3LR-ttt-r0 step 0: board RGB about (31, 30, 30), grid lines (210, 211, 93), rings (137, 134, 45),
table (142, 85, 60)). Top faces only: a ring's top at PIECE_TOP_*, the board's at BOARD_TOP, the table's at TABLE_Z. No round-0 frame is
committed; the level-1 fixture check reads the real handover frames."""
import math

import numpy as np
import pytest

from oeh_policy.perception import pose_geometry as geo
from oeh_policy.perception import ttt_locate as tl

BOARD = np.array([0.0, -0.075])
TABLE_RGB, BOARD_RGB, LINE_RGB, GOLD_RGB = (142, 85, 60), (31, 30, 30), (210, 211, 93), (137, 134, 45)
CELLS = tl.cell_centres(BOARD, 0.0)


def render(rings_board=(), rings_table=(), crosses_board=(), board=True, yaw_deg=0.0, center=BOARD):
    view = geo.head_view()
    h, w = geo.SHAPE
    cols, rows = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    local = np.stack([(cols - view.cx) / view.focal, -(rows - view.cy) / view.focal, -np.ones_like(cols)], axis=-1)
    d = local @ view.rot.T

    def hit(z):
        t = (z - view.pos[2]) / d[..., 2]
        return view.pos[0] + d[..., 0] * t, view.pos[1] + d[..., 1] * t

    img = np.zeros((h, w, 3), np.uint8)
    img[:] = TABLE_RGB
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    if board:
        x, y = hit(tl.BOARD_TOP)
        lx, ly = c * (x - center[0]) + s * (y - center[1]), -s * (x - center[0]) + c * (y - center[1])
        inside = (np.abs(lx) < tl.BOARD_SIDE / 2) & (np.abs(ly) < tl.BOARD_SIDE / 2)
        img[inside] = BOARD_RGB
        line = inside & ((np.abs(np.abs(lx) - tl.LINE_AT) < 0.0045) | (np.abs(np.abs(ly) - tl.LINE_AT) < 0.0045))
        img[line] = LINE_RGB
    for z, rings in ((tl.PIECE_TOP_TABLE, rings_table), (tl.PIECE_TOP_BOARD, rings_board)):
        x, y = hit(z)
        for r in rings:
            rr = np.hypot(x - r[0], y - r[1])
            img[(rr > 0.0105) & (rr < 0.025)] = GOLD_RGB
    x, y = hit(tl.PIECE_TOP_BOARD)
    for p in crosses_board:
        u, v = x - p[0], y - p[1]
        a, b = (u + v) / math.sqrt(2), (u - v) / math.sqrt(2)
        bar = lambda m, n: (np.abs(m) < 0.025) & (np.abs(n) < 0.007)
        img[bar(a, b) | bar(b, a)] = GOLD_RGB
    return img


def _near(pieces, xy, tol):
    return [p for p in pieces if math.dist(p['xy'], xy) < tol]


def test_reads_the_board_its_centre_and_heading():
    out = tl.read_board(render())
    assert out is not None
    b = out['ttt']['board']
    assert math.dist(b['center'], BOARD) < 0.003 and abs(b['yaw_deg']) < 1.0
    assert tl.SIDE_OK[0] < b['side_m'] < tl.SIDE_OK[1]
    assert [c['index'] for c in out['ttt']['cells']] == list(range(9)) and not out['ttt']['rings'] and not out['ttt']['crosses']


def test_a_ring_4_cm_off_the_far_middle_cell_reads_its_offset():
    ring = (CELLS[7][0] - 0.030, CELLS[7][1] - 0.031)
    out = tl.read_board(render(rings_board=[ring]))
    rings = out['ttt']['rings']
    assert len(rings) == 1 and rings[0]['on_board']
    assert math.dist(rings[0]['xy'], ring) < 0.003
    assert rings[0]['cell'] in (3, 4, 6, 7)
    true_off = min(math.dist(ring, c) for c in CELLS)
    assert abs(rings[0]['offset_m'] - true_off) < 0.003


def test_a_centred_ring_and_a_cross_are_told_apart():
    out = tl.read_board(render(rings_board=[CELLS[4]], crosses_board=[CELLS[8]]))
    t = out['ttt']
    assert len(t['rings']) == 1 and t['rings'][0]['cell'] == 4 and t['rings'][0]['offset_m'] < 0.003
    assert len(t['crosses']) == 1 and t['crosses'][0]['cell'] == 8
    assert t['cells'][4]['piece'] == 'ring' and t['cells'][8]['piece'] == 'cross' and t['cells'][0]['piece'] is None


def test_a_ring_on_a_grid_line_stays_one_ring():
    ring = (BOARD[0] + tl.LINE_AT, CELLS[7][1])
    out = tl.read_board(render(rings_board=[ring]))
    rings = out['ttt']['rings']
    assert len(rings) == 1 and math.dist(rings[0]['xy'], ring) < 0.004 and not out['ttt']['crosses']


def test_supply_rings_on_the_table_are_off_the_board_at_table_height():
    supply = [(-0.2, -0.25), (-0.1, -0.25), (0.0, -0.25), (0.1, -0.25), (0.2, -0.25)]
    out = tl.read_board(render(rings_table=supply))
    rings = out['ttt']['rings']
    assert len(rings) == 5 and not any(r['on_board'] for r in rings)
    for s in supply:
        assert len(_near(rings, s, 0.004)) == 1


def test_a_board_turned_3_degrees_is_read_turned():
    out = tl.read_board(render(yaw_deg=3.0))
    assert out is not None and abs(abs(out['ttt']['board']['yaw_deg']) - 3.0) < 1.0


def test_no_board_no_reading():
    assert tl.read_board(render(board=False)) is None


def test_locator_reads_only_the_board_label_from_the_head_image():
    loc = tl.TttLocator()
    loc.observe(0, {}, {'cam_head': render(rings_board=[CELLS[1]])})
    assert loc.locate('mug') is None and 'board' in loc.detail['note']
    out = loc.locate('board')
    assert out['views'] == ['cam_head'] and out['ttt']['rings'][0]['cell'] == 1
    loc.observe(1, {}, {})
    assert loc.locate('board') is None and loc.detail['note'] == 'no head image'


def test_service_answers_board_reads_from_the_request_image():
    from oeh_policy.perception import locate_service as core, ttt_locate_service as svc
    episodes = core.Episodes(tl.TttLocator)
    params = {'attempt': '/root/wrs/oeh-campaign/campaign/x/robodojo/play_tic_tac_toe__standard__g0__l7/attempts/a', 't': 95,
              'label': 'board', 'cameras': None, 'near': None, 'crops': False}
    image = render(rings_board=[(CELLS[7][0] - 0.02, CELLS[7][1] - 0.02)])
    reading, detail = svc.answer(episodes, params, {'vision': {'cam_head': {'color': image}}, 'state': {}})
    assert reading['ttt']['rings'][0]['cell'] == 7 and 0.02 < reading['ttt']['rings'][0]['offset_m'] < 0.035
    assert detail['camera'] == 'cam_head' and 'seconds' in detail
    reading, detail = svc.answer(episodes, dict(params, label='mug'), {'vision': {'cam_head': {'color': image}}, 'state': {}})
    assert reading is None
