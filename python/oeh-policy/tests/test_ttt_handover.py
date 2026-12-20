"""The board locate and ring_to_cell_obs from real round-0 Review takeovers (rsi-round fixtures, play_tic_tac_toe round 1).

Each rsi_input is the public observation at a round-0 takeover (ladder-L3LR-ttt-r0: failures l1, l2 as fixtures, success l0 as regression;
built with --window 0, the frames before a takeover keep no images under the retained-evidence policy): the head image and both arms'
measured poses. The board must read where every episode puts it (the scene is the same in every layout: board at (0, -0.075), turned 0),
or a hand is low in front of it (4 of 11 takeovers), and then the skill must send that hand home before it reads. The skill then runs on the kinematic table of
test_rescue_ttt with the rings and crosses read from the newest frame that shows the board and the arms where the handover frame has them:
it must leave every ring on the board within CENTRE_OK of a cell's centre, or return one of its no-move statuses. Without fixtures (unit run)
the two tests run on a synthetic input from the `rsi_input` fixture below (a board read with a ring 3.6 cm off a cell), and a third test runs
them on a synthetic hand low over a board it hides; the rsi-round runner (scripts/cpu_pytest.py) parametrizes `rsi_input` directly, which
overrides that fixture."""
import math

import cv2
import numpy as np
import pytest

from oeh_policy import rescue_ttt as rt
from oeh_policy.perception import ttt_locate as tl
from test_rescue_ttt import RingTable, cell
from test_ttt_locate import render

BOARD = (0.0, -0.075)
HEAD = 'obs/vision/cam_head/color'


def _file(obs, label):
    return next((f['path'] for f in obs['files'] if f['label'] == label), None)


def _image(path):
    """A stored head image: PNG (RGB as captured) or .npy."""
    if str(path).endswith('.png'):
        return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    return np.load(path)


def _frames(rsi_input):
    obs = [rsi_input['handover_observation']] + list(reversed(rsi_input.get('history_observations', [])))
    return [(o['index'], _file(o, HEAD)) for o in obs if _file(o, HEAD)]


def _reads(rsi_input):
    out = []
    for index, path in _frames(rsi_input):
        r = tl.read_board(_image(path))
        if r is not None:
            out.append((index, r))
    return out


def _place_arms(t, rsi_input):
    h = rsi_input['handover_observation']
    for arm in ('left', 'right'):
        pose = np.load(_file(h, f'obs/state/{arm}_ee_pose'))
        t.eef[arm]['position'], t.eef[arm]['quaternion_wxyz'] = pose[:3].tolist(), pose[3:7].tolist()


def _synthetic_input(kind, tmp_path):
    """A public input shaped like an rsi-round fixture (head image and both arms' measured poses), built from a synthetic head image."""
    ring = [cell(7)[0] + 0.03, cell(7)[1] + 0.02]  # 3.6 cm off the far-middle cell, as OpenWAM let the first ring go in round 0
    if kind == 'board_read_ring_off':
        image, t = render(rings_board=[ring]), RingTable([])
    else:  # the right hand low over the board (tool centre 0.83, as in the round-0 frames without a board read) hides it
        image, t = render(board=False), RingTable([], right_at=[0.0, -0.075, 0.83])
    files = [{'label': HEAD, 'path': str(tmp_path / f'{kind}-head.npy')}]
    np.save(files[0]['path'], image)
    for arm in ('left', 'right'):
        path = tmp_path / f'{kind}-{arm}_ee_pose.npy'
        np.save(path, np.array(list(t.eef[arm]['position']) + list(t.eef[arm]['quaternion_wxyz']), dtype=float))
        files.append({'label': f'obs/state/{arm}_ee_pose', 'path': str(path)})
    return {'handover_observation': {'index': 0, 'files': files}, 'history_observations': []}


@pytest.fixture
def rsi_input(tmp_path):
    """Used only when no rsi-round input is supplied (plain pytest / CI); the runner's direct parametrization of rsi_input overrides it."""
    return _synthetic_input('board_read_ring_off', tmp_path)


def test_the_board_reads_where_it_stands_or_a_low_hand_hides_it(rsi_input):
    reads = _reads(rsi_input)
    if not reads:  # round 0: every handover frame without a board read has a hand low (tool centre 0.80-0.83) in front of the board
        t = RingTable([])
        _place_arms(t, rsi_input)
        low = [a for a in ('left', 'right') if t.tcp(a)[2] < 0.90]
        assert low, 'board not read with both hands up'
        out = t.ring_to_cell_obs()  # the skill sends the hands home before it reads
        assert out['status'] == 'no_ring_on_board' and {c['arm'] for c in out['cleared']} >= set(low), out
        return
    for index, r in reads:
        b = r['ttt']['board']
        assert math.dist(b['center'], BOARD) < 0.005 and abs(b['yaw_deg']) < 1.5, (index, b)
        for p in r['ttt']['rings'] + r['ttt']['crosses']:
            if p['on_board']:
                assert 0 <= p['cell'] <= 8 and 0 <= p['offset_m'] < 0.08, (index, p)


def test_from_the_read_board_the_skill_leaves_every_ring_on_a_cell_centre(rsi_input):
    reads = _reads(rsi_input)
    if not reads:
        return  # covered above: the hands are cleared first
    index, r = reads[0]  # the newest frame showing the board
    rings = [p['xy'] for p in r['ttt']['rings']]
    crosses = [p['xy'] for p in r['ttt']['crosses'] if p['on_board']]
    t = RingTable(rings, crosses=crosses)
    _place_arms(t, rsi_input)
    on = [i for i, p in enumerate(r['ttt']['rings']) if p['on_board']]
    out = t.ring_to_cell_obs()
    assert out['rows'] <= rt.SKILL_ROWS, out
    if not on:
        assert out['status'] == 'no_ring_on_board', out
        return
    assert out['status'] in ('placed', 'already_centred'), (index, out)
    cells = tl.cell_centres(np.array(BOARD), 0.0)
    off = lambda i: min(math.dist(t.rings[i], c) for c in cells)
    if out['status'] == 'already_centred':
        assert not t.moved and all(off(i) <= rt.CENTRE_OK + 1e-6 for i in on), (index, out)
    else:
        assert t.moved and all(off(i) <= rt.CENTRE_OK for i in t.moved), (index, [off(i) for i in t.moved], out)


def test_a_hand_low_over_the_board_is_sent_home_before_the_read(tmp_path):
    """The synthetic no-board-read input (both tests above, the branch real round-0 fixtures reach in 4 of 11 takeovers)."""
    hidden = _synthetic_input('hand_low_hides_board', tmp_path)
    test_the_board_reads_where_it_stands_or_a_low_hand_hides_it(hidden)
    test_from_the_read_board_the_skill_leaves_every_ring_on_a_cell_centre(hidden)
