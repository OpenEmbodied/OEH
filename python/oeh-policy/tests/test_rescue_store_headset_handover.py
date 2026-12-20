"""headset_hang_obs from real headphone hand-overs (rsi-round fixtures, round 6).

Each rsi_input is the public observation at a recorded hand-over of the headphones at the stand (takeover-001): the left hand's measured
orientation and gripper opening. The kinematic stand of test_rescue_store goes under that hand (the band over the cradle as the fake places
it), so the skill starts from the captured wrist: its turns about the vertical are commanded from the real hand's orientation and must be
reached within the arm's limits. Without fixtures (plain pytest, CI) they run on the synthetic input of the `rsi_input` fixture below.
Round 6 change: a stop with the side view's band top HANG_PROPPED_M or more over the cradle is turned either way and lowered again before
the release (failures H2/H10, round 5 rnd g0); a band resting low is let go as before (round 5 std g1, a success).
"""
import numpy as np
import pytest

from oeh_policy import rescue_store as rs
from oeh_policy.sim_truth import TCP_OFFSET
from test_rescue_store import FAKE_WRIST_SHIFT_M, Propped

@pytest.fixture
def rsi_input(tmp_path):
    """Without fixtures (plain pytest, CI) the tests run on one synthetic input of the fixtures' shape: both hands' poses and gripper
    openings as recorded at round 6's random g0 headset hand-over (row 86), the same frame as history. The rsi-round runner
    (scripts/cpu_pytest.py) parametrizes `rsi_input` directly, which overrides this fixture."""
    def stored(name, values):
        path = tmp_path / f'{name}.npy'
        np.save(path, np.asarray(values, dtype=float))
        return {'label': f'obs/state/{name}', 'path': str(path)}
    files = [stored('left_ee_pose', [-0.32616, -0.17298, 1.01236, 0.46941, -0.32343, -0.03603, 0.82082]),
             stored('left_ee_joint_state', [0.36895]),
             stored('right_ee_pose', [0.3005, -0.3523, 0.9215, 0.7072, 0.0, 0.0, -0.707]),
             stored('right_ee_joint_state', [1.0])]
    return {'handover_observation': {'index': 86, 'files': files}, 'history_observations': [{'index': 85, 'files': files}]}


def _state(rsi_input, label):
    item = next(f for f in rsi_input['handover_observation']['files'] if f['label'] == f'obs/state/{label}')
    return np.load(item['path'])


def _placed(rsi_input, **kw):
    """The fake stand with the left hand at the captured orientation and opening (its tool centre where the fake puts the band)."""
    api = Propped(across=-0.03, height=0.035, **kw)  # the tool centre 1 cm clear of the table rule (the fake's default sits on it)
    pose = _state(rsi_input, 'left_ee_pose')
    quat = np.asarray(pose[3:7], dtype=float)
    tcp = api._tcp_of('left')
    api.eef['left'].update(position=(tcp - rs._rot(quat) @ np.asarray(TCP_OFFSET)).tolist(), quaternion_wxyz=quat.tolist(),
                           gripper_opening=float(_state(rsi_input, 'left_ee_joint_state')[0]))
    api.h0 = api._heading()
    return api


def test_the_handover_shows_the_headphones_held_in_the_left_hand(rsi_input):
    assert rs.HELD_OPENING < float(_state(rsi_input, 'left_ee_joint_state')[0]) <= rs.HOLD_OPENING
    assert float(_state(rsi_input, 'right_ee_joint_state')[0]) > 0.5  # the right hand open: the side view is used
    assert len(rsi_input['history_observations']) >= 1


def test_propped_from_the_captured_hold_it_is_turned_until_it_rests_and_hung(rsi_input, monkeypatch):
    monkeypatch.setattr(rs, 'HANG_PROPPED_HAND_M', FAKE_WRIST_SHIFT_M)
    for free_deg in rs.HANG_TWISTS_DEG:
        api = _placed(rsi_input, free_deg=free_deg)
        out = api.headset_hang_obs()
        kept = [t for t in out['twists'] if t.get('kept')]
        assert out['status'] == 'on_stand' and api.hung, out
        assert len(kept) == 1 and kept[0]['turned'] and kept[0]['turn_deg'] == free_deg, out['twists']
        assert out['rows'] <= rs.HANG_ROWS


def test_resting_low_from_the_captured_hold_it_is_let_go_unturned(rsi_input, monkeypatch):
    monkeypatch.setattr(rs, 'HANG_PROPPED_HAND_M', FAKE_WRIST_SHIFT_M)
    api = _placed(rsi_input, prop=0.0)
    out = api.headset_hang_obs()
    assert out['status'] == 'on_stand' and api.hung and 'twists' not in out, out
