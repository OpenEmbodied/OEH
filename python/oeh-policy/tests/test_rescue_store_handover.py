"""rack_insert_obs from real rack hand-overs (rsi-round fixtures, round 5).

Each rsi_input is the public observation at a recorded rack-insert hand-over: the right hand's measured pose and gripper opening. The
kinematic rack of test_rescue_store goes under that hand (wall tops at the measured height, slot across the fingers), so the hold the skill
starts from is the captured one. Without fixtures (plain pytest, CI) they run on the synthetic input of the `rsi_input` fixture below.
Round 5 change: on the slot floor one short step stops the descent, also when the laptop gives in the grip (round 4 rnd g1).
Round 7 changes: a laptop set on a wall top is not pressed on (round 6 rnd g0); the wrist view places the rack across the slot.
"""
import numpy as np
import pytest

from oeh_policy import rescue_store as rs
from test_rescue_store import Rack

HOLDING_OPENING = 0.05  # an observed opening over this under a close command is a held laptop (the gripper reading is the command otherwise)


@pytest.fixture
def rsi_input(tmp_path):
    """Without fixtures (plain pytest, CI) the tests run on one synthetic input of the fixtures' shape: the right hand's pose and gripper
    opening as recorded at round 6's random g0 rack hand-over (row 568), the frame before it as history. The rsi-round runner
    (scripts/cpu_pytest.py) parametrizes `rsi_input` directly, which overrides this fixture."""
    def stored(name, values):
        path = tmp_path / f'{name}.npy'
        np.save(path, np.asarray(values, dtype=float))
        return {'label': f'obs/state/{name}', 'path': str(path)}
    files = [stored('right_ee_pose', [0.33366, -0.17364, 1.09618, 0.49906, -0.45132, 0.47111, 0.57035]),
             stored('right_ee_joint_state', [0.11908]),
             stored('left_ee_pose', [-0.30039, -0.35014, 0.92213, 0.70772, 0.00331, 0.00063, 0.70648]),
             stored('left_ee_joint_state', [0.99972])]
    return {'handover_observation': {'index': 568, 'files': files}, 'history_observations': [{'index': 552, 'files': files}]}


def _state(rsi_input, label):
    item = next(f for f in rsi_input['handover_observation']['files'] if f['label'] == f'obs/state/{label}')
    return np.load(item['path'])


def _hand(rsi_input):
    pose = _state(rsi_input, 'right_ee_pose')
    return {'position': pose[:3].tolist(), 'quaternion_wxyz': pose[3:7].tolist()}


def test_the_handover_shows_the_laptop_held_in_the_right_hand(rsi_input):
    assert float(_state(rsi_input, 'right_ee_joint_state')[0]) > HOLDING_OPENING
    assert len(rsi_input['history_observations']) >= 1


@pytest.mark.parametrize('gives', [False, True], ids=['rigid', 'gives'])
def test_from_the_captured_hold_it_is_stored_and_the_descent_stops_on_the_floor(rsi_input, gives):
    api = Rack(in_hand_deg=2.0, gives=gives, hand=_hand(rsi_input))
    out = api.rack_insert_obs()
    assert out['status'] == 'stored', out
    assert api.result == 'standing'
    assert out['descents'][-1]['stopped'] == 'contact', out['descents']
    assert out['stop_over_tops_m'] > rs.DEEPEST_TCP_M + 0.01
    assert api.pushed_m <= rs.STEP_M + 1e-6, api.pushed_m
    assert all(label != 'truth' for label, _ in api.reads)


def test_from_the_captured_hold_a_laptop_set_on_a_wall_top_is_not_pressed_on(rsi_input):
    """Round 7 (class L3, round 6 random g0): the plate 5 mm off the fingers' middle lands on a wall top at the first descent. Each landing is
    left after at most two steps of one primitive, the target never further under the hand than a step and the wall's stop margin."""
    api = Rack(in_hand_deg=2.0, in_hand_across=0.005, hand=_hand(rsi_input))
    out = api.rack_insert_obs()
    walls = [d for d in out['descents'] if d['stopped'] == 'held_up']
    assert walls and walls[0]['over_tops_m'] > rs.SEATED_MAX_M, out['descents']
    assert api.wall_rows <= 4 * len(walls), (api.wall_rows, out['descents'])
    assert api.wall_under_m < rs.STEP_M + rs.WALL_SHORT_M, api.wall_under_m
    assert out['status'] == 'stored', out
    assert all(label != 'truth' for label, _ in api.reads)


def test_from_the_captured_hold_a_rack_read_7_mm_off_across_is_placed_by_the_wrists_reading(rsi_input):
    """Round 7 (class R1, out-ht13): the head camera's rack reading 7 mm off across the slot, as on random g0; the wrist view's reading of the
    rack's base edges moves the slot's middle and the laptop goes straight in. With the head reading alone the kinematic rack is reached
    only through wall tops and the search across, or not at all (the real one went down outside a wall: the fake has no outside)."""
    head_only = Rack(in_hand_deg=2.0, hand=_hand(rsi_input))
    head_only.read_pos_error = 0.007 * head_only._slot_axes()[1][:2]
    before = head_only.rack_insert_obs()
    assert before['status'] != 'stored' or any(d['stopped'] == 'held_up' for d in before['descents']), before
    api = Rack(in_hand_deg=2.0, hand=_hand(rsi_input), wrist_places=True)
    api.read_pos_error = 0.007 * api._slot_axes()[1][:2]
    out = api.rack_insert_obs()
    assert out['status'] == 'stored' and api.result == 'standing', out
    assert out['rack_wrist'][-1]['across_m'] == pytest.approx(-0.007, abs=5e-4)
    assert [d['stopped'] for d in out['descents']] == ['contact'], out['descents']
    assert all(label != 'truth' for label, _ in api.reads)
