"""Public clock transport is declared and validated, never an oracle bypass."""
import json

import numpy as np
import pytest

from oeh_eval.direct_bridge import BridgeLog, CAMERAS, STATE_FIELDS


def observation():
    return {'vision': {c: {'color': np.zeros((4, 6, 3), dtype=np.uint8)} for c in CAMERAS},
            'state': {k: np.zeros(7 if k.endswith('_pose') else 1) for k in STATE_FIELDS},
            'simulation_clock': {'schema': 'oeh.simulation-clock.v1', 'source': 'robodojo.physics_counter',
                'epoch': 'episode', 'origin_tick': 5, 'physics_tick': 10, 'physics_dt_s': .004, 'sim_time_s': .02}}


def test_declared_clock_has_matching_descriptor_and_forbidden_fields_still_fail(tmp_path):
    log = BridgeLog(tmp_path / 'events.jsonl', {'vision', 'state', 'simulation_clock'})
    try:
        projected = log.observation(observation())
        # The log opens with the evidence_policy row (retained evidence); the first observation follows.
        row = next(r for r in map(json.loads, log.path.read_text().splitlines()) if r['kind'] == 'observation')
        assert 'simulation_clock' in row['payload']['descriptor']
        assert projected['simulation_clock']['sim_time_s'] == .02
        with pytest.raises(ValueError, match='evaluator-only'):
            log.observation({**observation(), 'success': True})
        with pytest.raises(ValueError, match='disagree'):
            obs = observation()
            obs['simulation_clock']['sim_time_s'] = 999.
            log.observation(obs)
    finally:
        log.writers.shutdown()


def test_undeclared_memory_clock_fails_at_boundary_not_at_episode_end(tmp_path):
    log = BridgeLog(tmp_path / 'events.jsonl', {'vision', 'state'}, stmem_calibration=True)
    try:
        with pytest.raises(ValueError, match='compile a new lock'):
            log.observation(observation())
    finally:
        log.writers.shutdown()
