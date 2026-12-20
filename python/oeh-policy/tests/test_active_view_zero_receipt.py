"""Zero executed rows cannot become a failure to reach an unexecuted target."""
import numpy as np
import pytest

from oeh_policy import active_view as view
from test_active_view import plan_fixture


@pytest.mark.asyncio
async def test_zero_execution_tracks_actual_offered_start_and_stays_consumed(tmp_path, config, observation, backend):
    runtime, packet, reply, action = await plan_fixture(tmp_path, config, observation, backend)
    plan = runtime.view_plans[reply['plan_id']]
    # A permitted hold drift makes the old query pose an inaccurate reference.
    runtime.observation['state']['right_ee_pose'][0] += .001
    rows = view.admit_rows(runtime, action, None)
    view.offered(runtime, action, rows)
    offered_pose = np.array(plan['submitted_start_state']['right_ee_pose'])
    assert np.linalg.norm(offered_pose[:3]-plan['state']['right_ee_pose'][:3]) > .0009
    assert (np.linalg.norm(np.array(rows[0]['right_ee_pose'][:3])-offered_pose[:3]) > 0 or
            view.angle_between(rows[0]['right_ee_pose'][3:], offered_pose[3:]) > 0)
    view.receipt(runtime, action, {'executed_steps': 0})
    for calibration in runtime.stmem_camera_metadata.values():
        calibration['capture_sequence'] += 1
    result = view.observation_result(runtime)
    assert result['executed_steps'] == 0 and result['execution'] == 'partial'
    assert result['tracking_error_m'] == pytest.approx(0)
    assert result['tracking_error_rad'] == pytest.approx(0)
    assert result['accuracy_improvement'] is None
    assert runtime.view_motion_reserved == 0
    with pytest.raises(ValueError, match='consumed'):
        view.admit_rows(runtime, action, None)
    # Do not report a second receipt or replay zero-delivery motion.
    assert view.observation_result(runtime) is None
