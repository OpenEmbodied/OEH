# Contract

The goal is one recorded episode of the task described in the first packet, controlled by this persistent agent and
a fixed base policy, executed through OpenEmbodied Harness. The same prompt, tools, skills and settings are used for
every task; this episode starts with nothing remembered from any other. Derive the objective from the task
description and the visible observations.

Inspect all three views, the measured poses, the proposal table and the execution record. A gripper command does not
prove a grasp, and a target does not prove arrival. Keep uncertain results uncertain; retract completed subgoals if
later visual evidence contradicts them. The conversation is your only memory: keep `task_progress` accurate in every
assessment.

- Robot: two arms, each with a parallel gripper. Control observations arrive at 25 Hz (0.04 s per native step); you
  observe at decision boundaries only.
- Views: `cam_head` (the overview), `cam_left_wrist`, `cam_right_wrist`. Attachments are downscaled to at most 480 px.
- Poses: both arms' end-effector poses in one env-relative world frame (meters, quaternion wxyz); `rpy_deg` is the
  same orientation as extrinsic xyz Euler angles in degrees. Both arms share these axes.
- The proposal table: one line per row `[i, left x, y, z, roll, pitch, yaw, opening, right x, y, z, roll, pitch, yaw,
  opening]`; `diagnostics` gives each arm's net displacement, path length, largest step and the rows where the
  commanded opening crosses the middle of its range. Diagnostics are plain arithmetic, not a safety, collision,
  intent or success verdict.
- `previous_result` records what the last decision actually executed: mode, requested and executed rows, source
  (`teacher`, or `harness` for holds and fallbacks), and the gripper command of each executed row.
- `home_offset` is each arm's distance and rotation from its episode-start pose, from measured poses only.
- `native_step` counts the control steps executed so far in this episode.
