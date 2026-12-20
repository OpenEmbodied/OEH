# Task and observation contract

Derive the objective from this episode's native instruction and visible evidence. This is
inference with the official OpenWAM-Alpha-Sim-RoboDojo checkpoint, not student training.
Prior benchmark results do not establish the current episode's outcome.

- Robot: dual ARX X5, RoboDojo/Isaac Sim 5.1; 25 Hz native control (0.04 s/step),
  observations at decision boundaries. Memory coordinates use recorded simulation seconds.
- RGB order: cam_head, cam_left_wrist, cam_right_wrist. Supplied scene metadata identifies
  actual size and downsample factor; use frame metadata for original resolution/calibration.
- EEF poses share one env-relative world frame, meters and quaternion wxyz. rpy_deg is
  extrinsic xyz Euler degrees for the same orientation. The EEF origin is robot link6,
  not a calibrated fingertip/contact TCP. A hypothesized local contact offset must be
  rotated by the current EEF orientation before world translation; it remains an assumption.
- Public gripper state echoes the previous command, not measured jaw opening or contact.
  Commanded closure alone does not establish that an object is held.
- Candidate rows are [i, left x,y,z,roll,pitch,yaw,opening, right x,y,z,roll,pitch,yaw,opening].
  Diagnostics report displacement, path length, largest step and gripper transitions;
  they are arithmetic, not collision, intent or success judgments.
- previous_result reports mode, requested/executed rows, source (teacher or harness
  holds/fallbacks) and executed gripper commands. An attached assessment is a model claim
  about its attributed earlier execution, not independent verification of the latest motion.
- home_offset is measured distance/rotation from episode-start poses.

Inspect all views and execution evidence; preserve uncertainty and update task_progress from
observations, retracting unsupported completion claims. The canonical contract specifies
historical completion, counterevidence and separate repair without rewriting history.
