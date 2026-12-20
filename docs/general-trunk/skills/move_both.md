# move_both

## Name and family
`api.move_both(poses, gripper=None)`: move both arms' reported end-effector poses in the same rows. Used under F2
(two-arm holds and hand-overs) and F4 (two-arm contact).

## When to use
Both arms must move together: carrying one thing with two hands, keeping one arm clear while the other works without
spending the rows twice, a hand-over where both approach.

## Arguments
`poses`: `{"left": pose, "right": pose}` (one or both), each `{"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}`.
`gripper`: optional `{"left": "keep"|"open"|"closed", "right": ...}`. All given by the model at run time.

## Observable return
`{rows, primitives, refused, left: {reached, blocked, error, pose}, right: {...}}`, each arm as `move_to` reports it.

## Self-check
As `move_to`, per arm. An arm that has arrived holds where it is while the other continues.

## Known failures and the way out
As `move_to`, per arm: one arm blocked does not stop the other. If the two targets would cross the arms, the model
must order the moves itself (two `move_to` calls); no collision check exists between the arms.

## Constants
`skills.STEP_FRACTION`, `skills.ARRIVE_FRACTION`, `skills.STILL_FRACTION`, `skills.BLOCKED_AFTER`,
`skills.NO_GAIN_AFTER`, `skills.MAX_PRIMITIVES`, `limits.correction_max_translation_m`,
`limits.correction_max_rotation_rad`, `limits.row_max_translation_m`, `limits.row_max_rotation_rad`,
`limits.correction_max_steps`.
