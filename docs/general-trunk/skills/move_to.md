# move_to

## Name and family
`api.move_to(arm, pose, gripper='keep', path=None)`: move one arm's reported end-effector pose to an absolute target
of any distance. The general motion primitive; used under F2 (grasp and hold), F3 (align and insert), F4 (table
contact), F5 (pour), F6 (press) and F9 (recovery).

## When to use
The model has decided where one arm's end-effector should be (above something, at a place to release, back at its
start pose) and that place is farther than one correction reaches. The target comes from what the model saw in the
views, from `api.locate`, or from `api.state()`.

## Arguments
`arm`: `left` or `right`. `pose`: `{"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}` of the end-effector as
the environment reports and commands it; no offset to the fingertips is added. `gripper`: `keep`, `open` or `closed`
during the move. `path`: optional points `[x, y, z]` to pass through first, for a path around something. All given by
the model at run time.

## Observable return
`{reached, blocked, error: {position_m, rotation_rad}, pose, refused, rows, primitives}`. `reached`: the reported
pose is within the arrival fraction of the target. `blocked`: the arm stopped moving before it arrived. `refused`:
the host's reason when a step was refused. `pose`: where the arm is now.

## Self-check
`reached` and `error` are measured from the arm's own reported pose after the move. They say the arm is there, not
that the task advanced: look at the next packet's views, or ask `api.locate`.

## Known failures and the way out
Blocked (contact, a joint limit, an unreachable pose): `blocked: true` after two steps without motion; choose another
approach (a path point above, the other arm) or return. No gain: the chain ends when two steps come no nearer.
A step outside the workspace bounds or beyond the wrist-turn rule is refused: `refused` carries the reason and
nothing moved in that step. One call covers a bounded number of steps; for a longer way call again from where the arm is.

## Constants
`skills.STEP_FRACTION`, `skills.ARRIVE_FRACTION`, `skills.STILL_FRACTION`, `skills.BLOCKED_AFTER`,
`skills.NO_GAIN_AFTER`, `skills.MAX_PRIMITIVES`, `skills.MAX_WAYPOINTS`, `limits.correction_max_translation_m`,
`limits.correction_max_rotation_rad`, `limits.row_max_translation_m`, `limits.row_max_rotation_rad`,
`limits.correction_max_steps`, `guard.wrist_turn_deg`.
