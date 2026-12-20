# eef_target

## Name and family
`api.eef_target(arm, pose, gripper='keep')`: one row toward a nearby pose. A motion primitive under every family.

## When to use
For one small, exact step of one arm: a final approach, a slight lift, a nudge. For anything farther than the cell's
envelope use `move_to`.

## Arguments
`arm`: `left` or `right`. `pose`: `{"position": [x, y, z], "quaternion_wxyz": [w, x, y, z]}` of the reported
end-effector. `gripper`: `keep` (the last command as it was sent), `open` or `closed`. All given by the model.

## Observable return
After its row has run: `{status, executed_rows, native_step, state, physical_effect_verified: false}`; `state` is
`api.state()` on the newest observation.

## Self-check
Compare `state.eef[arm].position` with the target. The row moves at most one row's largest step, so arrival may take
several calls.

## Known failures and the way out
A target outside the cell's envelope or the workspace is refused and nothing moves (a `RuntimeError` in the program).
Use `move_to`, or end the program and let the base policy continue.

## Constants
`limits.correction_max_translation_m`, `limits.correction_max_rotation_rad`, `limits.row_max_translation_m`,
`limits.row_max_rotation_rad`, `profile.OPEN`, `profile.CLOSED`.
