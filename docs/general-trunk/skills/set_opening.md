# set_opening

## Name and family
`api.set_opening(arm, command, rows=1)`: send one gripper command. Family F2 (grasp and hold).

## When to use
To open, to close, or to hold a gripper at a chosen opening: a partial opening before an approach between things, a
firm close on something, a full release.

## Arguments
`arm`: `left` or `right`. `command`: a number from 0 (fully closed) to 1 (fully open), chosen by the model. `rows`:
the rows the command is sent for.

## Observable return
`{rows, refused}`. Afterwards `api.state()` shows the command under `gripper_command` and the environment's reported
gripper value under `gripper_state`.

## Self-check
The command is what was sent; it proves no grasp and no release. Hold a few rows, read the state, and judge the
result from the next packet's views (does the thing move with the fingers, did it stay where it was put).

## Known failures and the way out
A command outside 0..1 is refused. A close on nothing and a close on something look the same in the command; do not
infer a grasp from it.

## Constants
`profile.OPEN`, `profile.CLOSED`, `limits.correction_max_steps`.
