# hold

## Name and family
`api.hold(n=1)`: hold both arms still for `n` rows. Family F8 (waiting).

## When to use
To let a gripper command take effect, to let something settle, or to wait for something else in the scene to finish,
before reading the state again.

## Arguments
`n`: the rows to hold, chosen by the model, at most the correction step limit per call.

## Observable return
`{status, executed_rows, native_step, state, physical_effect_verified: false}` after the rows have run.

## Self-check
Read `state` in the return; what the wait achieved in the scene shows only in the next packet's views.

## Known failures and the way out
More rows than the limit or than the program has left are refused. Holding costs steps of the episode: wait no longer
than the observation requires.

## Constants
`limits.correction_max_steps`.
