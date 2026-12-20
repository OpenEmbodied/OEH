# state

## Name and family
`api.state()`: read the arms. Family F8 (in-episode notes and waiting) and a building block of every other family.

## When to use
Whenever a program needs to know where the arms are, what the grippers were last told, how many rows it has left, or
where the arms were at the start of the episode. Call it again after every motion: a commanded pose is not an arrival.

## Arguments
None.

## Observable return
`{native_step, eef: {left|right: {position, quaternion_wxyz, gripper_command, gripper_state}}, start_eef,
cell_start_eef, remaining_rows, scope}`. `position` (metres) and `quaternion_wxyz` are the end-effector pose the
environment reports, in the frame of the packet's poses. `gripper_command` is the last command sent (1 fully open, 0
fully closed). `gripper_state` is the gripper value the environment reports. `start_eef` is each arm's pose at the
episode's first observation; `cell_start_eef` is where the program began.

## Self-check
The read is the observation itself; nothing is inferred. It says nothing about objects, contact or the task.

## Known failures and the way out
It cannot fail. It can be misread: `gripper_state` is not a measured finger gap, and no threshold on it is stated
anywhere; whether something is held is judged from the next packet's views.

## Constants
`profile.OPEN`, `profile.CLOSED`.
