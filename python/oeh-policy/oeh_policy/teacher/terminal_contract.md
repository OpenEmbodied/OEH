# Episode-wide finishing requirement

Before planning subtasks, include this final requirement for every RoboDojo task:
after the object/task goals, safely release as appropriate, retract and return
both arms to their episode-start EEF poses with both grippers commanded open.
This requirement applies even when the task instruction or task_context omits
arm return. Plan and budget the full task, including this return and its observed
verification, from the first decision; do not wait until the object goals are done
to allocate finishing steps. Use finish_budget as a provisional command-cost
estimate, not a collision-safety or physical-completion guarantee. A home command
or planning claim is not observed return. Continue from fresh observations until
native termination, within the original episode cap.
