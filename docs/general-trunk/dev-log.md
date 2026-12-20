# Development log of the general trunk

One entry per version, newest last. Each entry says what general component changed, on what evidence, what the panel
measured, and which tasks were involved. Nothing here comes from the simulator's ground truth, and no entry describes
how any one task should be done. Where a calibration scene uses ground truth, it has its own section in the entry.

## v0 (frozen 2026-11-16): the zero point

**Cut from** the integration branch at commit `6d5af7cd4`. Branch `exp/general-trunk`.

**What v0 is.** The review mode of the harness with everything chosen by task removed, and nothing added to make any
task go better. It is a baseline to measure from, not a tuned system. No panel has been run on it yet.

**Freeze.** v0 is the commit that adds this paragraph; its system configuration hash (review block and backend,
without a node's own addresses) is `399dda3695d13cd0d9744dab8257f4b623c828e74e9e1cb4b89c6c1d30ce6396`, printed in the
second line of every generated spec. The generality check passes all eight checks on it. It has not run online: if
the first online episode shows a defect of the mechanism (not of any task), the fix is a new version with its own
entry here, and v0's panel is run on that version. Off in v0 and waiting for their own verification: the robot camera
constants. Rulings of the rules' owner on the freeze: the inherited settings may stay, marked as such, and are re-set
before the first official submission; the evaluation side's one pre-episode comparison stays, as a listed exception;
the description table follows the environment's field.

**Correction to the freeze record (2026-11-16, documentation only; the code of v0 is unchanged).** The hash above is
the one a spec has when the description comes from the table (`--task-text shim`, the generator's default). A spec
whose description comes from the environment's own field (`--task-text observation`, which is how the panel runs on
the official simulator tree) has the system configuration hash
`6f256e8967934ea08a75efe5521b04a90a6416907fd1997840c5f007efe7f617`. The two specs differ in one field,
`review.task_text.source`, and in nothing else. **The panel on the official tree is recorded under the second hash.**

**Tests on Linux (2026-11-16, the frozen commit on the evaluation node).** Both suites pass once the test
environment matches what the tests assume: the evaluation suite's failures there all came from a fixture that pins
the compute host while the node's real GPU listing was on the path, and the policy suite's from two optional
packages not installed on the node; with those two things set right, nothing fails. No failure came from the code.
The one evaluation test that failed once on the development machine passes on the node.

**First online run (2026-11-16, the frozen commit, the official simulator tree, description from the environment).**
Two episodes, one each on two tasks of the development pool (`general_pickup`, `pour_by_language`), to check the
mechanism; the scores were not looked at. Both episodes ended normally and were sealed, with no error of the harness
and no failed model call.

- The first packet of each episode carried the task description and no short instruction, no step limit and no steps
  remaining; the description was the environment's text, the same as the record of the episode holds.
- The official episode loop ran to its end through the gateway that passes on the three official calls only (one
  episode of 48 control steps, one of 815).
- The base-model server answered every request that carried the fixed request id; every row was executed.
- The second episode's first model call held nothing of the first episode.
- In the longer episode the model wrote six programs (61 bounded steps in all), and `locate` was asked four times:
  three readings found the thing in one or two cameras, none had a position, as expected with the camera constants
  off.
- The longer episode took about 37 minutes for its 815 control steps, with 111 review packets and 169 model calls;
  two answers of the model were refused as invalid and corrected, and three times the harness held one step while
  the model was still answering. Reviewing every chunk is slow; that is measured here and is not changed in v0.

The sealed records of both episodes were afterwards re-checked by the facility line's script (branch
`exp/f11-official-sim-tree`, commit `4fa6cdaeb`), with no episode rerun: the description text, the first packet's
fields, the fixed request id, the fresh conversation, the six programs and the seals all pass, and of the four
`locate` requests three found the thing and all returned no position and no error.

Five of the six points show the mechanism working as designed. The sixth did not: the two refused answers, once
read, were one defect of the mechanism and of v0's own text (v0.1 below). As the freeze paragraph said, the fix is a
new version, and the panel that was to run on v0 runs on that version. The base policy alone runs none of the
changed code, so a baseline measured on v0's commit stands.

**Removed, relative to the review configurations on the integration branch.**

- Every text chosen by task: the per-task notes matched by a substring of the instruction (23 keys), the per-task
  evidence texts, the task context file of the shared prompt, and one task's protocol block.
- Every skill and locate service written for one task or around a shape, glyph or size library, and the data files
  made from task assets. The profile imports none of those modules; a test runs it in a fresh interpreter and checks.
- Two thresholds of the benchmark's own checks that the shared prompt, the guard and one limit of the review mode
  stated (how near the start pose counts as returned, and how open a gripper counts as open). Under the profile
  `home` goes to the recorded start pose itself and asks nothing of the grippers; open is the top of the command
  range and closed the bottom.
- The guard's switches that rested on those thresholds, on what ends an episode, or on one base model's measured
  grip commands in earlier rounds.
- Every read of the simulator: the truth channel, truth triggers, truth in a program, the score diagnostics record
  and its launch setting, and the simulator-side hook directory.
- The tool-centre offset that earlier work had measured from ground truth. `move_to` targets the end-effector pose
  the environment reports and commands.
- Per-task settings: step-limit overrides and per-task program budgets, program counts and cooldowns.
- The step limit and the steps remaining, as inputs: the policy configuration holds one ceiling for every task in
  place of the task file's limit, the packet no longer carries the limit or the steps remaining, and a program's
  budget no longer shrinks toward the episode's end. The model is told only that steps are limited.
- The pass-through of the environment object in the evaluation client: under the profile the official episode loop
  gets the official interface's calls (`get_obs`, `take_action`, `is_episode_end`) and nothing else of it.

**Kept.** Proposal, admission, review, takeover and the program sandbox; the decision limits of the review mode; the
guard's hand-back rules on the model's own run of takeovers, its wrist-turn bound and its workspace bounds; four
primitives (`move_to`, `move_both`, `set_opening`, `locate`) beside the sandbox's `state`, `eef_target` and `hold`;
one review block for every task.

**Added, all task-agnostic.**

- The official detailed description as the reviewing model's only task text, read from the observation
  (`extra_info.detailed_instruction`). The base policy still gets the environment's short instruction.
- An opening-plan instruction in the prompt, the same for every task: the model writes its plan on the first packet
  into its own assessment, and it lives in that episode's conversation only.
- A locate whose text comes from the model and whose geometry uses the camera parameters in the observation.
- A generality check script, this log, a provenance ledger and a skill card per skill.

**Findings while building it.**

1. *The base model's reference server branches on the task's name.* The reference serving code of the base model
   looks the request's `task_id` up in two hard-coded tables: for `imitate_sorting_sequence` it turns on a
   box-cropping mode of its keyframe memory, and for `match_and_pick_from_conveyor` it adds two recent head-camera
   frames to the action prompt. Every other value takes one default path. The reference client sends the task's
   name. The general system sends one fixed string for every task, so every task takes the same server path, and the
   base-alone baseline does the same. Consequence: on those two tasks the base alone, as measured here, is not the
   configuration behind the base model's published numbers. Read from the public sources (the reference deployment
   and the serving repository at the pinned commits); not checked on a running server. To measure what the fixed
   string costs, the spec generator can also write a reference run of the base alone with the task's name as the
   request's id, as its publisher sends it; that run is outside the general profile and outside every panel.
2. *Where the detailed description comes from.* The field entered the official simulator repository on 2026-11-16
   (commit `fbfbbcb`): each task class returns one string with a description and a scoring section. The simulator
   tree on our node predates it. Until the node's tree is updated, the evaluation side writes the same official
   string into each case's configuration at compile time, from a table extracted verbatim from that commit (each
   text with its sha256, the repository, the commit and the date). The official web page's description paragraphs
   are the same text for 38 of 42 tasks; three differ in wording and one has a placeholder the environment fills at
   reset; the page formats the scoring lines differently and shows none for four tasks that have them in the
   repository. The table follows the repository, which is what the environment emits. A task whose text has a
   placeholder cannot be reproduced by the table and needs the updated tree.
3. *Camera parameters.* The official observation code can emit an intrinsic and an extrinsic matrix per camera, but
   the official environment configuration has both switched off. The profile reads them when present and has no
   camera constant; without them `locate` returns pixels and no position.
4. *What the official observation holds.* At the official commit `fbfbbcb` an observation's `extra_info` holds the
   detailed description and nothing else, and `additional_info` holds the control frequency and nothing else
   (`env/observation_manager/obs_manager.py`). The description manager re-seeds at every reset before it draws the
   short instruction, so the short instruction the base policy gets may be drawn differently than on an older tree.
5. *One read of the environment object remains, on the evaluation side.* Before an episode the evaluation client
   compares the environment's step limit and environment count with the frozen case and refuses to start on a
   difference. The result goes to the evaluator's record, not to the policy process. It is listed by the generality
   check as a facility read; whether it should go too is an open question for the rules' owner.

6. *The base model's checkpoint is the published one.* The checkpoint file our base-model server loads has the same
   sha256 and byte count as the one the benchmark's official asset repository publishes for this base model
   (checked on the node on 2026-11-16).

7. *Camera parameters as robot constants.* By a ruling of the rules' owner the robot's own cameras' intrinsics and
   mounting poses may be robot constants when taken from the official public configuration that is the same for
   every task and verified once in a calibration scene. They are now derived from the official files alone (camera
   configuration, camera templates and camera code of the simulator repository; the robot's asset configuration and
   its robot description file), each cited with file, version and sha256, for the head camera and both wrist cameras
   (a wrist camera is fixed to the end-effector link whose pose the observation reports). The earlier code's camera
   numbers were not used; compared afterwards, they agree. The constants are off in v0's specs. Open until the
   verification: whether the mount in the binary scene file the simulator spawns equals the robot description
   file's; whether the renderer's vertical focal length follows the official formula; a half-pixel convention of
   the image centre. A measurement of the official observation confirmed that it carries no camera parameters and
   no depth under the official configuration, so with the constants off `locate` gives pixels only.

**Not verified at the freeze** (see the first online run above for what has been checked since). At the freeze no
online run had been made. The program path was exercised end to end against the real kernel with a scripted stand-in
for the model. The segmentation adapter has not been run against the real model. The
camera axis convention is from reading the official code. The fixed task id has not been sent to a running server.

**Panel.** None yet.

**Tasks involved.** None: no change in v0 was made for, or measured on, any task. Some settings of the shared
mechanism that v0 keeps were first chosen from earlier runs; the ledger marks each as inherited and says what it
rests on.

**Independent comparison (2026-11-16).** A reviewer who wrote none of v0 compared its code, prompts, generator,
ledger and cards with the earlier code item by item: step order, state names, switches, constants and wording.

- *Verdict.* No part of v0 corresponds step for step to an earlier skill written for one task, and none of the four
  primitives holds a multi-phase object procedure. `move_to`, `move_both` and the takeover policy are ports of the
  earlier generic code of the same name, which is what was intended. A phrase-overlap probe against the earlier
  per-task texts found none in the prompts. Both scoring thresholds, the tool-centre offset, the grip bands, the
  locked-object mechanism, grasp templates, reach tables, truth and recipes are removed or cannot be reached.
- *Found and fixed.* (1) A program's rows were exempt from the wrist-turn rule while the prompt and a card said they
  were not: under the profile they are now held to it. (2) The plan instruction gave three examples of what to
  remember that matched three kinds of task: removed. (3) The first-decision sentence of the takeover instruction
  read as an order to call the first proposal misaligned: reworded. (4) The ledger claimed that no value came from
  an earlier experiment; that was true of v0's changes and not of everything v0 keeps. The ledger now marks kept
  settings as inherited, says what each rests on, and lists the constants it had missed. (5) An unused constant
  was removed.
- *Kept, and open.* The guard's three numbers and the chain's stop rule keep the earlier mechanism's values, which
  were first chosen from earlier runs across tasks, not from design alone. They state nothing about the world and
  are the same for every task; they are provisional until re-set from a calibration scene or a written design
  argument. The same holds for the program budget, the programs per episode and the cooldown. Whether a zero point
  may keep them is a question for the rules' owner.
- *Noted.* The chunk-judgement error types and a few sentences about approaching and retracting come from the shared
  review prompt and speak of picking and placing in general; they name no task and no scoring rule. A few fixed
  transport strings still call the base policy by an earlier base model's name; the prompt says what they mean.
  The takeover and skills blocks keep some switches of the shared configuration shape pinned to one value.

## v0.1 (2026-11-17): one answer to whether a program may start

**Version.** v0.1 is the commit that adds this paragraph. Two earlier commits on the branch, `d5da228f3` and
`b88b51cd2`, are working states of this version: they also write `version: v0.1` into a run's identity, and no run
is made on them. A run's own identity names no commit; the commit of the checkout a panel runs from is recorded in the
panel's own record, and the identity's prompt hash tells the three apart.

**What changed.** One general component: how a packet says whether a program of the model's may start on it, and
what the harness accepts where none may. No skill, no number, no setting and no task text changed.

**Evidence.** The first online run of v0 (above). In its longer episode the model used the last program the episode
allows. On a later packet it judged that the moment needed intervention, and its answer was refused twice in a row;
the call's time ran out while it corrected, and the harness held one step (one of that episode's three holds). The
two recorded reasons: first, a program was asked for and the packet had none to give; then, the same judgement with
another mode was refused because a cell was available. The packet had said both: `rescue_cell.available` true (no
program had just ended and the guard asked for nothing) and `takeover.available` false (the episode's programs were
used). In that state the judgement "this moment needs intervention" had no valid answer in any mode. The model
could go on only by recording that it would not intervene, which is a false record of its judgement, while the
prompt said the opposite: where no program is available, answer as you judge. The frozen commit, driven by a
scripted model, gives the same two refusals in the same order on the same packet.

This is a defect of the mechanism, not of a task: it is there in every episode that uses all its programs, and for
one packet after a program that ended without moving the robot.

The facility line's script now makes this check on any run's records (branch `exp/f11-official-sim-tree`, commit
`7a9b16f3c`): in every packet file and in every packet as sent to the model, the two fields must say the same. On
v0's sealed records, with no episode rerun, the shorter episode agrees in all its packets. The longer one disagrees
in 44 of the 112 places checked (56 packet files and the same 56 packets as sent), each with `rescue_cell.available`
true and `takeover.available` false, from packet 89 on. The first online run of v0.1 is checked with the same script
and must show none.

**The fix.** Under the profile there is one answer to "may a program start on this packet", and both packet fields
and the check of the model's answer use it. Where none may start (one just ended, or the episode's programs are
used), `rescue_cell.available` is false and carries the reason, `takeover.available` is false, mode `rescue` is
refused with that reason, and the model's judgement, to intervene or not, goes with any other mode. The prompt's
section on programs now says this, and says that an episode has a limited number of programs
(`takeover.programs_left`, which the packet already carried and the prompt had not mentioned). The settings (programs
per episode, cooldown, rows per program) are as in v0.

**After the independent comparison (below), in the same version.** More places where the text or the record said
something the mechanism did not do, all in the same component:

- *A program that ends without moving the robot* is asked about again on the same packet. It is now counted on that
  packet, so the wait before the next program runs from that decision. Before, it was counted one packet late: the
  packet after the base policy's chunk then said "a program just ended: the base policy runs before another one"
  when the base policy had just run, and no program could start there. The correction for the packet asked again now
  says that no program may start on it and that the judgement is answered as it is; the packet had been shown with a
  program available, and the earlier correction ("without a cell"), read with the tool's sentence, instructed an
  answer of "intervene: false". The record of each choice now says what the check of that answer held.
- *"The base policy runs before another program."* Whether it has run was read from the packet's record of the last
  executed decision, without asking whether that decision came after the program. Where the packet a program ended
  on closed with nothing executed, the next packet still carried the base chunk from before the program, and a
  program could start again with no base chunk in between: after a program whose first motion's delivery is not
  known (since v0), and after a program that moved nothing on a packet then closed (opened by the first fix above).
  Under the profile the base chunk now counts only when its decision is no earlier than the one the program ended on.
  Held by a test of the first route; the second rests on the same check.
- *Which modes are open where no program may start.* The first wording of this version listed four modes. On the
  packet after a program the hand-back rule can refuse three of them. The prompt now says "another mode" and that
  the packet's other rules still decide which.
- *The hand-back rule and a program's rows.* The prompt said since v0 that this rule does not count a program's rows.
  It does not stop them; once the program has ended it counts each of the program's bounded motion steps (one to
  five rows each; the `primitives` a motion call returns) like one takeover of the model's own, so the packet after a
  program of three or more steps made on an
  execution judged failed asks for the base policy's whole proposal. The prompt now says this and names the packet
  field. The mechanism is v0's and is now held by a test.
- *The order after a program.* The takeover instruction said the base policy's chunk runs and then the next packet
  shows the result. The packet with the result comes first. Reworded.

**What did not change.**

- The configuration. A spec generated for v0.1 has the same review and backend blocks, so the system configuration
  hash is v0's: `6f256e8967934ea08a75efe5521b04a90a6416907fd1997840c5f007efe7f617` on the official simulator tree,
  `399dda3695d13cd0d9744dab8257f4b623c828e74e9e1cb4b89c6c1d30ce6396` with the description table. A run is therefore
  recorded by its commit and its hash together; each run's own record also names the profile's version.
- The base policy alone. Its configuration and its behaviour are v0's: the changed paths run only with the reviewer,
  and a spec of that arm has the same system configuration hash before and after. Its names do change: a spec
  generated from this version carries the version in the campaign's name, the checkout path and the state directory.
  A baseline measured on v0's commit stands.
- Configurations without the profile. Every changed branch of the shared cell file is taken only under the profile;
  without it the file behaves as before.

**Tasks involved.** The defect was seen in one episode of one development-pool task. The fix and its tests model
nothing of that task: the tests drive a scripted model through the states themselves. The scripted answers reuse the
shared test fixtures' text for a reason field, which predates the trunk, names a bowl, and reaches nothing but the
scripted model's own answer.

**Noted, not changed.** While a program is available, an answer that judges "intervene" must be a program, and a
correction of the model's own (`edit`, `eef`) carries "intervene: false". That is the shared mechanism's rule, the
prompt states it, and the run shows no refusal from it. So the recorded judgement is tied to the mode while a program
is available and free of it where none is: it means two things within one episode. Whether the judgement should be
tied to the mode at all is a question for a later version, on the panel's evidence.

**Independent comparison (2026-11-16 and 11-17).** A reviewer who wrote none of the change read it in two rounds,
by reading only, in three rounds: `d5da228f3`, then `b88b51cd2`, then the changes this version's commit adds to it.
It compared it with the earlier takeover policy (`takeover_program.py`, which also holds recipe matching and
ground-truth triggers; by our reading the profile's validation refuses both), the cell code and the earlier prompts.
No round found anything that had to be fixed before the version is used. The third round's points are applied in
this commit and were not reviewed again.

- *Generality.* No added line names or encodes a task, an object, a scene, a scoring rule or a value from an
  episode. In the first round, fourteen phrases of the new reason strings and prompt sentences were searched for in
  the integration
  branch's tree and in the earlier prompts: two matches, both text of the shared mechanism. The conditions under
  which no program may start are those of the earlier takeover policy, in the same order, with no new state name,
  switch or constant.
- *The two fields.* No state was found in which they differ on a packet the model is shown, and none in which an
  honest answer has no valid mode.
- *Other configurations.* Without the profile the shared file behaves as before.
- *The record.* The version string enters neither hash: the generator's two hashes were recomputed at the frozen
  trunk head and at the first part (the generator has not changed since), and the profile's configuration hash was
  checked by reading. The version reaches the identity of a reviewed run; a
  run of the base policy alone has no profile block.
- *Found and fixed.* The points listed above, and the tests: the first part's tests could not see the second state,
  the hand-back state, a program of unknown delivery or the version in a run's record. Tests for each were added.
- *Left as they are, and why.* (a) Three rarer routes still count a program on the next packet shown rather than on
  its own: a program whose last motion's delivery is not known, a packet that closes during a later turn of a
  program, and a harness fallback on a packet a program never ran on. On the first two the reasons shown were found
  true under the frozen settings; on all three the record's `ended_decision` is one decision late. On the third (the
  model's turn fails while a program is running, and the harness runs the base chunk) the program ends formally on the
  packet after that chunk, so that packet says "a cell just ended: the base policy runs before another one" next to a
  base chunk in its own record, and a move of the model's own there keeps the next packet without a program too. That
  errs toward no program and is rare; it is left for a later version. (b) With a cooldown of two or
  more decisions the cooldown's reason would be false after any program; the frozen setting is one. (c) The hand-back
  test holds the behaviour, not the prompt's wording; no test reads prompt text. (d) The takeover instruction, the
  correction and the reason strings are in no identity hash; the prompt's hash covers the prompt files only.

**Tests (2026-11-17, the development Mac).** The policy suite at commit `b88b51cd2`: 2879 passed, 30 failed, 35
skipped, 7 expected failures. On this version's code before the third round's points were applied, 2880 passed, the
same 30 failed, 35 skipped, 7 expected failures; after them (wording, one test's assertion, and the choice record's
argument made required, whose only caller passes it) the eight checks and the 181 tests of the five related files
pass. The 30 failures are the same 30, by name, as at the freeze: the sandbox worker's resource limits, which macOS
refuses. Left out of both runs: the four resource-limit cases of one cell test, because on this machine the allocation
case cannot be bounded and drives it into swap; on the freeze run and on the first part's run they failed or passed as
at the freeze. The evaluation suite and the base model's client suite were run on the first part's code (14 of 14
passed in the client suite; in the evaluation suite four failures, three of which pass when run alone and one of which
fails only because the development checkout's path has a space in it); the later parts change no file of either. The
two tests of the first part fail on the frozen commit, and the test of a program that moved nothing fails on the first
part's code; the test of a program of unknown delivery fails without the check of when the base chunk ran. A run of
the suites on the evaluation node, as at the freeze, is asked of the panel line.

**The rules for a change, one by one.** (1) The generality check passes all eight checks. (2), (7) No task name,
object, layout, seed, ground truth or task-specific code is in the change. (3) No numeric constant was added or
changed. (4), (10) No skill was added or changed. (5) The rule asks for a failure seen on three tasks with different
objects; this change rests on one episode and on the mechanism itself: the state does not depend on the task, and a
scripted model with no task reaches it on the frozen commit. It comes in under the freeze paragraph's provision for
a defect of the mechanism shown by the first online run. (6) No result yet: the first online run of this version
repeats v0's two episodes as a check of the mechanism, and the panel follows. (8) This entry. (9) Above, three
rounds.

**Panel.** None yet.

**Read, not changed (2026-11-17): what the base model's server keys on the task's name.** Read from the serving
code at the commit its publisher names for the published numbers (`StarrickLiu/wall-x` `39fa65b9c9e9`), each file
with its sha256 in the rules owner's inbox note of the same date. The keyframe memory itself (a selection pass every
48 frames, up to 22 remembered frames in the action prompt) runs for every task, including under the fixed request
id the profile sends. Two additions are keyed on the task's name, and only on it: memory frames cropped to an object
box the model decodes while selecting (one task), and two recent head-camera frames in the action prompt (another
task). No request field other than `task_id` selects them; the server's memory configuration is built once at
start from the checkpoint's settings and overrides, and the reference adapter passes only four geometry settings
through its configuration file. Turning the two additions on for every task would therefore be a change to the base
model server's configuration, not a parameter of the request, and the base-alone baseline would have to be measured
under it too. Ruling of the rules' owner: nothing is changed before the zero point; the reference group (the two
tasks with the task's name sent) measures what the additions are worth, and only then may a change come in, through
the rules for a change. Not checked: the published checkpoint's crop switch, and the reference adapter at the
node's pinned commit; the panel line records both when it starts the server.

2026-11-18 (DSH migration line, exp/general-dsh): v0.1 on the plugin trunk (merge 4a82c54ba, #177 reverted inside it).
The general prompt is the base of initial_prompt; the row decision.prompt.general (on exactly under review.profile
general, decision.prompt.llm_contract off then) fills every section slot with nothing; neutral() is the last tool.schema
step (tool.schema.general_neutral). Prompt and tool bytes equal v0.1's for the three system specs. check-general.py check 8:
deploy.py's constructor of the truth.sim_probe row is named build_sim_truth_probe and is on the closed list, by the
strategy line's ruling of 2026-11-18 (a specific name, not `build`); check 8 reads robodojo_emit.py, where the RoboDojo
compile moved.
