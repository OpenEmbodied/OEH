# General trunk

One frozen, task-agnostic system for every task of the benchmark: a base policy proposes, a vision-language model
reviews each proposal and may write a short program, OpenEmbodied Harness admits and executes. This directory is the
trunk's own record: what the system is, where every number comes from, what each skill is, and what changed when.

| File | What it is |
|---|---|
| [dev-log.md](dev-log.md) | The development log, one entry per version, written to be published as it stands. |
| [provenance-ledger.md](provenance-ledger.md) | One row per numeric constant, each with one of four allowed sources. |
| [skills/](skills/) | One card per skill a program may call; together they are the skill library list. |

## What the system is (v0)

v0 is the zero point: the review mode with everything chosen by task taken out, and nothing added for any task.
The current version is v0.1: v0 with one defect of the mechanism fixed (how a packet says whether a program may
start; [dev-log.md](dev-log.md)). The table holds for both.

| Part | v0 |
|---|---|
| Base policy | One checkpoint (WALL-OSS-1.0-lite through the WallX backend) for every task, asked with one fixed task id. It receives the environment's own short instruction and the pinned RGB / end-effector observation. |
| Task text | The reviewing model gets the task's official detailed description (`obs["extra_info"]["detailed_instruction"]`) on the first packet, and no other task text. |
| Prompt | `python/oeh-policy/oeh_policy/teacher/general/`: five files, the same for every task. No task context, notes, recipe or evidence text exists. |
| Opening plan | The prompt's "Plan" section: on the first packet the model writes its plan for the episode into its own assessment; it stays in that episode's conversation. |
| Skills | `state`, `eef_target`, `hold`, `move_to`, `move_both`, `set_opening`, `locate` (`oeh_policy/general/skills.py`); the model writes short programs that call them. |
| Locate | The model gives the text; an open-vocabulary segmentation service finds it per camera; geometry uses the camera parameters carried by the observation, when it carries them (`oeh_policy/general/locate*.py`). No shape library, label table or camera constant. |
| Home and grippers | `home` goes to the poses recorded at the episode's first observation and asks nothing of the grippers. Open is command 1, closed is command 0. No tolerance of any check is written anywhere. |
| Settings | One review block for every task: program budget, programs per episode, cooldown, guard, timing. |
| Steps | The step limit is the task file's and stays with the evaluation side: the environment ends the episode through the official interface. The policy configuration holds no task step limit (one ceiling for every task), and the model is not told how many steps remain; it sees the harness's own count of steps executed. |
| Environment | The run reads observation fields and the results of the official interface's calls (`get_obs`, `take_action`, `is_episode_end`), and nothing off the environment object: no step limit, executed count, task configuration, layout or seed. |
| Truth | Nothing reads the simulator: no truth read, no score diagnostics record, no simulator-side hook. |

The profile is opt-in (`review.profile: general`). Without the key every earlier configuration validates, hashes and
runs as before.

## Where the code is

| Path | What |
|---|---|
| `python/oeh-policy/oeh_policy/general/` | The profile: validation and the run configuration hash (`profile.py`), prompt assembly, skills, the program's host side, the takeover policy, the task text, the two observation extras, locate. |
| `python/oeh-policy/oeh_policy/teacher/general/` | The prompt files. |
| `python/oeh-eval/oeh_eval/general_shim/` | Temporary: the official descriptions by task for a simulator tree that predates the field. The only place a task's name meets the profile. Delete it when the simulator tree emits the field. |
| `python/oeh-eval/ops/campaigns/general-trunk/make_general_spec.py` | The spec generator (independent of the review ladder's). |
| `scripts/check-general.py` | The generality check. |

## Generate a spec

```bash
python python/oeh-eval/ops/campaigns/general-trunk/make_general_spec.py \
  --reference python/oeh-eval/examples/matrix/robodojo-r2-generalization-5090.yaml \
  --arm system --panel generalization --out general-v0.1-system-generalization.yaml
```

`--arm system` is the reviewed system, `--arm base` the base policy alone on the same cases (the baseline).
`--arm base --published-task-id` is a reference outside the general profile and outside every panel: the base alone
with the task's name as the request's id, as its publisher sends it, to measure what the fixed id costs on the two
tasks the server treats by name. `--cameras robot` turns the robot camera constants on (only after their
verification is on record).
`--panel` names which frozen case list the run draws from (`generalization`, `precision`, `nongen`, or a panel file);
the system is the same for all of them. `--task-text observation` is for a simulator tree that emits the description
itself; the default `shim` writes the same official text into each case at compile time. The two give specs that
differ in the one field `review.task_text.source`, so each has its own `system_sha256` (second line of the spec):
record a run under the hash of the spec it ran.

## The run configuration and its hash

For any two tasks the system's run configuration is byte for byte the same except one field, the detailed
description (`review.task_text.detailed_instruction`). `oeh_policy.general.profile.agent_config` defines the run
configuration: the frozen policy configuration without the evaluation facility's own keys (`FACILITY_KEYS`: where the
attempt writes, which checkout and kernel run it, and the launcher's defaults). The task's step limit is not among
them because it is not in the policy configuration at all. `config_sha256` is its hash without the description: one
value for every task of a version. `scripts/check-general.py --run-config <task>` prints one task's run
configuration; the outputs for two tasks differ in one line. `python/oeh-eval/tests/test_general_spec.py` compiles several tasks on a fixture and compares them.

## Check

```bash
scripts/check-general.py
```

Eight checks, exit 1 when any fails: no task name, old recipe key, asset name, layout or seed id in the profile's
code, prompts and specs; one configuration for every task; no truth; no per-task module or asset-made file; every
shown number with a unit in the ledger, and every robot-description source with its file and version; nothing
carried between episodes; a card for every skill; nothing read off the environment object beyond the official
interface, and no remaining steps for the model. Run it at every freeze and on every merge request into the trunk.

One read of the environment object remains in the evaluation client and is listed by check 8 as the evaluation
facility's: before an episode the client compares the environment's step limit and environment count with the frozen
case and refuses to start on a difference. The result goes to the evaluator's record and never to the policy process.

## Rules for a change to the trunk

1. `scripts/check-general.py` passes.
2. No task name, instruction substring, object model, layout or seed id in the specification or the code.
3. Every new numeric constant has a ledger row with one of the four sources.
4. Every new or changed skill has a card.
5. The reason for the change is a failure class seen on at least three tasks with different objects.
6. Results in the calibration scenes and the development pool are given.
7. Nothing comes from a task-specific experiment, a ground-truth analysis or task-specific code.
8. The log entry is written and can be published as it stands.
9. An independent comparison: someone who did not write the change compares its specification and code with the
   earlier task-specific skills of the same kind, item by item (step order, state names, switches, constants,
   task-shaped wording), and the conclusion is attached. A skill whose steps correspond one to one with a single
   earlier task skill is not merged.
10. A skill is written as a contract: its preconditions, its observable results and what it returns on failure. Where
    it has fixed steps, each step has evidence from at least three earlier task lines and a second owner's sign-off.

Where things go: a specification at `docs/general-trunk/specs/<family>-<short name>-v<N>.md` (written before the
code; no task name, no model of a task's object), a skill card at `docs/general-trunk/skills/<skill name>.md` (the
sections of the existing cards), a ledger row in `docs/general-trunk/provenance-ledger.md`, a log entry in
`docs/general-trunk/dev-log.md`.

The trunk is kept apart from the single-task route (decision of 2026-11-17). Work on the general route happens on
`exp/general-trunk` and branches cut from it, and nowhere else. Nothing is merged into it from the integration
branch or from any task branch; it opens no pull request to the integration branch; and it gives no code to a task
branch. The single-task route goes on using task recipes, task skills and offline ground truth, and none of what it
produces (code, recipes, constants, shape files, conclusions of a ground-truth analysis) comes into the trunk.

How a change comes in: a pull request whose base is `exp/general-trunk` (never the integration branch), from a
branch cut from the trunk's head, with a Conventional Commits title. Its description answers the ten rules above one
by one: the output of `scripts/check-general.py`, the ledger rows, the card, the failure table behind the change,
the results in the calibration scenes and the development pool, the independent comparison with the reviewer named,
the contract, and the log entry. A change to anything the frozen version runs with (code, prompt, a constant, a
default) is a new version with its own log entry; the trunk line merges it and gives the version its number.
