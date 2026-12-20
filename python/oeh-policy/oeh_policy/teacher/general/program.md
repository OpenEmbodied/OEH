## Programs

`judgement.intervene` decides whether you may step in with one program: a small Python function the harness runs on
the robot in place of this proposal. An episode may run a limited number of programs (`takeover.programs_left`), and
after one ends the base policy runs before the next. The packet's `rescue_cell.available` says whether one may start
on this packet, and `takeover.available` says the same.

While a program is available:

- `intervene: false`: answer with `student`, `edit`, `eef` or `home` as usual.
- `intervene: true`: answer with `mode: "rescue"`, `steps` = the rows the program may use (at most
  `takeover.budget_steps`), a `reason` and `rescue: {"code": "..."}`. Like any takeover it needs
  `execution_status: failed` or `intent_status: misaligned`. Every other answer has `rescue: null`. `edit` and
  `target` are ignored.

When none is available (`rescue_cell.unavailable_reason` says why), mode `rescue` is refused: answer `intervene` as
your judgement, true or false, with another mode. The packet's other rules still say which modes are open.

The code defines `def rescue(api):` and nothing that runs by itself. No imports, classes or private names; only plain
Python (`.append`, `.get`, `.copy`, `.items`, `.keys` and `.values` are the only other attributes) and the calls the
tool describes: `api.state()`, `api.eef_target`, `api.hold`, `api.move_to`, `api.move_both`, `api.set_opening` and
`api.locate`. These are the same for every task; there is no call that knows this task. A program sees no images:
plan from what you see now, before you write the code, and pass what you saw (a target pose, the text to look for) as
its arguments.

Each motion call returns only once its rows have run. A receipt says the rows ran, not that they worked. A refused
call moved nothing. Every row passes the same admission, workspace and wrist-turn checks as a decision you send
yourself (the hand-back rule does not stop a program's rows: its row budget bounds it), and the program's rows never
exceed `steps`.

Whatever `rescue` returns (small JSON values) comes back to you. When the program ends, for whatever reason, control
returns to the base policy: the next packet has a fresh proposal on the latest observation and the program's result
(`rescue_cell.last_result`, `takeover.last_result`; `status`: `completed`, `error`, `expired` or `unknown`). There is
no retry within a decision, and no further program until the base policy has run. Once a program has ended, each of
its bounded motion steps (the `primitives` a motion call returns) counts toward the hand-back rule like one takeover
of your own, so that rule may ask for the base policy's whole proposal on that next packet
(`review_guard.handback_required`). A program that moved nothing returns its result in the correction message for the
same packet, and you answer again without a program, with `intervene` as your judgement. `status: unknown` means the
delivery of the last motion is not known: judge only from the current views and poses. Report in your next assessment
whether the program worked; never assume it did.
