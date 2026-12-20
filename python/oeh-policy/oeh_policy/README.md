# Plugins whose Provider is a top-level `oeh_policy` module

A plugin's README lives beside its Provider module (docs/plugin-protocol.md R10.3). The Providers below are modules at the
package's top level: they stay there so that their code stays inside `source_sha256` and the frozen `identity_files`, which do
not reach the subpackages yet (R7.6 rule 5, protocol open question 4). Their Service Definitions live in subpackages.

## context.budget.input

### Purpose

The episode's input reservation ledger, the first Provider of the Service Definition `context.budget`
(`oeh_policy.context.budget_service`, layer L6). Before each review-teacher call the teacher reserves the call's estimated input
(a whole per-call cap, `main_call_input_limit`) in `input-budget.json` under the attempt's output directory; after the call it
settles the reported usage. A call that does not fit, or any call after the ledger is blocked, is refused before it reaches the
provider and the episode stops (`TeacherFatal`, code `input_budget_exhausted`); no fallback runs. Provider module
`oeh_policy.input_budget` (function form, R1.8): `InputBudget` and `InputBudgetExceeded` as before, plus `NAME` (`input`),
`CAPABILITIES`, `enabled`, `validate_config`, `ledger` and `validate_block`.

The definition owns the service key, `BudgetExhausted` (the base of `InputBudgetExceeded`; a Consumer catches it, never a
Provider's class), the locked capability keys `config_key`, `ledger_file`, `wraps_client`, and the registry functions
`registered`, `provider`, `active` (the budget a configuration runs) and `owner` (the Provider that validates a block).

### Configuration

- Row id: `context.budget.input`; no `config` (a row carrying one is refused before start); `config_schema` `registry.NO_CONFIG`.
- The flat keys are the switch, as before: the ledger runs when `review.teacher.input_context` is given, its `enforce_budget` is
  not false, and `review.llm_token_budget` is not set (when it is, the LLM cutoff is the episode's budget instead). The row
  lowers to no key: it records the budget in `plugins.composed`, and a row the flat keys do not turn on is refused before start.
- `review.teacher.input_context` is validated by this Provider's `validate_block`, called by `contracts.validate_review` where it
  validated the block itself before, with the same texts: the default estimate's `validate` (`context.estimate`, F5; reached
  through `estimate_service.default(host)`, the function `oeh_policy.context.input_context.validate`: profile `bounded-v1`,
  per-call and per-episode limits, the reservation envelope), a transport whose `bounded_input` capability is true (and, with
  `max_attempts` above 1, `exact_replay_retry`), and `context_reset_every` set to 0. Defaults are `input_context.DEFAULTS`.
- Without the row, the validated configuration and every identity digest are what they were; `plugins.service(cfg,
  "context.budget")` returns this module whenever the flat keys run the ledger, row or not.

### Extension points

- provide: `context.budget`. inject: none. events: none. Capabilities (`CAPABILITIES`, the definition's locked set):
  `config_key` `review.teacher.input_context`, `ledger_file` `input-budget.json`, `wraps_client` false (the Consumer reserves and
  settles around each call through the ledger).
- Consumers: `oeh_policy.teacher.TeacherBrain` asks `budget.active(host, cfg)` for the episode's budget and builds its ledger with
  `ledger(path, cfg)`; it catches `budget.BudgetExhausted`. `oeh_policy.contracts.validate_review` asks `budget.owner(host,
  "review.teacher.input_context")` for the block's validator. Neither imports `oeh_policy.input_budget`.
- `memory/stmem_semantic_client.py` (`perception/stmem_perception.py` until F7b) builds the stmem semantic channel's ledger (its
  own file, `input_budget_file`) with `budget.owner(host, "review.teacher.input_context").ledger(...)` since F7; it no longer
  imports `oeh_policy.input_budget`.

### Model Experience

#### What the model sees

None, as the ledger rewrites no prompt, tool schema or packet field. It decides only whether a call is sent: a refused call never
reaches the provider. Indirectly, through the bounded prompt: `context.context_controller` gives the teacher
`input_context.bounded_prompt()` when the same flat keys run the ledger; that choice and its bytes are unchanged (G2, G6).

#### Token effect

Zero added. The ledger can only end an episode before a call (fewer tokens), exactly as before.

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- `memory/stmem_semantic_client.py` (F7b; `perception/stmem_perception.py` before) builds the semantic channel's ledger through
  the Provider the host names (F7), from its own block: unlike the teacher it ignores `enforce_budget`, and it reads an
  `input_budget_file` key that no package code sets (only tests construct `SemanticClient` today).
- `context/context_controller.py` `_initial_prompt` repeats the ledger's predicate to choose the bounded prompt; it should ask
  `budget.active(...)` and read a capability. E6 (`decision.prompt`) left that base prompt to the configuration mode (lane G);
  it moves with it or with `context.views` (F8+).
- The estimate this ledger reserves is the service `context.estimate` (F5, `oeh_policy/context/README.md`): the teacher's two
  name tests of the request body's `transport` field became `estimate_service.keeps_thread` (capability `thread_history`).
- `review.teacher.max_input_chars: null` requires `enforce_budget: false` (`contracts.validate_review`): a cross-key rule of the
  teacher block, kept in the flat validator.
- `llm_budget` is the second row, `context.budget.llm` (F4, below); the definition did not change.

## context.budget.llm

### Purpose

The episode's LLM input+output cutoff, the second Provider of the Service Definition `context.budget`
(`oeh_policy.context.budget_service`, layer L6) and the one that wraps the transport client. The review teacher calls the
`BudgetedClient` this Provider returns instead of the transport client; before every attempt (for Codex, every native model turn)
it reserves the attempt's estimated input (at least `unknown_input_reserve`) plus `output_reserve` in `llm-token-budget.json`
under the attempt's output directory, and charges the reported input+output once the provider reports it. When the reported or
the charged total reaches the episode's limit, or a reserve does not fit, the cutoff is shared by every client of the episode,
in-flight calls are told to close, and the episode stops (`TeacherFatal`, code `llm_token_budget_exceeded`, event
`llm_token_budget_stop`); no fallback runs. The limit is `floor(base_limit * native_step_limit / reference_steps)`, fixed at
validation from the configured step allowance. Provider module `oeh_policy.llm_budget` (function form, R1.8):
`EpisodeLLMBudget`, `BudgetedClient`, `validate`, `resolve` and `LLMTokenBudgetExceeded` as before, plus `NAME` (`llm`),
`CAPABILITIES`, `enabled`, `validate_config`, `ledger`, `wrap` and `validate_block`.

### Configuration

- Row id: `context.budget.llm`; no `config` (a row carrying one is refused before start); `config_schema` `registry.NO_CONFIG`.
- The flat key is the switch, as before: the cutoff runs when `review.llm_token_budget` is set (keys `limit` default 7000000,
  `reference_steps` 700, `on_exceed` `stop` only, `output_reserve` 8192, `unknown_input_reserve` 25000, and the frozen
  `scaling` provenance). When it is set the input ledger (`context.budget.input`) is off, so the two are never active together
  (R3.2). The row lowers to no key: it records the budget in `plugins.composed`, and a row whose configuration does not give
  `review.llm_token_budget` is refused before start.
- Validation, each where it ran before and with the same text: `contracts.validate_review` normalizes the block
  (`llm_budget.validate`) right after the schedule checks; then, after the unknown teacher settings check, the Provider's
  `validate_block` (reached through `budget.owner(host, "review.llm_token_budget")`) requires a transport whose `token_budget`
  capability is true (Codex app-server or Responses), `max_attempts` 1 and the Python channel; `contracts.validate_config` scales
  the limit to `native_step_limit` (`llm_budget.resolve`, never twice); a null `review.teacher.request_timeout_s` is refused with
  the cutoff (a cross-key rule of the teacher block, kept in the flat validator).
- Without the row, the validated configuration and every identity digest are what they were; `plugins.service(cfg,
  "context.budget")` returns this module whenever the flat key runs the cutoff, row or not.

### Extension points

- provide: `context.budget`. inject: none. events: none. Capabilities (`CAPABILITIES`, the definition's locked set):
  `config_key` `review.llm_token_budget`, `ledger_file` `llm-token-budget.json`, `wraps_client` true (the Provider exports
  `wrap(client, ledger, channel, prompt, tool=None)` and charges every attempt itself).
- Consumers: `oeh_policy.teacher.TeacherBrain` asks `budget.active(host, cfg)` for the episode's budget, builds its ledger with
  `ledger(path, cfg)` and, as `wraps_client` is true, calls the client `wrap(...)` returns (channel `main`, the runtime prompt and
  tool); around that call it catches `budget.BudgetExhausted`, never `LLMTokenBudgetExceeded`. `oeh_policy.contracts.validate_review`
  asks `budget.owner(host, "review.llm_token_budget")` for the transport check. The teacher no longer imports this module.
- Still importing it directly (listed in the G4 test with the reason): `contracts.py` (the block's normalization and its
  native-step scaling, which the definition has no hook for), `runtime.py` (its own `EpisodeLLMBudget` and the catch by name),
  `codex_teacher.py` (the usage-observer interrupt). `memory/stmem_semantic_client.py` (F7b) wraps the semantic channel's
  client with `budget.owner(host, "review.llm_token_budget")`'s `ledger` and `wrap` since F7.

### Model Experience

#### What the model sees

The cutoff rewrites no tool schema or packet field. When the frozen block carries its `scaling` provenance (every validated
configuration does), the review-stmem / planner prompt ends with one line, written by `context.context_controller` from the same
flat key as before: `Episode token allowance: <limit> input+output tokens for <native_step_limit> allowed native steps;
reference <base_limit> tokens / <reference_steps> steps.` That line and its bytes are unchanged (G2, G6). Otherwise the cutoff
decides only whether a call is sent or kept running: a refused call never reaches the provider, and a Codex turn past the
cutoff is interrupted.

#### Token effect

Zero added. The prompt line above is the same as before; the cutoff can only end an episode early (fewer tokens).

#### Cache effect

None. The prompt prefix and the tool schemas are unchanged, so no provider prefix cache is invalidated.

### Known Limitations and Deferred Work

- The definition has one block hook, `validate_block(review, teacher, capable)`. Only the transport check moved into it: the
  block's normalization runs earlier in `validate_review` (before the teacher block exists) and the native-step scaling in
  `validate_config` (`validate_review` has no `native_step_limit`); moving either into the hook changes which of two faults a
  configuration reports first. Moving them needs a definition change (a normalize hook and a resolve hook).
- `runtime.py:588-591` builds its own `EpisodeLLMBudget` and `runtime.py:1077-1086` catches `LLMTokenBudgetExceeded` by name, so
  the class keeps its name; `runtime.py` is frozen until lane G.
- `memory/stmem_semantic_client.py` (F7b) wraps the semantic channel's client through the Provider the host names (F7), from an
  `llm_token_budget_file` key no package code sets.
- `codex_teacher.py:944-948` catches `LLMTokenBudgetExceeded` to interrupt a Codex turn (a lane E lock file); it can catch
  `budget.BudgetExhausted` in a later E PR.
- `context/context_controller.py` `_initial_prompt` reads `review.llm_token_budget` directly to write the allowance line, in
  the review-stmem base prompt E6 (`decision.prompt`) left to the configuration mode; with lane G or `context.views` (F8+).
- `BudgetedClient.create` estimates every attempt through `context.estimate` (F5, `oeh_policy/context/README.md`): the default
  estimate with its default settings, and `estimate_service.keeps_thread` (capability `thread_history`) where it tested the
  body's `transport` field for `codex_app_server`.
- The definition's module docstring still calls this row "not a row yet" (the definition was not changed in F4).
