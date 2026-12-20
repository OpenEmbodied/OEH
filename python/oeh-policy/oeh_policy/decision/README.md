# oeh_policy.decision plugins

Plugins of L5 (decision, the Review teacher) that live in this package. One `## <id>` section per plugin id
(docs/plugin-protocol.md R10.3). The Service Definition `decision.transport` is `transport_service.py`; its Provider rows are
`decision.transport.codex_app_server` (E1), `decision.transport.openai_responses` (E2, the default transport),
`decision.transport.anthropic_messages` (E3), `decision.transport.claude_code` (E4) and `decision.transport.openai_chat` (E5).
The Service Definition `decision.prompt` is `prompt_service.py`; its Provider row is `decision.prompt.llm_contract` (E6).
The Service Definition `tool.schema` (L5, the review teacher's tool) is `tool_service.py`; its step rows are
`tool.schema.review` (the key's Provider), `tool.schema.decision_refs`, `tool.schema.review_judgement` and
`tool.schema.review_rescue_cell` (E7).

### The `decision.transport` registry

- Service key `decision.transport`. A transport is a row `decision.transport.<name>` that provides it, named by the last
  segment of the row id; `<name>` is the value of `review.teacher.api`. The registry reads manifest data only; a row's
  Provider module is imported when its transport is looked up.
- Every transport is a row: `codex_app_server`, `openai_responses`, `anthropic_messages`, `claude_code`, `openai_chat`, in
  that order (`transport_service.names`, the order the old tables had). There is no fallback: E1 started with the four other
  transports in a table of the definition and a branch of `make_client` / `make_conversation` each; E2-E5 moved one at a
  time into a Provider and a row, and E5 deleted the empty table and the last branches.
- The default transport (`transport_service.DEFAULT`, `openai_responses`) is what a teacher block naming no transport gets
  (`contracts.TEACHER_DEFAULTS`, written into the block by `validate_review`), and what `make_client` / `make_conversation`
  build for a name the registry does not have (`transport_service.dispatched`), as before. It is a row, so its Provider
  builds those; only a registry without that row gets past the Provider lookup, and that raises `LookupError`.
- Capability keys (locked, `CAPABILITY_KEYS`): `method`, `credential`, `default_base_url`, `requires_base_url`,
  `effort_scale`, `billed_per_token`, `brain_channel`, `token_budget`, `bounded_input`, `exact_replay_retry`,
  `pending_image_packets`, `unbounded_timeout`, `prestart`, `thread_history`. `contracts.validate_review` and
  `teacher.TeacherBrain` read these instead of comparing the transport's name.
- The old tables keep their names and values, computed from the registry on access: `contracts.TEACHER_APIS`,
  `PAID_TEACHER_APIS`, `TEACHER_CREDENTIALS`, `CLAUDE_APIS`, `BRAIN_CHANNEL_APIS`, `TEACHER_BASE_URLS`, and
  `teacher.TEACHER_METHODS`. `contracts.EFFORTS` and `ANTHROPIC_EFFORTS` are the definition's effort scales.
- Provider contract (function form, R1.8): `enabled(cfg)`, `validate_config(cfg)`, `NAME`, `CAPABILITIES`,
  `client(cfg, runtime, prompt, tool)`, `conversation(cfg, episode_id, prompt, tool, views)`. A module that also exports a
  transport class (`TRANSPORT`) is refused.

### The `decision.prompt` slot table

- Service key `decision.prompt`, collect event `prompt/sections` (`(runtime) -> ((slot, text), ...)`). The review teacher's
  developer prompt is the base prompt, then the sections this event collects. The Consumer is
  `context.context_controller.initial_prompt`; the base (the configuration mode's prompt, `_initial_prompt`, and the RoboDojo
  terminal contract before it outside mode review) is still the controller's (it branches on the configuration mode, lane G).
- The slots, in their declared order, with the text around a filled slot (lead, tail): `response-timing` (`\n\n`, none),
  `context-reset` (`\n\n`, none), `token-controlled-turn` (`\n\n`, none), `q2-experience`, `decision-refs`,
  `review-judgement`, `review-rescue`, `review-rescue-progress` (each `\n`, `\n`). All eight are required. This is the
  chain `initial_prompt` spelled out on the trunk before E6 (`ac10d2d83`), in its order and with its separators.
- A section's place is its slot's position in `prompt_service.SLOTS`, never the registry order of its row nor the order the
  host returns the answers in (R6.3); the separators are the table's, not a Provider's.
- Section Provider contract (function form, R1.8): `SLOTS` (a tuple of slot names, no repeats) and the function its row names
  under `on={'prompt/sections': ...}`, answering `((slot, text), ...)` for the slots of its own `SLOTS` this runtime fills
  (the text without the slot's lead and tail; `()` for none), plus the row's `enabled` and `validate_config`. A module that
  also exports a prompt class (`PROMPT`) is refused.
- Composition check (`prompt_service.check`, before start through the row's validator, and again at render): every
  listener of the event is a section Provider, declares only slots of the table, no slot is declared by two active rows, and
  every required slot is declared by an active row. At render every answer is a sequence of `(slot, text)` pairs of its own
  row's `SLOTS`, one answer per active section row, no slot answered twice.

### The `tool.schema` step table

- Service key `tool.schema`, waterfall event `tool/schema` (`(tool, runtime) -> tool`). The review teacher's tool (the
  function the model answers with: name, description, parameter JSON Schema) is what the steps make, one after the other.
  The Consumer is `context.action_contract.runtime_tool`: `tool_service.run(plugins.HOST, cfg, runtime)`.
  `teacher.runtime_tool` is a compatibility entry point that returns it (it delegates; it builds nothing of its own).
- The steps, in their declared order: `review` (the configuration mode's tool, `action_contract._runtime_tool`),
  `decision-refs` (`flywheel_refs.decorate_tool`), `review-judgement` (`review_judgement.decorate_tool`), `review-rescue`
  (`review_rescue_cell.decorate_tool(tool, cfg)`, which calls `review_progress.decorate_tool` itself). All four are required.
  This is the chain `runtime_tool` spelled out on the trunk before E7 (`c03ed44c7`), in its order.
- A step's place is its position in `tool_service.STEPS`, never the registry order of its row (R6.3): `run` calls each
  active step row's listener itself, in the table's order. The host's own `plugins.waterfall(cfg, 'tool/schema', ...)` runs
  the same listeners in registry order; it is not this service's dispatch, and the Consumer does not use it.
- The pipe starts from `None`: the first step makes the tool, each later step receives the tool the step before it returned
  and returns the tool (in place, as the decorators do, or anew). A step that returns anything but a dict is refused.
- Step Provider contract (function form, R1.8): `STEP` (the name of the one step it fills) and the function its row names
  under `on={'tool/schema': ...}`, `(tool, runtime) -> tool`, plus the row's `enabled` and `validate_config`. A module that
  also exports a tool class (`TOOL`) is refused.
- Composition check (`tool_service.check`, before start through every step row's validator, and again in `run`): the event
  dispatches by waterfall, every listener of the event is a step Provider of a step of the table, no step is declared by
  two active rows, and every required step is declared by an active row.

## decision.transport.codex_app_server

### Purpose

The Codex app-server transport: the review teacher's conversation over the user's ChatGPT/Codex logins (one persistent
Codex thread per episode) instead of an API key. Provider module `oeh_policy.decision.codex_app_server`; the transport itself
is still `oeh_policy.codex_teacher`, which this module calls when a client or a conversation is built.

### Configuration

- Row id: `decision.transport.codex_app_server`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- The row lowers to no flat key. The flat key `review.teacher.api: codex_app_server` selects the transport, with or without
  the row; it is in every frozen configuration and its hash. A row composed while `review.teacher.api` names another
  transport, or none, is refused before start (`validate_config`, phase `backend`).
- Without the row, behaviour and every identity digest are the same as before.

### Extension points

- provide: `decision.transport`. inject: none. events: none. Active (`enabled`) when `review.teacher.api` names it.
  Every transport row is active exactly when `review.teacher.api` names it, so the service never has two active
  providers (R3.2, `Host.check`). Every transport is a row (E5), so a transport name always has its row active; only a
  name the registry does not have (refused by validation) or no review teacher leaves the service with none
  (`python -m oeh_policy.plugins explain` shows `active: []`).
- Capabilities (`CAPABILITIES`): method `teacher_codex`; credential `codex_accounts_file`; no default base_url (the block
  keeps `TEACHER_DEFAULTS["base_url"]`); `effort_scale` openai; not billed per token; brain channel, token budget, bounded
  input, exact-replay retry, `pending_image_packets`, null request timeout, prestart and thread history: yes.
- Consumers: `teacher.make_client` and `teacher.make_conversation` (through `transport_service.provider`),
  `teacher.TeacherBrain` and `contracts.validate_review` (through `transport_service.capabilities`).

### Model Experience

#### What the model sees

Unchanged. The Provider builds the very `CodexClient` and `CodexConversation` the `codex_app_server` branches built: the
client's base instructions are `teacher.runtime_prompt(runtime)`, the conversation's first text is
`codex_teacher.codex_intro(views)`, and every turn's input and output schema are `CodexConversation`'s. The model_call rows
keep `method: teacher_codex`. Proved by the R08 replay (G2: packets and calls identical) and by
`tests/test_transport_registry.py` (the request body's sha256 through the host equals the trunk's).

#### Token effect

Zero.

#### Cache effect

None. The instructions, the thread and the turn schema are the same bytes, so Codex's prompt cache sees the same prefix.

### Known Limitations and Deferred Work

- `codex_teacher.py` stays at the package root (moving it would be an identity migration, R7.6) and is still imported
  directly by `runtime.py`, `model.py`, the five `*_entry.py`, `libero_server.py`, `teacher_bridge.py`,
  `context/stage_reset.py`, `context/provider_reconstruction.py` and `perception/stmem_perception.py`; each is listed in the
  G4 allow-list of `tests/test_transport_registry.py` with the lane that removes it.
- Name tests of `codex_app_server` outside the lane-E lock files are left as they are: `runtime.py:35` (frozen until lane G),
  `model.py:74`, the `*_entry.py` prestart branches, `libero_server.py:181`, `llm_budget.py:133,152`, `context/config.py:17`,
  `context/provider_reconstruction.py:54`, `context/context_controller.py:155`, `configuration.py:75`,
  `perception/stmem_perception.py:39`; `oeh_eval/matrix.py` `REVIEW_CREDENTIAL_KEYS` and `matrix_emit.py`
  `TEACHER_PROVIDERS` duplicate the credential and display tables.
- `teacher.py:883` and `:972` still test the request body's own `transport` field; they move with the input-budget PRs
  (F3-F6).
- The Rust twin (`crates/oeh-brain/src/builtin/teacher_brain.rs` accepts only `codex_app_server` on the brain channel) is not
  driven by this registry yet; the exported transport table of R13.4 comes with A4.
- `codex_teacher` imports `TeacherFatal` / `TeacherUnavailable` from `teacher` (a Provider importing its Consumer); those
  exceptions belong in the definition, a later lane-E PR.
- The definition's modules are under `oeh_policy/decision/`, outside `source_sha256` (non-recursive) and outside the
  freeze's `identity_files`, like `memory/` and `perception/`; the recursive identity key is open question 4 of the protocol.

## decision.transport.openai_responses

### Purpose

The OpenAI Responses transport: the review teacher's conversation over `POST /v1/responses` with the user's key file, the
whole input list (with the model's encrypted reasoning) sent back each call. It is the definition's `DEFAULT`: a teacher block
that names no transport, or one the registry does not have, gets it. Provider module `oeh_policy.decision.openai_responses`;
the transport itself (`ResponsesClient`, `Conversation`) stays in `oeh_policy.teacher`, which this module calls when a client
or a conversation is built.

### Configuration

- Row id: `decision.transport.openai_responses`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- The row lowers to no flat key. The flat key `review.teacher.api` selects the transport, with or without the row;
  `validate_review` writes `openai_responses` into a block that names none, so every validated and frozen configuration of
  this transport names it, and its hash is unchanged.
- A row composed while `review.teacher.api` names another transport is refused before start (`validate_config`, phase
  `backend`). So is a row while the key is absent: the row validator runs before `validate_review` writes the default, so the
  row asks for `review.teacher.api: openai_responses` spelled out. Spelling it out changes no validated byte.
- Without the row, behaviour and every identity digest are the same as before.

### Extension points

- provide: `decision.transport`. inject: none. events: none. Active (`enabled`) when `review.teacher.api` names it, which a
  validated configuration of the default transport does; so `python -m oeh_policy.plugins explain` lists it as the active
  provider of `decision.transport` for every such configuration, composed or not. With codex's row, at most one transport row
  is active (R3.2, `Host.check`).
- Capabilities (`CAPABILITIES`, its former `LEGACY` entry): method `teacher_responses`; credential `api_key_file`; no default
  base_url (the block keeps `TEACHER_DEFAULTS["base_url"]`, OpenAI's); `effort_scale` openai; billed per token
  (`prices_usd_per_million` required); token budget and bounded input: yes; brain channel, exact-replay retry,
  `pending_image_packets`, null request timeout, prestart and thread history: no.
- Consumers: `teacher.make_client` and `teacher.make_conversation` (through `transport_service.provider` of
  `transport_service.dispatched`), `teacher.TeacherBrain` and `contracts.validate_review` (through
  `transport_service.capabilities`).

### Model Experience

#### What the model sees

Unchanged. The Provider builds the very `ResponsesClient` and `Conversation` the final, default branch of `make_client` and
`make_conversation` built: the developer message is the prompt, the first packet's intro is `teacher.first_intro(views)`, and
every request body is `Conversation.body()` (`tools`, `tool_choice: required`, `store: false`, encrypted reasoning,
`prompt_cache_key oeh-review-<episode>`). The model_call rows keep `method: teacher_responses`. Proved by the R08 replay (G2:
packets and calls identical) and by `tests/test_transport_openai_responses.py` (the conversation body and the first request
body through the host, with the key spelled out and absent, hash to the trunk's).

#### Token effect

Zero.

#### Cache effect

None. The input list, the tool and `prompt_cache_key` are the same bytes, so the provider's prompt cache sees the same prefix.

### Known Limitations and Deferred Work

- `ResponsesClient` and `Conversation` stay in `teacher.py`, and the Provider imports them from there lazily (a Provider
  importing its Consumer; listed in the G4 allow-list of `tests/test_transport_openai_responses.py`). They are the code every
  configuration of the default transport runs, and `teacher.py` is in `source_sha256` and in the freeze's `identity_files`
  while `oeh_policy/decision/` is in neither; moving them here would take the default request body out of every identity
  record (R7.6 rule 5). They move, as a declared identity migration, once the recursive identity key of protocol open
  question 4 exists. `anthropic_teacher` and `chat_teacher` also import helpers that live beside them in `teacher.py`
  (`_compact_packet_text`, `mask`, the status tables, `TeacherFatal`).
- Name tests of `openai_responses` outside the lane-E lock files are left as they are: `configuration.py:75` (review-stmem
  allows codex or responses), `perception/stmem_perception.py:41` (the stmem semantic transport), `context/offline_check.py`
  (its `--api` choices); `oeh_eval/matrix.py` `REVIEW_CREDENTIAL_KEYS` and `matrix_emit.py` `TEACHER_PROVIDERS` duplicate the
  credential and display tables, and `matrix.py:231`, `matrix_emit.py:362` repeat the default's name.
- The row validator cannot see the default `validate_review` writes, so the default transport's row needs the flat key spelled
  out (see Configuration).

## decision.transport.anthropic_messages

### Purpose

The Anthropic Messages transport: the review teacher's conversation with a Claude model over the Messages API (the official
`anthropic` SDK, streaming) with the user's key file, the whole `messages` list (with the model's thinking blocks) sent back
each call. Provider module `oeh_policy.decision.anthropic_messages`; the transport itself (`AnthropicClient`,
`AnthropicConversation`) stays in `oeh_policy.anthropic_teacher`, which this module calls when a client or a conversation is
built.

### Configuration

- Row id: `decision.transport.anthropic_messages`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- The row lowers to no flat key. The flat key `review.teacher.api: anthropic_messages` selects the transport, with or without
  the row; it is in every frozen configuration and its hash. `validate_review` writes the capability `default_base_url`
  (`https://api.anthropic.com`) into a block that gives no `base_url`, as before.
- A row composed while `review.teacher.api` names another transport, or none, is refused before start (`validate_config`,
  phase `backend`).
- Without the row, behaviour and every identity digest are the same as before.

### Extension points

- provide: `decision.transport`. inject: none. events: none. Active (`enabled`) when `review.teacher.api` names it. With the
  codex and responses rows, at most one transport row is active (R3.2, `Host.check`).
- Capabilities (`CAPABILITIES`, its former `LEGACY` entry): method `teacher_anthropic`; credential `api_key_file`; default
  base_url `https://api.anthropic.com`; `effort_scale` anthropic (`low` .. `max`); billed per token
  (`prices_usd_per_million` required); brain channel, token budget, bounded input, exact-replay retry,
  `pending_image_packets`, null request timeout, prestart and thread history: no.
- Consumers: `teacher.make_client` and `teacher.make_conversation` (through `transport_service.provider`),
  `teacher.TeacherBrain` and `contracts.validate_review` (through `transport_service.capabilities`).

### Model Experience

#### What the model sees

Unchanged. The Provider builds the very `AnthropicClient` and `AnthropicConversation` the `anthropic_messages` branches of
`make_client` and `make_conversation` built: the system prompt is the prompt, the tool is `anthropic_tool(tool)` (the strict
schema as `input_schema`), the first packet's intro is `teacher.first_intro(views)`, and every request body is
`AnthropicConversation.body()` (`tool_choice auto` with parallel calls off, `output_config.effort`, `prompt_cache_key
oeh-review-<episode>`). The model_call rows keep `method: teacher_anthropic`. Proved by
`tests/test_transport_anthropic_messages.py` (the conversation body and the first request body through the host, with the
row and without it, hash to the trunk's) and by the dispatch comparison of the PR. The R08 replay (G2) was recorded with
`codex_app_server`; it proves the shared dispatch path, not this transport's bytes.

#### Token effect

Zero.

#### Cache effect

None. The system prompt, the tool, the messages and `cache_control` are the same bytes, so the provider's prompt cache sees
the same prefix.

### Known Limitations and Deferred Work

- `AnthropicClient` and `AnthropicConversation` stay in `anthropic_teacher.py`, and the Provider imports them from there
  lazily (listed in the G4 allow-list of `tests/test_transport_anthropic_messages.py`; this Provider is now that module's
  only importer in the package). `anthropic_teacher.py` is in `source_sha256` and in the freeze's `identity_files` while
  `oeh_policy/decision/` is in neither; moving the classes here would take the Anthropic request body out of every identity
  record (R7.6 rule 5). They move, as a declared identity migration, once the recursive identity key of protocol open
  question 4 exists. `anthropic_teacher` keeps importing its helpers from `teacher.py` (`_compact_packet_text`, `mask`,
  `read_api_key`, `provider_error`, the status tables, `TeacherFatal` / `TeacherUnavailable`): a Provider's transport
  importing the Consumer, as `codex_teacher` does.
- `anthropic_teacher` repeats the capability values it was written with: `API`, `DEFAULT_BASE_URL` (the client's fallback
  when the block has no `base_url`; `validate_review` always writes one) and `EFFORTS` (the definition's
  `ANTHROPIC_EFFORTS`). They are left as they are; they change with the transport, in the same PR.
- Name tests of `anthropic_messages` outside the lane-E lock files are left as they are: `context/context_controller.py:155`
  (`{'anthropic_messages', 'claude_code'}`: the Claude transports get each reference image's encoded size, for their
  request-size prune; context lane, E6 / F8+); `oeh_eval/matrix.py`
  `REVIEW_CREDENTIAL_KEYS` and `matrix_emit.py` `TEACHER_PROVIDERS` duplicate the credential and display tables;
  `oeh-eval/ops/review/robodojo-parity/transports_dump.py` imports `anthropic_teacher` directly (an ops script outside the
  package).

## decision.transport.claude_code

### Purpose

The Claude Code transport: the review teacher's conversation with a Claude model through the user's Claude logins (a
subscription, not an API key). One persistent `claude -p` process per episode in stream-json mode holds the conversation;
each packet or correction is one user turn, and `--json-schema` constrains the turn's answer to the `robodojo_execute`
arguments, which the brain treats as a tool call. When a login reports its usage limit or refuses the login, the session
moves to the next login in the list. Provider module `oeh_policy.decision.claude_code`; the transport itself
(`ClaudeCodeClient`, `ClaudeCodeConversation`) stays in `oeh_policy.claude_code_teacher`, which this module calls when a
client or a conversation is built.

### Configuration

- Row id: `decision.transport.claude_code`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- The row lowers to no flat key. The flat key `review.teacher.api: claude_code` selects the transport, with or without the
  row; it is in every frozen configuration and its hash. The block names `claude_accounts_file` (a file listing login
  directories, never the logins) and may name `claude_program`; no prices (not billed per token); no default `base_url`
  (the block keeps `TEACHER_DEFAULTS`' one, which the CLI does not read), as before.
- A row composed while `review.teacher.api` names another transport, or none, is refused before start (`validate_config`,
  phase `backend`).
- Without the row, behaviour and every identity digest are the same as before.

### Extension points

- provide: `decision.transport`. inject: none. events: none. Active (`enabled`) when `review.teacher.api` names it. With the
  codex, responses and anthropic rows, at most one transport row is active (R3.2, `Host.check`).
- Capabilities (`CAPABILITIES`, its former `LEGACY` entry): method `teacher_claude_code`; credential
  `claude_accounts_file`; no default base_url; `effort_scale` anthropic (`low` .. `max`); not billed per token; brain
  channel, token budget, bounded input, exact-replay retry, `pending_image_packets`, null request timeout, prestart and
  thread history: no.
- `client(cfg, runtime, prompt, tool)` uses the two zero-argument callables of the Provider contract: it makes the attempt's
  `teacher/` directory (`runtime.output / "teacher"`, the process's working directory), then calls `prompt()` (the
  runtime's prompt, `--system-prompt`) and `tool()` (its `parameters`, `--json-schema`), in the order the legacy branch
  evaluated them. `conversation(...)` passes `views` on (the first packet's text names the camera views).
- Consumers: `teacher.make_client` and `teacher.make_conversation` (through `transport_service.provider`),
  `teacher.TeacherBrain` and `contracts.validate_review` (through `transport_service.capabilities`).

### Model Experience

#### What the model sees

Unchanged. The Provider builds the very `ClaudeCodeClient` and `ClaudeCodeConversation` the `claude_code` branches of
`make_client` and `make_conversation` built: the command line carries the runtime's prompt as `--system-prompt` and the
runtime tool's parameters as `--json-schema` (no built-in tools, MCP servers, settings or slash commands); each turn sends
`ClaudeCodeConversation.body()["input"]` (the first packet's intro is `claude_code_teacher.cc_intro(views)`); the
model_call rows keep `method: teacher_claude_code`. Proved by `tests/test_transport_claude_code.py` (through the host, with
the row and without it: the conversation body, the first request body and the command line hash to the trunk's) and by the
dispatch comparison of the PR. The R08 replay (G2) was recorded with `codex_app_server`; it proves the shared dispatch path,
not this transport's bytes.

#### Token effect

Zero.

#### Cache effect

None. The system prompt, the schema and every turn's content are the same bytes, so Claude Code's prompt cache sees the same
prefix.

### Known Limitations and Deferred Work

- `ClaudeCodeClient` and `ClaudeCodeConversation` stay in `claude_code_teacher.py`, and the Provider imports them from there
  lazily (listed in the G4 allow-list of `tests/test_transport_claude_code.py`; this Provider is now that module's only
  importer in the package). `claude_code_teacher.py` is in `source_sha256` and in the freeze's `identity_files` while
  `oeh_policy/decision/` is in neither; moving the classes here would take the Claude Code command line and turn content out
  of every identity record (R7.6 rule 5). They move, as a declared identity migration, once the recursive identity key of
  protocol open question 4 exists. `claude_code_teacher` imports `TeacherFatal`, `TeacherUnavailable` and `mask` from
  `teacher.py` (a Provider's transport importing the Consumer, as `codex_teacher` does) and repeats the transport's name
  (`API`).
- `thread_history` is false, as the `LEGACY` entry had it, although Claude Code keeps the session: `ClaudeCodeClient` has
  no `reset_context`, so with `context_reset_every` the brain starts a new conversation while the `claude` session keeps
  its history. Unchanged here; changing it changes behaviour and belongs to a PR of its own.
- Name tests of `claude_code` outside the lane-E lock files are left as they are: `context/context_controller.py:155`
  (`{'anthropic_messages', 'claude_code'}`: the Claude transports get each reference image's encoded size, for their
  request-size prune; context lane, E6 / F8+, fit for a capability key); `oeh_eval/matrix.py` `REVIEW_CREDENTIAL_KEYS` and
  `matrix_emit.py` `TEACHER_PROVIDERS` duplicate the credential and display tables;
  `oeh-eval/ops/review/robodojo-parity/transports_dump.py` imports `claude_code_teacher` directly (an ops script outside
  the package).

## decision.transport.openai_chat

### Purpose

The Chat Completions transport: the review teacher's conversation with any OpenAI-compatible endpoint
(`POST {base_url}/chat/completions`: Gemini, Qwen, DeepSeek, Kimi, GLM, self-hosted vLLM or SGLang) with the user's key
file. The prompt is the system message, the `robodojo_execute` tool a strict function with the call required, the whole
`messages` list sent each call; a packet that answers a call is a `tool` message with the packet text followed by a `user`
message with its camera views. Provider module `oeh_policy.decision.openai_chat`; the transport itself (`ChatClient`,
`ChatConversation`) stays in `oeh_policy.chat_teacher`, which this module calls when a client or a conversation is built. It
was the last transport in the definition's fallback table; with it a row, the table and the fallback branches are gone.

### Configuration

- Row id: `decision.transport.openai_chat`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- The row lowers to no flat key. The flat key `review.teacher.api: openai_chat` selects the transport, with or without the
  row; it is in every frozen configuration and its hash. The block names `api_key_file` (a private file holding the key,
  sent only in the Authorization header), `base_url` (required: the transport has no endpoint of its own) and
  `prices_usd_per_million` (billed per token), as before.
- A row composed while `review.teacher.api` names another transport, or none, is refused before start (`validate_config`,
  phase `backend`).
- Without the row, behaviour and every identity digest are the same as before.

### Extension points

- provide: `decision.transport`. inject: none. events: none. Active (`enabled`) when `review.teacher.api` names it. With the
  four other transport rows, at most one transport row is active (R3.2, `Host.check`).
- Capabilities (`CAPABILITIES`, its former `LEGACY` entry): method `teacher_chat`; credential `api_key_file`; no default
  base_url and `requires_base_url` (the only transport with it); `effort_scale` openai (sent as the request's
  `reasoning_effort`, left out for `none`); billed per token (`prices_usd_per_million` required); brain channel, token budget,
  bounded input, exact-replay retry, `pending_image_packets`, null request timeout, prestart and thread history: no.
- `client(cfg, runtime, prompt, tool)` calls neither callable: the system message and the tool travel in every request body.
  `conversation(...)` does not use `views` (the first packet's intro is `teacher.first_intro(views)`, as for Responses).
- Consumers: `teacher.make_client` and `teacher.make_conversation` (through `transport_service.provider`),
  `teacher.TeacherBrain` and `contracts.validate_review` (through `transport_service.capabilities`).

### Model Experience

#### What the model sees

Unchanged. The Provider builds the very `ChatClient` and `ChatConversation` the `openai_chat` branches of `make_client` and
`make_conversation` built: the system message is the prompt, the tool `chat_teacher.chat_tool(tool)`, the conversation body
`ChatConversation.body()`, and the wire payload `ChatClient._payload(body)` (`model`, `messages`, `tools`,
`tool_choice: required`, `reasoning_effort`, `max_completion_tokens`). The model_call rows keep `method: teacher_chat`.
Proved by `tests/test_transport_openai_chat.py` (through the host, with the row and without it: the conversation body, the
first request body and its wire payload hash to the trunk's) and by the dispatch comparison of the PR. The R08 replay (G2)
was recorded with `codex_app_server`; it proves the shared dispatch path, not this transport's bytes.

#### Token effect

Zero.

#### Cache effect

None. The messages, the tool and every request are the same bytes, so an endpoint's prompt cache sees the same prefix.

### Known Limitations and Deferred Work

- `ChatClient` and `ChatConversation` stay in `chat_teacher.py`, and the Provider imports them from there lazily (listed in
  the G4 allow-list of `tests/test_transport_openai_chat.py`; this Provider is now that module's only importer in the
  package). `chat_teacher.py` is in `source_sha256` and in the freeze's `identity_files` while `oeh_policy/decision/` is in
  neither; moving the classes here would take the Chat Completions request body out of every identity record (R7.6 rule 5).
  They move, as a declared identity migration, once the recursive identity key of protocol open question 4 exists.
  `chat_teacher` imports `TeacherFatal`, `TeacherUnavailable`, `mask`, `read_api_key`, `provider_error`,
  `_compact_packet_text` and the status tables from `teacher.py` (a Provider's transport importing the Consumer) and repeats
  the transport's name (`API`, also written into the body's `transport` field).
- Name tests of `openai_chat` outside the lane-E lock files are left as they are: `oeh_eval/matrix.py`
  `REVIEW_CREDENTIAL_KEYS` and `matrix_emit.py` `TEACHER_PROVIDERS` duplicate the credential and display tables;
  `oeh-eval/ops/review/robodojo-parity/transports_dump.py` imports `chat_teacher` directly (an ops script outside the
  package). `teacher.py`'s two request-body tests (`body.get("transport") == "codex_app_server"`) are F3-F6's.
- With every transport a row, the generated transport table moved to `oeh.decision_transports.v2`: no per-transport
  `source`, `row` and `module` never null. Since A4b it lives at `crates/oeh-proto/generated/decision-transports.json`
  (its only copy) and the kernel compiles it in: oeh-brain's `brain-teacher` row admits the transports whose
  `brain_channel` is true, so a Provider's `brain_channel` is now read by both channels' checks. Turning it on for another
  transport needs that transport's Rust twin in `crates/oeh-brain/src/teacher/<name>.rs` (a Rust test checks the pairing)
  and an update of the shared fixture `crates/oeh-proto/fixtures/decision_transport/brain_channel.json`.

## decision.prompt.llm_contract

### Purpose

The frozen interaction contract's sections of the review teacher's developer prompt: response timing, the context reset
(reset-policy, staged reset and its budget opt-out), the token-controlled turn, and the reference sections `q2-experience`,
`decision-refs`, `review-judgement`, `review-rescue`, `review-rescue-progress`. Provider module
`oeh_policy.decision.prompt_llm_contract` of the definition `decision.prompt` (`prompt_service.py`). The text stays where it
was: `oeh_policy/llm_interaction_contract.md`, cut by `oeh_policy.llm_contract`'s functions, both unchanged. The Provider
answers the event with the sections a runtime's prompt carries, each under the switch and from the function the hard-coded
chain of `context_controller.initial_prompt` used, which the event replaced.

### Configuration

- Row id: `decision.prompt.llm_contract`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- Always active (`enabled` is true for every configuration): it is the default Provider of every slot. The row lowers to no
  flat key; composing it only records it in `plugins.composed`. Without it composed, behaviour and every identity digest are
  the same as before.
- Which sections a prompt carries is decided by the flat keys that decided it before, all unchanged and all in the frozen
  configuration: response timing (mode `review-stmem` or `planner`, RoboDojo, `review.call_seconds` and
  `review.hold_reserve_s` given; `context.response_timing.enabled`), `review.teacher.context_policy` (`reset-policy` or a
  staged block, with `enforce_budget`), `review.teacher.request_timeout_s: null`, a v2 note in `review.notes_store`,
  `review.decision_refs`, `review.judgement`, `review.rescue_cell`, `review.rescue_progress`.
- Its validator (`validate_config`, phase `backend`) runs the definition's composition check, so an ambiguous section
  composition (two Providers on one slot, a required slot no active Provider fills, a listener that is no section Provider)
  is refused before start.

### Extension points

- provide: `decision.prompt`. inject: none. events: `prompt/sections` (collect) answered by `sections(runtime)`. `SLOTS`: all
  eight slots of the table.
- A later section row listens on `prompt/sections` and declares the slots it fills in `SLOTS`, without providing
  `decision.prompt` (one active Provider per service key, R3.2). It may only add a slot of the table (a new slot is a line in
  `prompt_service.SLOTS`, at the place the text belongs); a slot this row declares cannot be taken by a second row (see Known
  Limitations).
- Consumer: `context.context_controller.initial_prompt`, through `plugins.collect` and `prompt_service.render` (it imports
  none of the section switches).

### Model Experience

#### What the model sees

Unchanged. The developer prompt is byte-identical for every configuration: same sections, same order, same separators.
Proved by `tests/test_decision_prompt.py` against digests computed on the trunk `ac10d2d83`: every combination of every
switch the sections read over three configuration modes and two benchmarks (4608 stub runtimes, 2048 distinct prompts, one
aggregate sha256), 15 frozen mode-review compositions (validated, frozen, reloaded; five transports and every section
switch, alone and together), and the chain spelled out byte for byte. A swapped section order or a changed separator turns
those digests red. The PR also rendered every make_spec level, the G1 frozen configurations and the node's frozen
configurations on both trees, and replayed R08 (G2).

#### Token effect

Zero. The prompt's bytes, and so its token count, are unchanged.

#### Cache effect

None. The developer prompt is the cached prefix of every call; it is the same bytes, so a provider's prompt cache sees the
same prefix.

### Known Limitations and Deferred Work

- Only the sections after the base are the event's. The base stays in `context_controller`: the planner chain
  (`planner_contract`, `teacher_context.md`, `interaction_contract` and the active-view, planner-wait, endpoint-feedback,
  planner-code, python-cells, WAM-default and geometry-query sections), the gen72 review prompt and the review-stmem prompt
  (the bounded prompt, the memory policy, the token allowance line) from `teacher/*.md`, the execution contract, and the
  RoboDojo terminal contract. Each branches on the configuration mode, which stays core (R9.2) until lane G; they become
  slots or Providers with it. The duplicated ledger predicate that picks the bounded prompt (`_initial_prompt`, F3's note in
  `oeh_policy/README.md`) is still there.
- Section contributors besides the key's Provider listen without providing the key; whether several contributors share
  one service key is the protocol's open question 14. This row declares every slot, so replacing one frozen section (an
  experiment's own text for `review-judgement`, say) needs a yield rule like D2's locate rows: today such a composition is
  refused (slot claimed twice), never resolved silently.
- The event's signature is `(runtime) -> ((slot, text), ...)`, not the `(order, text)` of `exp/planner-plugins`; a listener
  ported from there declares `SLOTS` and answers slot names, or is refused before start.
- `oeh_policy/decision/` is outside `source_sha256` and outside a non-planner configuration's `identity_files`, as the
  chain was before E6 (it was in `context/`, also outside). A mode-review run records its prompt through
  `teacher.prompt_identity` (the `teacher/*.md` files and the base prompt's sha256) and `llm_contract.py` through
  `source_sha256`; only a planner run and a run with v2 notes record the whole prompt's sha256. So a change of the slot table
  would change no mode-review identity record; the pinned digests of `tests/test_decision_prompt.py` are what guard it.
- A row whose `enabled` is false changes nothing: the required slots are then unfilled and the composition is refused
  before start. A registry without this row (a test's) is refused at the first render, not at validation, since no row's
  validator runs the check then.

## tool.schema.review

### Purpose

The first step of the review teacher's tool: the configuration mode's tool. Provider module `oeh_policy.decision.tool_review`
of the definition `tool.schema` (`tool_service.py`). The tool is built where it was, by `context.action_contract._runtime_tool`,
unchanged: `review.tool_spec` for the method's arms and gripper (mode `review`, the gen72 review tool); under `review-stmem`
and `planner` the bounded `steps`, the memory tool, the context-control action under the staged reset and, under `planner`,
`planner.decorate_tool`, the `after_action` choice and the active view; then the planner code, the python cells and the
geometry query. Those additions branch on the configuration mode, which stays core until lane G (R9.2), so they stay inside
this step.

### Configuration

- Row id: `tool.schema.review`; no `config` (`config_schema` `registry.NO_CONFIG`: absent, `null` or `{}`).
- Always active (`enabled` is true for every configuration): the step is required and this row fills it. The row lowers to
  no flat key; composing it only records it in `plugins.composed`. Without it composed, behaviour and every identity digest
  are the same as before.
- What the tool holds is decided by the flat keys that decided it before, all unchanged: `mode`, the method's arms and
  gripper, `review.limits`, `semmem.policy`, `review.teacher.context_policy`, `active_view`, `review.planner_code`,
  `review.planner_python_cells` (and `planner_python_cell_rows`), `review.query_geometry`.
- Its validator (`validate_config`, phase `backend`) runs the definition's composition check.

### Extension points

- provide: `tool.schema`. inject: none. events: `tool/schema` (waterfall) answered by `tool(value, runtime)`; `STEP` is
  `review`. As the first step it receives `None`.
- Consumer: `context.action_contract.runtime_tool`, through `tool_service.run` (it imports none of the decorators).

### Model Experience

#### What the model sees

Unchanged. The tool is byte-identical for every configuration (name, description, parameter JSON, key order, which
decorators apply under which switch). Proved by `tests/test_tool_schema.py` against digests computed on the trunk
`c03ed44c7` over the tool as a transport serializes it (keys in insertion order): every combination of every switch the
tool reads (2904 stub runtimes over three configuration modes, 686 distinct outcomes, refusals included, one aggregate
sha256), 21 frozen mode-review compositions (validated, frozen, reloaded; five transports and every decorator switch, the
rescue cell's own keys among them), and the chain spelled out byte for byte. A swapped step order, a dropped step or a pipe
in registry order turns those digests red. The PR also rendered the G1 frozen configurations, every make_spec level and
the node's frozen configurations on both trees, and replayed R08 (G2).

#### Token effect

Zero. The tool's bytes, and so its token count, are unchanged.

#### Cache effect

None. The tool is part of every call's cached prefix; it is the same bytes, so a provider's prompt cache sees the same
prefix.

### Known Limitations and Deferred Work

- The configuration mode's additions are one step, not one row each: `planner.decorate_tool` (and the after-action choice,
  the active view, the planner code, the python cells, the geometry query) run inside `_runtime_tool` between the memory
  tool and the decorators, under `if` branches on `mode`. Making each a step means splitting those branches, which is
  mode ownership (R9.2, lane G); the intent modes they append (`wam`, `hold`, `code`, `observe` ...) become
  `decision.intent` there. Until then a step cannot be placed inside the mode's tool.
- The Provider imports the Consumer module's private `_runtime_tool`; the function moves with lane G.
- `oeh_policy/decision/` is outside `source_sha256` and outside a non-planner configuration's `identity_files`, as
  `context/action_contract.py` (where the chain was) is. A planner run records the tool's sha256
  (`identity.review.teacher_prompt.tool_sha256`); a mode-review run records none, so the pinned digests of
  `tests/test_tool_schema.py` are what guard it.

## tool.schema.decision_refs

### Purpose

The step `decision-refs` of the review teacher's tool: the flywheel's decision references. Provider module
`oeh_policy.decision.tool_decision_refs`, a thin row over `oeh_policy.flywheel_refs` (unchanged): under its switch the step
is `flywheel_refs.decorate_tool`, which adds the required parameter `decision_refs`; otherwise it passes the tool on.

### Configuration

- Row id: `tool.schema.decision_refs`; no `config` (`registry.NO_CONFIG`). Always active; lowers to no flat key.
- Switch: `review.decision_refs: true` (`flywheel_refs.enabled`, validated by `flywheel_refs.validate_config` as before:
  it needs `review.notes_store` or `review.planner_python_cells`).
- Its validator runs the definition's composition check.

### Extension points

- provide: none (one active Provider per key, R3.2; open question 14). inject: none. events: `tool/schema` answered by
  `tool(value, runtime)`; `STEP` is `decision-refs`.

### Model Experience

#### What the model sees

Unchanged: with the switch, the `decision_refs` parameter (`flywheel_refs.schema()`) after the mode's tool's parameters and
before `judgement`, and `decision_refs` appended to `required`, as before. See `tool.schema.review` for the proof.

#### Token effect

Zero against the trunk (same bytes).

#### Cache effect

None.

### Known Limitations and Deferred Work

- The prompt section that explains the parameter is `decision.prompt`'s slot `decision-refs` (E6), under the same switch;
  the two rows are not tied to each other.

## tool.schema.review_judgement

### Purpose

The step `review-judgement` of the review teacher's tool: the teacher's judgement of the fresh proposal. Provider module
`oeh_policy.decision.tool_review_judgement`, a thin row over `oeh_policy.review_judgement` (unchanged): under its switch the
step is `review_judgement.decorate_tool`, which adds the required parameter `judgement`; otherwise it passes the tool on.

### Configuration

- Row id: `tool.schema.review_judgement`; no `config` (`registry.NO_CONFIG`). Always active; lowers to no flat key.
- Switch: `review.judgement: true` (`review_judgement.enabled`; mode `review` only, by its validator as before).
- Its validator runs the definition's composition check.

### Extension points

- provide: none (R3.2). inject: none. events: `tool/schema` answered by `tool(value, runtime)`; `STEP` is
  `review-judgement`.

### Model Experience

#### What the model sees

Unchanged: with the switch, the `judgement` parameter (`review_judgement.schema()`) after `decision_refs` and before
`rescue`, and `judgement` appended to `required`, as before. See `tool.schema.review` for the proof.

#### Token effect

Zero against the trunk (same bytes).

#### Cache effect

None.

### Known Limitations and Deferred Work

- The rescue cell's step rewrites this parameter's description and needs it: with `review.rescue_cell` and without
  `review.judgement` the rescue step raises `KeyError: 'judgement'`, as the chain did (the validators refuse that
  configuration). The order judgement-before-rescue is the table's.

## tool.schema.review_rescue_cell

### Purpose

The step `review-rescue` of the review teacher's tool: the restricted rescue cell. Provider module
`oeh_policy.decision.tool_review_rescue_cell`, a thin row over `oeh_policy.review_rescue_cell`, which E7 does not edit (it is
`decision.cell`'s, lane G / L4): under its switch the step is `review_rescue_cell.decorate_tool(tool, cfg)` as it is, which
adds the intent mode `rescue`, the parameter `rescue`, rewrites the `steps` and `judgement` descriptions, appends the
takeover-program, rescue-auto and model-callable rescue-skill text, and calls `review_progress.decorate_tool` itself under
`review.rescue_progress` (the `watch` object). Otherwise it passes the tool on.

### Configuration

- Row id: `tool.schema.review_rescue_cell`; no `config` (`registry.NO_CONFIG`). Always active; lowers to no flat key.
- Switch: `review.rescue_cell: true` (`review_rescue_cell.enabled`). What the step adds reads, unchanged,
  `review.rescue_cell_rows`, `review.takeover_program` (and its `observed_only`), `review.rescue_auto.model`,
  `review.rescue_skills` (model cells, primitives) and `review.rescue_progress`.
- Its validator runs the definition's composition check.

### Extension points

- provide: none (R3.2). inject: none. events: `tool/schema` answered by `tool(value, runtime)`; `STEP` is `review-rescue`.

### Model Experience

#### What the model sees

Unchanged: with the switch, the same `rescue` mode and parameter, descriptions and texts, after `judgement`, as before. See
`tool.schema.review` for the proof; the stub matrix runs every combination of the keys listed under Configuration.

#### Token effect

Zero against the trunk (same bytes).

#### Cache effect

None.

### Known Limitations and Deferred Work

- The seam stops at `review_rescue_cell.decorate_tool`: the rescue progress watch (`review_progress.decorate_tool`) is
  called inside it, not a step of its own, and the rescue cell's intent mode `rescue` is appended there, not through
  `decision.intent`. Both move with `decision.cell` (lane G / L4), which also owns `review_rescue_cell.py`.

## tool.schema.general_neutral

### Purpose

The step `general-neutral` of the review teacher's tool: the general profile's neutral tool texts. Provider module
`oeh_policy.decision.tool_general_neutral`, a thin row over `oeh_policy.general.profile` (unchanged): under its switch the
step is `general.profile.neutral`, which rewrites the texts that named an earlier base model so that they name the base
policy; otherwise it passes the tool on. It came from the general trunk (v0.1 `282b8341a`), where `neutral()` was the last
call of the hard-coded chain in `context.action_contract.runtime_tool`.

### Configuration

- Row id: `tool.schema.general_neutral`; no `config` (`registry.NO_CONFIG`). Always active; lowers to no flat key.
- Switch: `review.profile: general` (`general.profile.enabled`).
- Its validator runs the definition's composition check.

### Extension points

- provide: none (R3.2). inject: none. events: `tool/schema` answered by `tool(value, runtime)`; `STEP` is
  `general-neutral`, the last step of the table.

### Model Experience

#### What the model sees

Under the general profile: the same tool bytes as v0.1, because the step runs last, where v0.1 called `neutral()`. Outside
the profile: nothing changes.

#### Token effect

Zero against v0.1 (same bytes) and zero outside the profile.

#### Cache effect

None.

### Known Limitations and Deferred Work

- It must stay the last step: a step added after it would see neutral texts, and one added before it would have its own
  texts rewritten. The general profile's other parts (prompt, primitives, program sandbox, locate) are not rows yet.

## decision.prompt.general

### Purpose

The Provider of `decision.prompt` under the general profile: it fills every slot with no section. Provider module
`oeh_policy.decision.prompt_general`. Under `review.profile: general` the base prompt is the general profile's one prompt
for every task (`oeh_policy.general.prompt`), which carries its own judgement and program text; v0.1 (`282b8341a`)
appended nothing to it, and with this row the plugin trunk appends nothing either.

### Configuration

- Row id: `decision.prompt.general`; no `config` (`registry.NO_CONFIG`). Lowers to no flat key.
- Switch: `review.profile: general` (`general.profile.enabled`). `decision.prompt.llm_contract`'s switch is the
  opposite, so exactly one of the two provides `decision.prompt`.
- Its validator runs the definition's composition check.

### Extension points

- provide: `decision.prompt`. inject: none. events: `prompt/sections` answered by `sections(runtime)` with `()`;
  `SLOTS` is every slot of the definition.

### Model Experience

#### What the model sees

Under the general profile: the general prompt alone, v0.1's bytes. Outside the profile this row is off and nothing
changes.

#### Token effect

Zero against v0.1. Against the trunk's default Provider under the same configuration: the judgement and rescue contract
sections (about 4.6 kB) are not appended; the general prompt has its own text for both.

#### Cache effect

None.

### Known Limitations and Deferred Work

- A section added to the definition later is filled by this row with nothing under the general profile: a general
  version that wants it must change this row, on purpose.

## decision.transport.dsh

### Purpose

DeepSeek Harness (DSH) drives the review teacher's conversation: one headless DSH process per episode, in a fresh DSH
home, holds the history and its compaction; OEH holds the episode (packets, validation, retries, guard, programs). Provider
module `oeh_policy.decision.dsh`; the transport is `oeh_policy.dsh_teacher` (`DshClient`, `DshConversation`) with the
stdio MCP bridge `oeh_policy.dsh_bridge_mcp` that DSH runs.

### Configuration

- Row id: `decision.transport.dsh`; no `config`. Switch: `review.teacher.api: dsh`. Lowers to no key.
- Teacher keys: `codex_accounts_file` (the Codex login directories; each episode gets the first login's access token in
  its own credential file, never a refresh token), `model`, `reasoning_effort` (OpenAI scale), `request_timeout_s` (the
  wait for each decision), optional `dsh_program` (default `dsh`).

### Extension points

- provide: `decision.transport`. inject: none. The generated DSH profile (`dsh_teacher.profile_patch`) is the place where
  DSH rows are turned on or off (`DISABLED_ROWS`, each with its reason).

### Model Experience

#### What the model sees

- System prompt: DSH's own sections, then the frozen prompt byte for byte as the MCP server's instructions.
- One user message, the same for every task (`dsh_teacher.intro`), then tool calls: `robodojo_start` once, then
  `robodojo_execute` per packet, whose result is the next packet (packet JSON, then the camera views) or the runtime's
  error text for an invalid decision.
- Tools: those two only. Every DSH tool and cross-session feature is off (`DISABLED_ROWS`).

#### Token effect

DSH's system sections and the tool-call framing are added. History is DSH's (native compaction and image offload), not
v0.1's six-image window and 180k-token pruning.

#### Cache effect

The provider's prompt cache follows DSH's request assembly; `transport: auto` sends WebSocket deltas, so no step
re-sends the history's images.

### Known Limitations and Deferred Work

- A timeout or a dead DSH process fails the decision as an unavailable teacher; there is no in-session retry yet.
- If the model ends its turn with text instead of a call, the process exits and the episode's teacher is unavailable.
- DSH's request-image projection may re-encode an opaque PNG (its JPEG/WebP quality ladder): to be measured on the wire
  in the offline equivalence (criterion 1, item 3).
- Adding the row adds `dsh` to `crates/oeh-proto/generated/decision-transports.json`, which the kernel compiles in: a node
  running `api: dsh` needs a kernel built from this tree.
