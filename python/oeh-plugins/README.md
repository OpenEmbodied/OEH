# oeh-plugins

The in-process plugin host that OEH's Python packages share. The rules live in [`docs/plugin-protocol.md`](../../docs/plugin-protocol.md)
(§3 manifest, §4 lifecycle, R5.8 config schema, R5.10 snapshot, §6 events, §12 A1, A2 and A3, R1.8 capabilities of a
service-class Provider: A5; the generated module graph of §12 A4 is a repository tool, see the end of this file). This README
is the package contract that protocol §10 asks for.

## Purpose

A consumer package (`oeh_policy`, `oeh_eval`) builds one `Host` from three things: its event table, a callable that returns
its manifests, and optionally a `prepare` hook. Parts then reach each other through that host instead of importing each
other. The host knows no part. Every row's behaviour is in its own module, and the host only:

- lists manifests and refuses unknown events, unknown kinds and duplicate ids;
- checks a manifest's `config_schema` when the manifest is built, and refuses a row's config outside it
  (`Manifest.check_config`), naming the row and the JSON pointer;
- checks the shape of a manifest's `capabilities` when the manifest is built (A5) and carries them; which keys a service
  takes is its Service Definition's rule, checked by the binding;
- answers which plugin is active for a configuration (`enabled(cfg)`), and which module provides a service;
- dispatches events by the mode the event table declares (emit, waterfall, bail, collect, plus the async emit and bail);
- runs every row's validator, active or not, and refuses a configuration whose active plugins inject a service that no
  active plugin provides, or in which two active plugins provide one service (R3.2) (`check`);
- describes a configuration as data without running anything (`snapshot`, A3): every row and whether it is active, each
  service's providers, the missing injects and each event's listeners;
- runs the lifecycle, but only for a caller that asks: `activate(cfg)` applies the active plugins and returns an
  `Activation` that owns everything they registered. `Activation.dispose()` undoes it.

## Configuration

The host has no configuration key and no row id of its own. Rows (`plugins: {profile, bundles, rows}`) are composed by the
bindings: `oeh_policy.plugins.bundles.compose`, which lowers rows onto flat keys before any validator runs. The binding
packages are:

| Binding | Event table | Manifests | `prepare` |
|---|---|---|---|
| `oeh_policy.plugins` | `EVENTS` in `oeh_policy/plugins/__init__.py` | `registry.plugins()`: built-in rows, entry-point backends, discovered `oeh_backend_<name>` packages | `registry.adopt`: the entry-point cache and the discovered backend row of the configuration |
| `oeh_eval.plugins` | `bench/launch_env`, `bench/judge` | one `bench.<name>` row per registered benchmark | none |

Manifest fields (`Manifest`). The schema mapping is protocol appendix A.

| Field | Default | Meaning |
|---|---|---|
| `id`, `module`, `package` | — / — / `None` | row id; the module that implements it, under `package` (`None`: the binding's package; `''`: absolute) |
| `kind` | `method` | `method backend perception truth bench` |
| `inject`, `provide` | `()` | service keys needed and provided |
| `enabled`, `validate`, `phase` | `enabled`, `validate_config`, `review` | module function names: switch, validator (`None`: none), validator pass |
| `queries`, `modes`, `client` | `{}`, `()`, `None` | policy-binding surfaces (primitive queries, motion modes, native client wrapper) |
| `on` | `{}` | event to module function name (listeners) |
| `apply` | `None` | lifecycle: module function `apply(ctx, cfg)`. It registers through `ctx` and must provide every key in `provide` |
| `dispose` | `None` | lifecycle: module function `dispose(ctx)`, run first when the plugin is disposed |
| `config_schema` | `None` | JSON Schema of a row's `config`, in the subset below (A2). `None`: the plugin's validator is the only check, as before A2 |
| `capabilities` | `None` | the fixed capabilities of a service-class Provider (A5, below): `{key: boolean \| integer \| number \| string}`, kept as a copy. `None`: the row declares none |

### Capabilities of a service-class Provider (A5)

Protocol R1.8 (ruling of 2026-11-10): a Provider in the service-class form declares its capabilities in its manifest, as the
complete locked key set of its Service Definition with fixed values; a function-form Provider returns them from
`capabilities(cfg)` instead.

- **The host checks the shape.** `Manifest(...)` raises `ValueError('<id>: ...')` when `capabilities` is not an object,
  when a key is not lower case (`[a-z][a-z0-9_]*`, the shared schema's `propertyNames`), or when a value is not a boolean,
  integer, finite number or string. It stores a copy, so a caller's later change to its dict does not reach the manifest.
- **The binding checks the key set and reads them.** In `oeh_policy`, the class rows (`backends.classes`) of
  `policy.backend` read them: `oeh_policy.backends.capabilities(cfg)` is the selected class row's manifest `capabilities`,
  checked against `CAPABILITY_KEYS` (exact key set, each value of its type), or `None` when the manifest declares none;
  for a module row it is `capabilities(cfg)`, as before. `registry.class_row(name, capabilities=...)` refuses a declaration
  outside the locked set when the row is built, and `validate_config` refuses a module row whose manifest declares
  capabilities as well (R1.8: one of the two would be read and the other dropped).
- **Where a class row's capabilities come from.** Only from its manifest. The rows the registry builds itself, from an entry
  point (`name = "pkg:Class"`) or from a package discovered on PYTHONPATH (`oeh_backend_<name>.BACKEND`, load_backend's
  `module:attr`), declare none: nothing there can be read without importing the distribution, and the WallX class could not
  declare fixed values anyway (its `chunk_steps` follows `backend.replan`). A class backend with fixed capabilities is a
  row written in `registry.BUILTIN`, `class_row('<name>', capabilities={...})`; load_backend still resolves its class.
- **The document.** `Manifest.document()` writes `capabilities` only when declared, as it does `config_schema`; the shared
  schema reads an absent field as "declares none".
- **A class row's switch and validator.** `class_row()` now names them `enabled_<name>` (for a name that is not ASCII
  letters, digits and `_` starting with a letter, `enabled__` and the name's UTF-8 bytes in hex) and `validate_config`, so
  every class row's document passes the shared schema except a `module:attr` row's `id` (see Known Limitations).

### Config schema (A2)

`config_schema.py` is a built-in validator with no dependency. The node's launch Python takes PYTHONPATH by override, so a
third-party package such as `jsonschema` may not import there, and adding one would change the lock and the identity.

- **The subset.** `type properties required additionalProperties enum const minimum maximum items minItems maxItems
  pattern`, each with its JSON Schema 2020-12 meaning:
  - an integer is a number with no fractional part, so `1.0` is an integer;
  - a boolean is never a number;
  - `enum` and `const` compare JSON values, so `1` equals `1.0` and `true` does not equal `1`;
  - `pattern` searches with Python `re`, unanchored, as `jsonschema` does.
- **Annotations.** `title`, `description` and `$comment` are accepted and constrain nothing.
- **Refused when the manifest is built.** `Manifest(...)` raises `ValueError('<id>: config_schema<pointer>: <reason>')` for:
  - any other keyword, such as `oneOf`, `$ref`, `format` or `uniqueItems`. A schema the host cannot fully check must not
    look checked;
  - `default`. The host applies no default (R5.8); only the plugin's validator fills one;
  - a schema, or a subschema, that is not a JSON object. The boolean schemas are not in the subset, but
    `additionalProperties` still takes a boolean;
  - a malformed keyword value: an unknown type name, duplicate `required` keys, an empty `enum`, a negative `minItems`,
    a regular expression that does not compile.
- **Checking a config.** `Manifest.check_config(config)` raises `ValueError('plugin <id>: config<pointer>: <reason>')` at
  the first violation, in document order. The value's own keywords come first, then an object's required keys, then its
  keys in the order the config lists them, then an array's length and items. The pointer is RFC 6901, for example
  `config/server/port` or `config/a~1b`. The config is never changed, and a manifest without a schema checks nothing.
- **Where it runs.** The `oeh_policy` binding calls `check_config` in `bundles._chosen`, for the last row of each id,
  disabled rows included, before any row lowers. That is the first step of `contracts.validate_config`, so a wrong config
  is refused before every validator and before any `activate` or apply. A frozen file is checked again on reload.
- **Rows that declare one.** `memory.clock` and `memory.store` use `registry.NO_CONFIG`
  (`{"type": ["object", "null"], "additionalProperties": false}`): config absent, `null` or `{}`, exactly what their
  validators accept. No other built-in row has a schema, because the subset cannot state their validators' rules
  precisely (for example distinct labels, or the backend block's many keys).

### One active provider per service (R3.2, A3)

`check(cfg)` refuses a configuration in which two active plugins provide the same service key:
`service <key> has <n> active providers [<ids>]; a service takes one active provider (R3.2)`. Before A3, `service(cfg, key)`
answered with the first in registry order and dropped the other without a word; only the backend had its own check in the
binding (`plugins compose one backend`). The check runs where the missing-inject check runs, after it: last in
`contracts.validate_config`, and in `activate` before anything is applied. Registered providers that are not active are
allowed (`scene.poses` has two, the truth and the perception, told apart by kind). Every service key is single-provider: no
key that many plugins feed exists yet (see Known Limitations).

Scan at A3 (trunk `f79faf03d`): no built-in row and no configuration the gate kit freezes (130) has two active providers of
one service. `perception.pose_provider` cannot be active in a valid configuration today, because
`review.rescue_skills.pose_provider` admits only `truth`, so `scene.poses` has at most the truth provider active.

### Effective-configuration snapshot (A3)

`Host.snapshot(cfg)` reads the configuration as given. It runs no validator, no apply and no listener, and it refuses
nothing: a missing inject or a second active provider is listed, so a configuration `check` refuses can still be explained.
Its fields (schema `oeh.plugin_snapshot.v1`):

| Field | Content |
|---|---|
| `schema`, `host` | `oeh.plugin_snapshot.v1`; the binding package |
| `rows` | every registered manifest in registry order: `{id, kind, active}` |
| `manifests` | every registered manifest as an `oeh.plugin_manifest.v1` document (`Manifest.document`) |
| `services` | `{key: {active: [ids], registered: [ids]}}` for every key a manifest provides or injects; ids in registry order, so `active[0]` is what `service` answers |
| `missing_injects` | `[{plugin, service}]`: what an active plugin injects and no active plugin provides |
| `events` | `{event: {mode, listeners: [ids]}}` for every event of the table, listeners in dispatch order |

The `oeh_policy` binding's `explain(value)` (`oeh_policy/plugins/effective.py`) validates the configuration first, exactly
as `oeh_policy.cli check` does, so an invalid configuration fails with `validate_config`'s own error. It then adds:

| Field | Content |
|---|---|
| `profile`, `bundles`, `composed` | the composition `validate_config` recorded (`development`, `[]`, `[]` without `plugins`) |
| `rows[].origin` | `{layer, source, overridden}`. `layer` is `rows` (source `plugins.rows[i]`), `bundle` (the bundle's name), `flat_key` (no row; the dotted flat key the part reads), or `default` (nothing names it; source `null`). `overridden` lists earlier rows of the same id, earliest first |
| `rows[].disabled`, `rows[].config` | the chosen row's `disabled` and `config`; for `flat_key`, the flat key's validated value; redacted |
| `rows[].lowered_to` | the flat keys composition wrote for the row, as dotted paths (`review.sim_truth`, `backend`) |
| `plugins_sha256` | `bundles.identity(cfg)`, only for a configuration with `plugins` (`null` otherwise, as the runtime records it) |
| `configuration_sha256` | `digest(validate_config(value))`, as `cli check` prints it |

- **Command line.** `python -m oeh_policy.plugins explain <config.json>` prints `dumps(explain(value))`: keys sorted,
  two-space indent, one trailing newline. On a refusal it prints `ValueError: <validate_config's message>` to stderr and
  exits 1, with nothing on stdout.
- **Deterministic.** The same configuration and registry give the same bytes, whatever the key order of the input. Nothing
  reads a clock or the environment. `plugins_sha256` reads the source files, as the runtime does.
- **Secrets.** A key whose name matches `(?i)(api[_-]?key|token|secret|password|passwd|authorization|credential|cookie)`
  has its value replaced by `"<redacted>"` at any depth of a row's config. No digest of it is kept, and no credential file
  is read. The pattern is broad on purpose (`max_output_tokens` is redacted too).
- **Identity.** The snapshot is in no identity: `configuration_sha256` and every frozen file are unchanged, and nothing
  writes the snapshot.

## Extension points

- **Stateless calls** (unchanged by the lifecycle): `plugins`, `manifest`, `names`, `active`, `provider`, `providers`,
  `service`, `emit`, `aemit`, `waterfall`, `bail`, `abail`, `collect`, `query`, `motion`, `wrap_client`, `validate`,
  `check`. Each call is a pure function of the configuration.
- **Config schema** (`config_schema.py`, A2): `Manifest.check_config(config)` for a binding that composes rows;
  `check_schema(schema)` and `violation(instance, schema) -> (pointer, reason) | None` underneath it.
- **Snapshot** (`snapshot.py`, A3): `Host.snapshot(cfg) -> dict`; `Manifest.document() -> dict` (one manifest as an
  `oeh.plugin_manifest.v1` document, appendix A); `redact(value)` and `dumps(snapshot)` for a binding that adds row
  configs. The `oeh_policy` binding's full snapshot is `oeh_policy.plugins.explain(value)`, on the command line
  `python -m oeh_policy.plugins explain <config.json>`.
- **Lifecycle** (`lifecycle.py`):
  - `Host.activate(cfg) -> Activation`. The steps, in order:
    1. The binding's `prepare` runs.
    2. `check(cfg)` runs.
    3. The active plugins are applied in dependency order: each plugin comes after the plugins that provide what it
       injects, and otherwise registry order holds. An inject cycle is refused.
  - Applying one plugin registers its `on` listeners, calls `apply(ctx, cfg)` if the manifest names one, and otherwise
    registers the module as the service of every key in `provide`. This is what `Host.service` returns for it.
  - If `apply` raises or leaves a declared key out, everything applied so far is disposed, and then `ApplyError` names
    the plugin. A failed plugin's `dispose` hook is not run, because the hook is the counterpart of a completed apply.
  - `Context`, the object an `apply` receives:
    - `provide(key, value)`: `key` must be declared in the manifest.
    - `on_dispose(fn)`: if registered after the plugin is disposed, `fn` runs at once.
    - `spawn_process(args, stop_seconds=5.0, **popen)`: on dispose the process gets terminate, then a wait of
      `stop_seconds`, then kill, then another wait of `stop_seconds`.
  - `Activation` offers:
    - `service(key)`;
    - `registrations()`: the live plugins, services, listeners, pending effects and held keys;
    - dispatch with the same modes, listeners and order as the stateless host;
    - `hold(key, release)` and `on_dispose(fn)`, for the binding;
    - `dispose(plugin_id=None)`.
  - `dispose()` with no argument:
    1. Every plugin, last applied first. Within one plugin, the `dispose` hook runs first, then its own effects, last
       registered first.
    2. Then the binding's held entries. An entry is released only when the last live activation that holds it is
       disposed.
    3. After that, `service` and dispatch raise `RuntimeError`.
  - `dispose(plugin_id)` disposes that plugin and the live plugins that inject what it provides, dependents first.
  - Every disposer runs even when one raises. The failures are then raised together as `DisposeError`, which has an
    `errors` list. Disposing a second time does nothing.
- **Events**: the host owns no event. Each binding's table lists its events with their modes.
- **Capabilities** (A5): the host declares none of its own. It carries a manifest's `capabilities` and writes them into
  `Manifest.document()`; the binding's Service Definition reads and checks them (`oeh_policy.backends.capabilities`).

## Model Experience

### Plugin host and lifecycle

#### What the model sees
None, as the host only routes. It adds no prompt section, tool-schema field or packet field. Model-visible bytes come
only from the listeners and providers of the plugins a configuration activates, and each plugin's README states them. An
`Activation` dispatches the same listeners, in the same registry order and with the same mode, as the stateless host for
that configuration. So a Consumer that moves from `Host.emit(cfg, ...)` to `activation.emit(...)` changes no byte.
`dispose` runs after the model's last call and sends nothing to it.

#### Token effect
Zero.

#### Cache effect
None. Listener order is registry order, never row order or apply order, so the bytes a listener chain produces keep a
stable prefix. Activating or disposing never invalidates a Codex app-server or provider prefix cache, because nothing it
does reaches the model.

### Row config schema (A2)

#### What the model sees
None, as the check only accepts or refuses a configuration before start. It changes no byte of the configuration: no
default is filled in and nothing is normalized. A configuration it accepts runs exactly as it did before A2.

#### Token effect
Zero.

#### Cache effect
None. Nothing the check does reaches the model.

### One active provider per service and the snapshot (A3)

#### What the model sees
None. The R3.2 check only accepts or refuses a configuration before start, and no configuration that validated before A3
is refused by it (the scan above). The snapshot is read by a person or a tool, never by the model, and nothing writes it
into a configuration, a prompt or a packet.

#### Token effect
Zero.

#### Cache effect
None. Nothing either part does reaches the model.

### Capabilities of a service-class Provider (A5)

#### What the model sees
None. A capability is read by orchestration code (the policy gateway's head-frame switch, `Model.capabilities`), never
written into a prompt, a tool schema or a packet. No row on the trunk declares manifest capabilities (the WallX class row
declares none, `backend.openwam` is the function form), so every configuration reads the same capabilities as before A5,
and the gateway keeps `OEH_ACK_HEAD_FRAME` for WallX. A class row renaming its switch (`enabled_wallx`) changes no
configuration and no byte the model receives.

#### Token effect
Zero.

#### Cache effect
None. Nothing the field does reaches the model.

### Generated module graph and transport table (A4, A4b)

#### What the model sees
None. `scripts/plugins/gen-plugin-graph.py` reads manifests and source files and writes `docs/plugin-graph.md`,
`scripts/plugins/plugin-graph.json` and `crates/oeh-proto/generated/decision-transports.json` for people and CI. No Python
code reads them at run time. Since A4b the kernel compiles the transport table in (`oeh-proto`, `include_str!` at build
time), and oeh-brain's `brain-teacher` row admits the transports whose `brain_channel` is true instead of a hand-written
name. Today that is `codex_app_server` alone, as before, and a refusal reads byte for byte as before. No prompt, tool
schema, packet or configuration changes.

#### Token effect
Zero.

#### Cache effect
None. Nothing the generator or the compiled table does reaches the model.

## Known Limitations and Deferred Work

- **Nothing activates a configuration yet.** The runtime, teacher, deploy and campaign code use the stateless calls, and
  no existing configuration calls `activate` or `dispose`, so runs and identities are unchanged (G1). Disposing at the
  end of an episode needs a call site in `oeh_policy/runtime.py`, which stays frozen until the L4 phase. That call site
  is a follow-up.
- **`registry.DISCOVERED` is still a module-level dict.** `validate_config` discovers the backend row before any
  activation exists. The activation adopts that row and removes it on dispose, which is what protocol R2.6 asks for. To
  move discovery fully under the activation, `validate_config` would have to run inside one; that changes
  `contracts.py`, a lock file of lanes E and F. After a dispose, the row is gone until something discovers it again:
  `validate_config`, `backends.select` and `compose` do, but `bundles.identity` does not, so compute `plugins_sha256`
  before disposing or after revalidating.
- **Teardown removes registrations. It does not prove that devices or remote work stopped** (R4.3). The host stops only
  the subprocesses it spawned, with bounded waits. A process that outlives both waits is reported as an error, not waited
  on further. Asynchronous disposal, waiting on dependents, reload and mid-episode reconfiguration are not adopted
  (R4.6). Disposing one plugin takes the plugins that depend on it along, instead of leaving them pending.
- **Every service key is single-provider** (R3.2). Protocol R3.5 foresees registry keys with many named members
  (`skills.registry`). If one is ever fed by several active plugins, the protocol has to say how the host tells such a
  key apart; today no key needs it, and `check` refuses two active providers of any key. A registry that one plugin
  provides, or a collect event, needs nothing.
- **The snapshot's command line lives in the binding.** Protocol §12 A3 names `python -m oeh_policy.cli plugins explain`,
  an `oeh-eval` subcommand of the same name, and `cli freeze` writing `plugins-snapshot.json` beside a frozen file. A3
  stays inside the host and its binding, so the command is `python -m oeh_policy.plugins explain`; the `cli.py` subcommand,
  the freeze sidecar and the `oeh-eval` entry (`oeh_eval.plugins.HOST.snapshot` already works) are follow-ups.
- **Flat-key origins come from a table in the binding.** `effective.py` knows the flat keys of the two switches
  (`bundles.SWITCHES`), `review.rescue_skills.pose_provider` and the `backend` block. A future part that a flat key turns
  on, outside that table, is reported with origin `default`. When a row and a flat key both bear on a row (a disabled
  backend row beside a `backend` block naming it), the row is reported.
- **`configuration_sha256` comes from `explain` only.** `Host.snapshot(cfg)` describes the configuration as given and does
  not know whether it was validated, so it carries no digest; `explain` validates and adds it.
- **Redaction is by key name.** A secret stored under a harmless key name (for example inside a URL) is not redacted;
  values are never inspected.
- **The flat-key spelling gets no schema check yet.** R5.8 asks that a value written by its flat key (for example
  `review.sim_truth`, or the `backend` block) be checked like the row's config. No plugin that lowers to a flat key
  declares a schema today, so the check would have no user. `test_plugin_config_schema.py` fails the day one does
  without that check.
- **The subset is small on purpose.** `oneOf`, `anyOf`, `allOf`, `$ref`, `prefixItems`, `exclusiveMinimum`,
  `minLength`, `maxLength`, `uniqueItems` and `format` are refused. A rule they would state stays in the plugin's
  validator. `pattern` uses Python `re`, so write ASCII classes (`[0-9]`, not `\d`) if the Rust side is ever to read
  the same schema.
- **Two refusals are now unreachable.** `memory.clock` and `memory.store` still refuse a config in their own
  validators, but the schema refuses it first, with the host's message. Removing that code is left to lane F, which
  owns `oeh_policy/memory/`.
- **The module graph (A4) is a repository tool, not host code.** `scripts/plugins/gen-plugin-graph.py` builds it from
  `Manifest.document()` and the two bindings' row sources, and CI checks that the committed files are fresh
  (`docs/plugin-gates.md`). It stays outside this package because `cli freeze` hashes every `oeh_plugins/*.py` into the
  identity of a new freeze, and a documentation tool must not move identities. Its limits: rows come from the tree only
  (entry points declared in `python/*/pyproject.toml`, not installed distributions, not backends discovered on
  `PYTHONPATH`); a Service Definition module is recognised by a top-level `SERVICE = "<key>"`, so a definition without that
  constant is missing from the graph; only direct imports are edges, so a cycle through a helper module is not seen;
  the R1.3 / R1.4 import findings are listed, not refused, and the G4 allowlists stay in their own tests; the R1.4 scan
  (A6, every module of `oeh_policy` and `oeh_eval`) sees import statements only, not `importlib.import_module` strings,
  and gives package-root modules without a row or definition (core, Consumers) no layer, so their edges are not
  findings; Rust manifests are not included (protocol open question 7).
- **The transport table is compiled into the kernel (A4b, protocol open question 10).** The generator writes it to
  `crates/oeh-proto/generated/decision-transports.json`, its only copy (A4 and E5 wrote it to `scripts/plugins/`; `--check`
  fails while a file is left there). `oeh-proto` reads it with `include_str!`, so a kernel and its table always come from
  one source commit, and a change to the table needs a rebuilt kernel before it takes effect on a node. Only the brain
  channel's admission reads it today; the Rust Codex twin still spells its own name into its call records
  (`"transport": "codex_app_server"`), as the Python Provider does. The shared fixture
  (`crates/oeh-proto/fixtures/decision_transport/brain_channel.json`) covers which `api` reads which capabilities and the
  brain-channel admission; request / reply fixtures for the Codex app-server wire are not part of it
  (`test_codex_teacher_parity.py` compares those bytes).
- **A `module:attr` class row's id is not a schema plugin id.** load_backend's `module:attr` name (`backend.plugin:
  "pkg.mod:Cls"`) becomes the row id as the configuration spells it, `backend.pkg.mod:Cls`, and the schema's plugin id
  admits no `:` (nor upper case). The rest of that document is valid (its switch is hex-spelled). Giving the row another id
  would change `selected_id`, the name `load_backend` receives and what compose lowers, so it is left as is; no
  configuration the gate kit freezes uses that form. Refusing it, or mapping it to a valid id, is a decision for later.
- **No declaration channel for an installed or discovered class backend.** A class row built from an entry point or a
  discovered package declares no capabilities (see above). A distribution that needs to declare them today gets a row in
  `registry.BUILTIN`; if that distribution is also pip-installed with an entry point of the same name, the two rows of one
  id are refused by `check` (R3.2), so `external_backends` would then have to skip an entry point the registry already
  writes. A configuration-dependent value (WallX's `chunk_steps`) needs the function form or a class-level
  `capabilities(cfg)`, which no code reads yet (protocol: proposal).
