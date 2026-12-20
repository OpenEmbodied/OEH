# Changelog

All notable changes are recorded here; the format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and versions follow [SemVer](https://semver.org/). Each GitHub release (`OEH vX.Y.Z`) shows its version's section and lists every PR.
`scripts/flow.sh release start` moves `[Unreleased]` to the new version when it cuts the release branch (CONTRIBUTING.md, section 5).

## [Unreleased]

### Added
- `claude_code_exec` wire and the `claude-code` provider: the native brain can run on a Claude Pro or Max subscription. Each decision runs the official `claude -p` once, with its tools, MCP, plugins and user settings turned off. The token comes from `claude setup-token` (`CLAUDE_CODE_OAUTH_TOKEN`). The brain preflight checks the token and the CLI.
- Review-teacher transports (`review.teacher.api`), so the review teacher can be a model other than GPT (#11):
  - `anthropic_messages`: Claude through the Messages API;
  - `claude_code`: Claude through the user's Claude Code logins, rotated like the Codex logins;
  - `openai_chat`: any OpenAI-compatible Chat Completions endpoint.

  Paid transports must declare `prices_usd_per_million`. The pod stage `42_claude` installs a pinned Claude Code.
- `oeh-eval tables --variant LABEL=DIR`: a second model of one arm is tabulated beside the first only when its code and frozen settings match, the model aside. Its pairs are checked on its own attempts (#10).
- `rule-eef-target`, the opt-in fixed-base EEF target gate, is back (#23). It denies a target more than 5 cm or 0.35 rad from the adapter's latest pose, a stale or invalid pose, or steps outside 1..5. It never clamps.

### Fixed
- `codex_exec` no longer passes `OPENAI_API_KEY`, `CODEX_API_KEY` or the `OPENAI_*` endpoint variables to `codex`, so a call always uses the ChatGPT subscription login and is never billed to an API key.
- Harness faults are no longer sealed as the model's failure (#10):
  - New failure classes: `cleanup_lost` (a finished episode lost in OEH's final cleanup) and `harness` (an evaluator error before launch). Both are excluded for every arm and rerun with `--rerun-infrastructure`. Study reports count them as waiting.
  - OEH's end-of-episode cleanup is bounded.
  - Reruns check the GPU driver live.
  - The tables show holds, fallbacks, failed calls, cleanup failures and exclusions per arm.
- Review mode (#10):
  - The harness's own hold clips to the workspace edge instead of ending the episode.
  - The Codex app-server starts with the policy server, not inside the first reset.
  - A claim that can't be read for one heartbeat keeps renewing.
- `staff_pods.sh` deletes only a pod its own failed draw created, not an earlier staffing's runner with the same label (#17).
- A Claude Code CLI that exits before reading its prompt now reports its exit status and stderr instead of `Broken pipe`. This also fixes the flaky `account_failures_keep_their_status_and_reason` test (#28).

## [0.1.2] - 2026-10-03

The evaluation base joins the main line, together with the study console, OEH review mode and OEH hybrid v4, and the team's development and release process.

### Added
- Evaluation base from `eval/stable` (#5), on top of 0.1.1: tables on one frozen basis with paired exact tests and bootstrap CIs, failure classes for every arm, resume refusal, a credential scan, provider refusals counted as infrastructure, and the default RoboDojo panel60 spec.
- `oeh-eval study`: the study console, stats, report and export, and the Study A tooling (#8).
- OEH review mode (`oeh_review`): OpenWAM runs through OEH while a GPT review teacher (Codex app-server transport) reviews each chunk; condition `oeh_review` on RoboDojo panel60, with the `experiments/openwam-gpt-hybrid` ops (#9).
- OEH hybrid v4 (`oeh_hybrid_v4`): OpenWAM runs unreviewed and the review teacher takes over only when it stalls (arms stalled, gripper oscillating, rows refused), then hands back; evaluator role, table column and a 10-case development spec (#9).
- Git-flow process:
  - branches: `develop`, `release/*`, `hotfix/*`, `platform/{linux,wsl}`;
  - workflows: `pr-policy`, `release` and `branch-guard`;
  - `scripts/flow.sh`, `scripts/release-notes.sh` and CONTRIBUTING.md;
  - releases are titled `OEH vX.Y.Z`, and each release bumps the patch version unless the owner asks for a minor or major one.

### Changed
- PR CI runs only the jobs a change can affect, with the fast test sets, behind a single `ci-ok` gate. The full sets run after merge.
- Platform checks (Linux and WSL2) run on release and hotfix branches. They advance `platform/linux` and `platform/wsl` after each release. CI does not run on macOS.
- Test sets: 13 slow tests are marked `@pytest.mark.slow` and run only in the full set (`OEH_TEST_FULL=1`), and the eval gate runs on two pytest-xdist workers (#15). PR CI now takes about 2.5 min wall clock; it took 5–6 min before.

### Fixed
- A flaky `rsi_review` timeout test: its budget for the first write is now 4 s (#14).

## [0.1.1] - 2026-09-25

OEH evaluation campaign v1, deploy J: the code the campaign's final result tables are reported on.

### Added
- `python/oeh-eval`: evaluation contracts, campaigns and the matrix runner for RoboDojo, LIBERO, LIBERO-Plus and RoboTwin, with the benchmark sources each attempt executes pinned and vendored.
- `python/oeh-policy`: the OEH manipulation policy runtime and the native execution gateway.
- ARX-X5 manipulation route: admission rules (keep-out, carry speed, finish gate, hold without rotation, step reserve, ARX mode) and offline contracts.
- `python/oeh-vla`: governed RoboDojo episodes that keep the OpenWAM trajectories; `python/oeh-jev`: decision and completion contracts.
- Brains can originate image-grounded VLA intents inside the harness.

### Fixed
- macOS: `current_uid()` now uses `geteuid()`. Before, the default UDS whitelist was empty and every client was refused.

## [0.1.0] - 2026-09-22

Baseline release: the Rust kernel and the Python adapters from Plans 1–6. The kernel covers the admission chain, the JSON-RPC boundary with the Python SDK, brains and predictors. The adapters cover the G1 adapter, vision and the console. Embedded MuJoCo simulation runs on Linux, macOS and WSL2.

