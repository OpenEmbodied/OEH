#!/usr/bin/env bash
# 核心 CI：fmt 检查 + clippy（-D warnings）+ 核心测试，整段必须在 5 分钟内跑完（`timeout 300` 硬上限）。
# 若将来出现慢测试（真实时钟等待、压力重复），标 `#[ignore]` 并用 `scripts/test-slow.sh` 按需跑（目前全仓 0 个 ignored）。
set -euo pipefail
cd "$(dirname "$0")/.."
export CARGO_TERM_COLOR="${CARGO_TERM_COLOR:-always}"
export CARGO_INCREMENTAL="${CARGO_INCREMENTAL:-0}"
start=$(date +%s)

# GNU `timeout` 不在 macOS 的默认 PATH 上（coreutils 里叫 `gtimeout`）。没有这一段的话，
# 在开发机上跑这个脚本得到的是 `timeout: command not found`——一条与被测代码毫无关系的
# 失败，而下面那四条门禁一条都没跑过。Linux CI 上行为一个字都没变：`timeout` 在，就还是
# `timeout 300`。两个都没有时退回不套时间盒并明确说出来，因为"没有硬上限"是一件必须被
# 看见的事，不是可以默默吞掉的默认值。
timebox() {
    if command -v timeout >/dev/null 2>&1; then
        timeout "$@"
    elif command -v gtimeout >/dev/null 2>&1; then
        gtimeout "$@"
    else
        echo "ci.sh: 没有 timeout/gtimeout，这一次没有 $1 s 的硬上限" >&2
        shift
        "$@"
    fi
}

timebox 300 bash -eo pipefail -c '
  cargo fmt --all -- --check
  cargo clippy --workspace --all-targets -- -D warnings
  # 生产构建：不带任何 `test-hooks`。上面那一遍 clippy 是 `--all-targets`，于是
  # `oeh-rpc` / `oeh-brain` 的测试钩子 feature 都是开的（两个 crate 各有一条
  # 自依赖的 dev-dependency），所以"没有钩子时还编不编得过"在这个脚本里本来一次都没
  # 被问过——而那正是真正发布出去的那一份。几秒钟的事。
  cargo check -p oeh-cli
  cargo test --workspace --no-fail-fast
'
echo "ci.sh: ok in $(( $(date +%s) - start ))s"
