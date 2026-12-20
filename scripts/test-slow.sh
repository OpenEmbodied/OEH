#!/usr/bin/env bash
# 只跑被 `#[ignore]` 的慢测试（真实时钟等待、租约/宽限期、压力重复）。不在核心 CI 里。
set -euo pipefail
cd "$(dirname "$0")/.."
cargo test --workspace --no-fail-fast -- --ignored
