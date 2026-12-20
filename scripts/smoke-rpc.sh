#!/usr/bin/env bash
# 冒烟：起一个真内核（带 RPC），用真正的 `oeh rpc` 客户端连上去调两个方法，再等它自己
# 按 `--for 8` 退出。`scripts/ci.sh` 已经跑了 `cargo test --workspace`，这个脚本补的是测试
# 覆盖不到的那一段：**这个 `oeh` 二进制**、按操作者真会敲的命令跑起来，能不能被**这个**
# `oeh rpc` 客户端连上、答对。任何一步失败都非零退出；冒烟本身应当在十来秒内跑完
# （`--for 8` 封住内核的寿命，`timeout 60` 封住冒烟那一段；`cargo build` 在时限之外）。
#
# UDS 用临时路径，走 `OEH_RPC_UDS`（服务端 `rpc-server` 的 `resolve_uds` 和客户端
# `oeh rpc` 的 `--uds` 认的是同一个环境变量）：`profiles/dev-mock-rpc.yaml` 的 bundle
# 已经把 `uds` 配成非 null（`./run/oeh.sock`），只有非 null 时这个环境变量才会生效
# （见 `crates/oeh-rpc/src/plugin.rs::resolve_uds`）。
set -euo pipefail

# 绝对路径先留一份：下面 `cd` 之后 `$0` 可能是个相对路径，`exec` 就找不着自己了。
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

# 编译在时限**之外**，冒烟本身在时限**之内**。
#
# 套 `timeout 60` 和 `scripts/ci.sh` 的 `timeout 300` 同一个理由：最后那句
# `wait "$kernel_pid"` 自己没有上界，`--for` 的计时器一旦哪天出了回归（或者关机路径卡住），
# 这个脚本——以及任何调它的 CI 任务——会永远挂着，而不是干脆地失败。
#
# 但 `cargo build` 不能待在里面：一棵冷的 `target/` 上它自己就不止 60 秒，于是脚本会以
# "smoke-rpc: timed out" 退出 124——读起来像冒烟失败，实际是构建超时（再审 R2）。构建放在
# 重新 exec **之前**，所以它只跑一次，而且不占那 60 秒的预算。
#
# 重新 exec 自己而不是 `timeout ... bash -c '...'`：脚本主体带着 `trap cleanup EXIT`，塞进
# 一个内嵌字符串里会把那份清理逻辑复制一遍。
if [[ -z "${OEH_SMOKE_RPC_TIMEBOX:-}" ]]; then
    echo "smoke-rpc: cargo build -p oeh-cli"
    cargo build -p oeh-cli --quiet
    export OEH_SMOKE_RPC_TIMEBOX=1
    exec timeout 60 "$self" "$@"
fi

tmp_dir="$(mktemp -d)"
export OEH_RPC_UDS="$tmp_dir/oeh.sock"
kernel_pid=""

cleanup() {
    local status=$?
    if [[ -n "$kernel_pid" ]] && kill -0 "$kernel_pid" 2>/dev/null; then
        kill "$kernel_pid" 2>/dev/null || true
        wait "$kernel_pid" 2>/dev/null || true
    fi
    rm -rf "$tmp_dir"
    exit "$status"
}
trap cleanup EXIT
# `timeout` 到点发的是 SIGTERM，而没有 TERM 陷阱的非交互 bash 会直接死掉、**不跑** EXIT
# 陷阱——内核进程就成了孤儿，临时目录也留在原地。显式 `exit 124`（`timeout` 自己的退出码）
# 让收尾走回上面那条路。
trap 'echo "smoke-rpc: timed out" >&2; exit 124' TERM INT

oeh="./target/debug/oeh"
# 只有在外面那半程被跳过时才可能缺（有人自己把 `OEH_SMOKE_RPC_TIMEBOX` 设进了环境）。
# 报清楚，别让它变成一句没头没尾的 "No such file or directory"。
if [[ ! -x "$oeh" ]]; then
    echo "smoke-rpc: $oeh is missing — unset OEH_SMOKE_RPC_TIMEBOX and run this script again" >&2
    exit 1
fi

echo "smoke-rpc: $oeh run --profile profiles/dev-mock-rpc.yaml --for 8 (uds=$OEH_RPC_UDS)"
"$oeh" run --profile profiles/dev-mock-rpc.yaml --for 8 >"$tmp_dir/kernel.log" 2>&1 &
kernel_pid=$!

# 等 `robot/health` 真的能答：UDS 文件是 bind() 那一刻就有的，但"文件存在"跟"监听器已经
# 在 accept"中间没有别的信号可看，不如直接重试要调用的这一个方法——顺带把它当成第一次
# 真正的调用。30 次 * 100ms = 3s 封顶（外加每次调用自身的开销），对着内核自己的 `--for 8`
# 留了实打实的余量：原来是 50 次 * 100ms = 5s 对 `--for 5`，也就是**没有**余量——一台负载高
# 的机器上，重试要么在内核还活着的时候先放弃，要么在第 48 次刚好答上、紧接着的
# `event/emit` 却撞上内核的关机（Task 9 review LOW-1）。
health=""
tries=0
until health="$("$oeh" rpc call robot/health 2>"$tmp_dir/health.err")"; do
    tries=$((tries + 1))
    if ! kill -0 "$kernel_pid" 2>/dev/null; then
        echo "smoke-rpc: kernel exited before robot/health ever answered:" >&2
        cat "$tmp_dir/kernel.log" >&2
        exit 1
    fi
    if (( tries >= 30 )); then
        echo "smoke-rpc: robot/health did not answer after ${tries} tries:" >&2
        cat "$tmp_dir/health.err" >&2
        exit 1
    fi
    sleep 0.1
done
echo "smoke-rpc: robot/health ->"
echo "$health"

echo "smoke-rpc: event/emit ->"
"$oeh" rpc call event/emit '{"kind":"obs/person","payload":{}}'

echo "smoke-rpc: waiting for the kernel's own --for 8 to finish"
if ! wait "$kernel_pid"; then
    echo "smoke-rpc: kernel exited non-zero:" >&2
    cat "$tmp_dir/kernel.log" >&2
    exit 1
fi
kernel_pid=""

echo "smoke-rpc: ok"
