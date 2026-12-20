#!/usr/bin/env bash
# 冒烟：起一个真内核（`profiles/dev-native.yaml`：两个 brain-native{scripted} + 预测器
# 三件套），从进程外把它需要的两条事件喂进去，等它自己按 `--for 5` 退出，再在世界日志里
# 断言四种 wire（这里用的是 `scripted`）串起来的整条链真的发生过：
#
#   brain/turn_start(fast) → brain/ask → brain/turn_start(slow) → brain/answer
#   → act/started{frame_refs 非空}（`walk`）→ 那次准入的 verdict_trace 里有 `rule-dryrun`
#
# `rule-scene` 不知道地面是不是空的时候一律拒（fail-closed，和 `dev-mock` 一样），所以
# `walk` 不能是快脑第一个 turn 就干的事。`crates/oeh-brain/tests/scripts/fast.yaml` 把
# 剧本分两段：前两步只问慢脑（query，不受 `rule-scene` 管），后两步才 `robot_walk`。
# 触发这两段的是这个脚本喂的**两条** `obs/gesture`（`wake/fast.yaml` 里是 `wake`），
# 中间隔够 1 秒——`wake/fast.yaml` 的唤醒预算 `min_interval_ms: 500` 要求两次真唤醒之间
# 隔够 500 ms，隔太近的第二条会被压成 accumulate，这一步永远不会执行。开机时
# `distill-fsm` 自己的 `safety/fsm` 唤醒是否会抢在这两条前面纯属时序竞争（FSM 在内核
# 刚起来的头几毫秒就可能转 STANDING，抢在 `brain-native` 的 `attach` 之前，也可能抢在
# 后面——两种都见过）：抢在前面时它变成一次多余但无害的 ask，两条 `obs/gesture` 照样各自
# 顶上"问"和"走"这两步；没抢到时第一条 `obs/gesture` 自己就是那次"问"的唤醒。两条路径
# 收敛到同一个终点，冒烟不必赌哪一条会发生。在此之前先喂一条
# `obs/detections{clear_path_raw:true}`（`rule-scene` 靠它才知道地面是空的），这样等
# 第二条 `obs/gesture` 真的把 `robot_walk` 送进准入链时，地面早就是空的了。
#
# 和 `scripts/smoke-rpc.sh` 一样：`cargo build` 在时限之外只跑一次，冒烟本体重新 exec
# 自己、套 `timeout 60`；UDS 走临时路径（`OEH_RPC_UDS`），世界日志也 patch 到临时目录，
# 两次调用不会互相踩。
set -euo pipefail

self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

if [[ -z "${OEH_SMOKE_NATIVE_TIMEBOX:-}" ]]; then
    echo "smoke-native: cargo build -p oeh-cli"
    cargo build -p oeh-cli --quiet
    export OEH_SMOKE_NATIVE_TIMEBOX=1
    exec timeout 60 "$self" "$@"
fi

tmp_dir="$(mktemp -d)"
export OEH_RPC_UDS="$tmp_dir/oeh.sock"
log_dir="$tmp_dir/logs"
patch="$tmp_dir/patch.yaml"
printf -- '- { id: world-log, config: { dir: %s, segment_mb: 16 } }\n' "$log_dir" >"$patch"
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
trap 'echo "smoke-native: timed out" >&2; exit 124' TERM INT

oeh="./target/debug/oeh"
if [[ ! -x "$oeh" ]]; then
    echo "smoke-native: $oeh is missing — unset OEH_SMOKE_NATIVE_TIMEBOX and run this script again" >&2
    exit 1
fi

rpc() { "$oeh" rpc --uds "$OEH_RPC_UDS" call "$@"; }

echo "smoke-native: $oeh run --profile profiles/dev-native.yaml --for 5 (uds=$OEH_RPC_UDS, logs=$log_dir)"
"$oeh" run --profile profiles/dev-native.yaml --patch "$patch" --for 5 >"$tmp_dir/kernel.log" 2>&1 &
kernel_pid=$!

# 同样的余量算法：等 `robot/health` 真答上，而不是猜一个固定的睡眠（见 smoke-rpc.sh）。
health=""
tries=0
until health="$(rpc robot/health 2>"$tmp_dir/health.err")"; do
    tries=$((tries + 1))
    if ! kill -0 "$kernel_pid" 2>/dev/null; then
        echo "smoke-native: kernel exited before robot/health ever answered:" >&2
        cat "$tmp_dir/kernel.log" >&2
        exit 1
    fi
    if (( tries >= 30 )); then
        echo "smoke-native: robot/health did not answer after ${tries} tries:" >&2
        cat "$tmp_dir/health.err" >&2
        exit 1
    fi
    sleep 0.1
done
echo "smoke-native: robot/health -> ok"

echo "smoke-native: obs/detections{clear_path_raw:true} -> rule-scene 现在知道地面是空的"
rpc event/emit '{"kind":"obs/detections","payload":{"clear_path_raw":true,"nearest_person_m":2.0,"nearest_obstacle_m":2.0,"source":"smoke-native"}}' >/dev/null

echo "smoke-native: obs/gesture #1 -> 快脑问慢脑（这一步不动，不看 rule-scene）"
rpc event/emit '{"kind":"obs/gesture","payload":{"gesture":"wave"}}' >/dev/null

# 跨过 wake/fast.yaml 的 500 ms 唤醒预算窗口：两次真唤醒之间不够这个间隔，第二条会被
# 压成 accumulate（见上面的注释），这一秒钟给足了余量，不是在赌一个更紧的数字。
sleep 1

echo "smoke-native: obs/gesture #2 -> 快脑真的迈步，这次地面已经是空的了"
rpc event/emit '{"kind":"obs/gesture","payload":{"gesture":"wave"}}' >/dev/null

echo "smoke-native: waiting for the kernel's own --for 5 to finish"
if ! wait "$kernel_pid"; then
    echo "smoke-native: kernel exited non-zero:" >&2
    cat "$tmp_dir/kernel.log" >&2
    exit 1
fi
kernel_pid=""

replay="$tmp_dir/replay.jsonl"
"$oeh" log replay "$log_dir" >"$replay" 2>"$tmp_dir/replay.err"

assert_has() {
    local desc="$1" pattern="$2"
    if ! grep -q -- "$pattern" "$replay"; then
        echo "smoke-native: missing $desc (no line matches: $pattern):" >&2
        cat "$replay" >&2
        exit 1
    fi
    echo "smoke-native: ok - $desc"
}

assert_has "brain/turn_start(fast)" '"kind":"brain/turn_start".*"brain_id":"fast"'
assert_has "brain/ask" '"kind":"brain/ask"'
assert_has "brain/turn_start(slow)" '"kind":"brain/turn_start".*"brain_id":"slow"'
assert_has "brain/answer" '"kind":"brain/answer"'

# `act/started` 带非空 `frame_refs`：空数组打印成 `"frame_refs":[]`，非空的第一个字符
# 不是 `]`。
if ! grep -q '"kind":"act/started"' "$replay" || \
   ! grep '"kind":"act/started"' "$replay" | grep -qv '"frame_refs":\[\]'; then
    echo "smoke-native: missing act/started with non-empty frame_refs:" >&2
    cat "$replay" >&2
    exit 1
fi
echo "smoke-native: ok - act/started with non-empty frame_refs"

# 字段按 key 字母序落地（`serde_json` 默认不留插入序）：一条规则 trace 里 `detail` 排在
# `rule` 前面，所以 `"dryrun"`（`detail.dryrun` 的键）先于 `"rule":"rule-dryrun"` 出现。
assert_has "rule-dryrun in a verdict trace" '"dryrun".*"rule":"rule-dryrun"'

echo "smoke-native: ok"
