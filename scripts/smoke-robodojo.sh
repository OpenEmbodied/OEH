#!/usr/bin/env bash
# 冒烟：在**本机**把出厂的 RoboDojo ARX-X5 评测 profile 真的启动一次，并走完那条让机器人
# 站起来的因果链。三样东西都是真的：`oeh` 二进制、`profiles/robodojo-eval.yaml` +
# `bundles/robodojo-arx-x5.yaml`、以及内核自己的 UDS。
#
#   oeh run --profile profiles/robodojo-eval.yaml --bundles-dir bundles --patch <tmp>
#
# 断言的五条，按序：
#
#   1. 内核起来了，`rpc-server` 的 fiber 在 `robot/health` 里（也就是 25 行 bundle 全部
#      激活成功——`distill-placement` 读得到 task spec、`admission` 的 11 条规则都上了
#      链、两个急停路径归一）。
#   2. 这一刻 FSM 还是 **BOOT**，寄存器一个都没有。这不是"还没起来"，这是 fail-closed 的
#      起点：这条路线上没有 `mock-stream`，也没有 `distill-fsm`，在账本到达之前谁也不许动。
#   3. 一条 `obs/arx_x5_ledger`（seq 0，合约 §4.1 的注册形状）→ `distill-arx-ledger` 一次
#      `set_many` 写下全部 §4.4 寄存器 → 驱动 `BOOT → STANDING`。生产路径上这条事件由
#      `ArxMotionPlugin.register()` 发出；这里由 `oeh rpc call event/emit` 代劳，因为这个
#      脚本不起 Python 进程。
#   4. 第二条账本事件把原生余量压到 300 → `distill-budget` 发一条 `health/native_budget`。
#   5. `oeh log replay` 能把整条链从磁盘上捞回来（§12：日志可查）。
#
# **这个脚本不验准入。** 没有插件连上来，也就没有 `arx_x5_*` 能力注册，一条提案都提不出去
# ——CLI 也没有提案的入口（提案要经过一个 attach 上来的脑）。规则链的那一半在两处：
#   * `cargo test -p oeh-admission --test robodojo_s1_e2e`（同一份 profile，能力在进程内注册）
#   * `OEH_TEST_KERNEL=… pytest python/oeh-vla/tests/test_arx_s1_integration.py`
#     （真二进制 + 真插件 + 真脑，夹取/拒绝/租约全走一遍）
#
# 和 `scripts/smoke-g1-mock.sh` 一样：`cargo build` 在时限之外只跑一次，冒烟本体重新 exec
# 自己、套 `timeout`；UDS、世界日志、会话目录、急停标志全在临时目录里，两次调用不会互相踩。
# 这是手动/CI 可选的脚本，不进 `cargo test`。
set -euo pipefail

# 绝对路径先留一份：下面 `cd` 之后 `$0` 可能是个相对路径，`exec` 就找不着自己了。
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."
repo="$PWD"

# GNU `timeout` 在 macOS 上不存在（coreutils 里是 `gtimeout`），两个都没有的机器上这个
# 脚本仍然要能跑——它自己每一步都是有界轮询，时间盒是第二道保险，不是判据。Linux CI 上
# 行为一个字都没变。
timebox() {
    if command -v timeout >/dev/null 2>&1; then
        exec timeout "$@"
    elif command -v gtimeout >/dev/null 2>&1; then
        exec gtimeout "$@"
    fi
    echo "smoke-robodojo: 没有 timeout/gtimeout，这一次不套时间盒" >&2
    shift  # 丢掉秒数
    exec "$@"
}

if [[ -z "${OEH_SMOKE_ROBODOJO_TIMEBOX:-}" ]]; then
    echo "smoke-robodojo: cargo build -p oeh-cli"
    cargo build -p oeh-cli --locked --quiet
    export OEH_SMOKE_ROBODOJO_TIMEBOX=1
    timebox 90 "$self" "$@"
fi

oeh="$repo/target/debug/oeh"
if [[ ! -x "$oeh" ]]; then
    echo "smoke-robodojo: $oeh is missing — unset OEH_SMOKE_ROBODOJO_TIMEBOX and run this script again" >&2
    exit 1
fi

tmp_dir="$(mktemp -d)"
export OEH_RPC_UDS="$tmp_dir/oeh.sock"
log_dir="$tmp_dir/logs"
patch="$tmp_dir/patch.json"
kernel_pid=""

# 补丁写成 JSON：YAML 1.2 是 JSON 的超集，`serde_yaml_ng` 照收，而仓库路径里可能有空格。
#
# `peer_uids` 显式写出来，不靠默认值：`rpc-server` 的默认白名单是
# `crates/oeh-rpc/src/transport.rs::current_uid()`（`geteuid(2)`），在任何 unix 上都答
# 得上来，所以这一行**不再是**让脚本跑得起来的必要条件——它是一条"这个脚本只放这个用
# 户进来"的显式声明，代价是一行、好处是这条边界写在补丁里、读补丁的人看得见。
# （历史：`current_uid()` 从前读 `/proc/self/status`，在没有 `/proc` 的 macOS/*BSD 上
# 返回 `None` → 默认白名单为空 → 空表示"谁也不许" → 每一条连接都被拒。那已经修掉了，
# 但不要因此把这一行删成默认值：显式的边界比继承来的边界好审。）
# `experiments/harness-vla/arx_kernel_patch.py` 的 `kernel_patch()` 同理。
cat >"$patch" <<JSON
[
  { "id": "rpc-server", "config": { "uds": "$OEH_RPC_UDS", "ws": null,
      "peer_uids": [$(id -u)], "cancel_grace_ms": 15000, "execute_accept_ms": 5000 } },
  { "id": "world-log", "config": { "dir": "$log_dir", "segment_mb": 16, "retain": 32768 } },
  { "id": "brains", "config": { "session_dir": "$tmp_dir/sessions", "turn_timeout_ms": 1800000 } },
  { "id": "distill-estop", "config": { "flag_path": "$tmp_dir/estop" } },
  { "id": "admission", "config": {
      "required_rules": ["rule-whitelist", "rule-fsm", "rule-run-mode", "rule-mode",
        "rule-step-reserve", "rule-carry-speed", "rule-hold-no-rotation", "rule-keepout",
        "rule-clamp", "rule-finish-gate", "rule-estop"],
      "estop_flag": "$tmp_dir/estop" } },
  { "id": "distill-placement", "config": { "spec_path": "$repo/task/robodojo/organize_table.json" } }
]
JSON

cleanup() {
    local status=$?
    if [[ -n "$kernel_pid" ]] && kill -0 "$kernel_pid" 2>/dev/null; then
        kill "$kernel_pid" 2>/dev/null || true
        wait "$kernel_pid" 2>/dev/null || true
    fi
    local orphans
    orphans="$(pgrep -f -- "$tmp_dir" 2>/dev/null | grep -v "^$$\$" || true)"
    if [[ -n "$orphans" ]]; then
        echo "smoke-robodojo: 留下了进程（pid: $(echo "$orphans" | tr '\n' ' ')）" >&2
        # shellcheck disable=SC2086
        kill $orphans 2>/dev/null || true
        status=1
    fi
    rm -rf "$tmp_dir"
    exit "$status"
}
trap cleanup EXIT
# `timeout` 到点发的是 SIGTERM，而没有 TERM 陷阱的非交互 bash 会直接死掉、**不跑** EXIT
# 陷阱——内核就成了孤儿。显式 `exit 124`（`timeout` 自己的退出码）让收尾走回上面那条路。
trap 'echo "smoke-robodojo: timed out" >&2; exit 124' TERM INT

rpc() { "$oeh" rpc --uds "$OEH_RPC_UDS" call "$@"; }

# 有界轮询：`<描述> <次数> <命令…>`，命令成功就返回，次数用光就带着最后一次的输出失败。
# 每一轮都先确认内核还活着——内核死了的话再等下去只是在等一个不会来的答案。
wait_for() {
    local what="$1" tries="$2"
    shift 2
    local i=0
    until "$@" >/dev/null 2>&1; do
        i=$((i + 1))
        if [[ -n "$kernel_pid" ]] && ! kill -0 "$kernel_pid" 2>/dev/null; then
            echo "smoke-robodojo: 内核在「$what」之前就退出了：" >&2
            cat "$tmp_dir/kernel.log" >&2
            exit 1
        fi
        if (( i >= tries )); then
            echo "smoke-robodojo: 等不到「$what」（$tries 次 × 0.1 s）" >&2
            "$@" >&2 2>&1 || true
            cat "$tmp_dir/kernel.log" >&2
            exit 1
        fi
        sleep 0.1
    done
    echo "smoke-robodojo: ok - $what"
}

fiber_active() { rpc robot/health | tr ',' '\n' | grep -q "\"plugin\": \"$1\""; }
state_has() { rpc robot/state | grep -q "$1"; }

# 合约 §4.1 的账本载荷。`$1` = seq，`$2` = 原生余量。
ledger_event() {
    cat <<JSON
{"kind": "obs/arx_x5_ledger", "salience": 90, "collapse_key": "arx_ledger", "payload": {
  "schema": "oeh.arx_x5.ledger.v1", "episode_id": "smoke-ep", "seq": $1, "registration": 1,
  "primitive": null, "outcome": null, "stop_reason": null, "executed_steps": 0,
  "gripper_cmd": {"left": 0.0, "right": 1.0},
  "gripper_measured": {"left": 0.71, "right": 0.99},
  "holding": {"left": true, "right": false},
  "native_step": $((1000 - $2)), "native_step_limit": 1000, "native_steps_remaining": $2,
  "native_terminal": false, "native_success": false, "arms_home": false,
  "eef": {"left": {"position": [0.0, 0.0, 0.3], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]},
          "right": {"position": [0.0, -0.4, 0.3], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}}}}
JSON
}

echo "smoke-robodojo: $oeh run --profile profiles/robodojo-eval.yaml --for 12 (uds=$OEH_RPC_UDS, logs=$log_dir)"
# cwd 设在临时目录：bundle 里剩下的相对路径（有的话）都落在这里面，不落进仓库。
(cd "$tmp_dir" && "$oeh" run \
    --profile "$repo/profiles/robodojo-eval.yaml" \
    --bundles-dir "$repo/bundles" \
    --patch "$patch" --for 12) >"$tmp_dir/kernel.log" 2>&1 &
kernel_pid=$!

# 1. RPC 起来了 = 25 行全部激活成功。任何一行 failed，`oeh run` 会自己退出。
wait_for "rpc 起来了（robot/health）" 100 rpc robot/health
wait_for "rpc-server 的 fiber active" 50 fiber_active rpc-server

# 2. 账本到达**之前**：FSM 还在 BOOT，寄存器是空的。这是 fail-closed 的起点。
if ! rpc robot/state | grep -q '"fsm": "BOOT"'; then
    echo "smoke-robodojo: 账本还没到，FSM 就已经不是 BOOT 了：" >&2
    rpc robot/state >&2
    exit 1
fi
if rpc robot/state | grep -q 'gripper_cmd.left'; then
    echo "smoke-robodojo: 账本还没到，寄存器就已经有值了：" >&2
    rpc robot/state >&2
    exit 1
fi
echo "smoke-robodojo: ok - 账本之前 FSM=BOOT、寄存器为空（fail-closed 的起点）"

# 3. 第一条账本事件：寄存器 + BOOT → STANDING。
rpc event/emit "$(ledger_event 0 800)" >/dev/null
wait_for "distill-arx-ledger 写下 gripper_cmd.left" 50 state_has 'gripper_cmd.left'
wait_for "distill-arx-ledger 写下 native_steps_remaining" 50 state_has 'native_steps_remaining'
wait_for "BOOT → STANDING（distill-arx-ledger 驱动）" 50 state_has '"fsm": "STANDING"'

# 4. 第二条：余量压到 300，`distill-budget` 的第一个标记。
rpc event/emit "$(ledger_event 1 300)" >/dev/null
wait_for "寄存器跟到 300" 50 state_has '"native_steps_remaining": 300'

echo "smoke-robodojo: waiting for the kernel's own --for 12 to finish"
if ! wait "$kernel_pid"; then
    echo "smoke-robodojo: kernel exited non-zero:" >&2
    cat "$tmp_dir/kernel.log" >&2
    exit 1
fi
kernel_pid=""

# 5. §12：整条链从磁盘上捞回来。
replay="$tmp_dir/replay.jsonl"
"$oeh" log replay "$log_dir" >"$replay" 2>"$tmp_dir/replay.err"

fail() {
    echo "smoke-robodojo: 缺了「$1」" >&2
    echo "--- 世界日志最后 40 行（$log_dir）---" >&2
    tail -40 "$replay" >&2
    echo "--- 内核最后 20 行 ---" >&2
    tail -20 "$tmp_dir/kernel.log" >&2
    exit 1
}

# 一条链接 = 一串 grep 的与；拿到的是 `<行号>:<整行>`。
link() {
    local what="$1"
    shift
    local out
    out="$(grep -n -- "$1" "$replay" || true)"
    shift
    for pat in "$@"; do
        out="$(printf '%s\n' "$out" | grep -- "$pat" || true)"
    done
    out="$(printf '%s\n' "$out" | head -1)"
    [[ -n "$out" ]] || fail "$what"
    printf '%s' "$out"
}

l1="$(link 'obs/arx_x5_ledger{seq:0}' '"kind":"obs/arx_x5_ledger"' '"seq":0')"
l2="$(link 'safety/fsm{to:"STANDING"}（distill-arx-ledger）' \
    '"kind":"safety/fsm"' '"source":"distill-arx-ledger"' '"to":"STANDING"' \
    'arx_x5 ledger established')"
l3="$(link 'health/native_budget{mark:300}（distill-budget）' \
    '"kind":"health/native_budget"' '"source":"distill-budget"' '"mark":300')"

n1="${l1%%:*}"; n2="${l2%%:*}"; n3="${l3%%:*}"
if ! (( n1 < n2 && n2 < n3 )); then
    echo "smoke-robodojo: 三条都在，但顺序不对（行号 $n1 $n2 $n3）" >&2
    fail "按序的那条链"
fi
echo "smoke-robodojo: ok - obs/arx_x5_ledger($n1) → safety/fsm{STANDING}($n2) → health/native_budget($n3)"

# 一条 `health/distiller_error` 都不该有：五个蒸馏器都读得懂这份载荷。
if grep -q '"kind":"health/distiller_error"' "$replay"; then
    echo "smoke-robodojo: 有蒸馏器读不懂这条账本事件：" >&2
    grep '"kind":"health/distiller_error"' "$replay" >&2
    exit 1
fi
echo "smoke-robodojo: ok - 没有 health/distiller_error"

echo "smoke-robodojo: ok"
