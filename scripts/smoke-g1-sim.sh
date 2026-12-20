#!/usr/bin/env bash
# 冒烟：在一台装了 `[sim]` 依赖和资产的机器上（`scripts/setup-sim.sh`），把内嵌 MuJoCo 仿真
# 接进真内核，证明 mock 那条冒烟证明不了的那一半——**物理里的机器人真的站住、真的走了**。
#
#   oeh run --profile profiles/g1-sim-scripted.yaml --for 45     内核（默认构建，不要 tls、不要 key）
#   oeh-adapter-unitree --backend mujoco --config …/g1-sim.yaml  机器人（物理 + 策略在它的子进程里）
#   oeh rpc call event/emit obs/detections{clear_path_raw:true}  告诉世界"路是空的"（smoke-native 的做法）
#   oeh rpc call event/emit obs/gesture{wave}                    叫醒快脑 → robot_walk{vx 0.3, 2 s}
#   [oeh-distill-vision --detector yolo]                         装了 ultralytics + 权重才起，只断言"它在看"
#
# 断言（都在世界日志与适配器日志里）：
#   1. fresh.lowstate、FSM 到 STANDING、fresh.head_rgb（头部相机的 JPEG 真的在流）
#   2. health/adapter{rl_policy_active:true}——策略在驱动机器人
#   3. brain/wake → act/proposed{walk} → act/admitted → act/started → act/result{ok:true}，同一个 trace_id
#   4. 适配器日志 `walk ended: moved X m`，X > 0.2——不是"执行器说它走了"，是 base_pos 真的挪了
#   5. （可选）obs/detections 里有一条 source 是 oeh-distill-vision 的扫描
#
# 前置由 `oeh-adapter-unitree --backend mujoco --check` 判：缺 import / 资产 / GL 就 `skip`
# 退出 0——装不装模拟器不是这个仓库的回归。整段 `timeout 240`。
set -euo pipefail

self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

skip() {
    echo "smoke-g1-sim: skip — $1"
    exit 0
}

VENV="$PWD/python/oeh-sdk/.venv"
adapter_config="python/oeh-adapter-unitree/configs/g1-sim.yaml"
weights="${OEH_YOLO_WEIGHTS:-./yolo11s.pt}"

if [[ -z "${OEH_SMOKE_G1_SIM_TIMEBOX:-}" ]]; then
    # 前置检查全在时限之外：它们的结论是"跑还是不跑"，不是"过还是不过"。
    [[ -x "$VENV/bin/oeh-adapter-unitree" ]] || skip "$VENV 里没有 oeh-adapter-unitree（先 scripts/setup-sim.sh）"
    if ! check_out="$("$VENV/bin/oeh-adapter-unitree" --backend mujoco --check --config "$adapter_config" 2>/dev/null)"; then
        echo "$check_out" | grep FAIL >&2 || true
        skip "这台机器还不能跑内嵌仿真（上面是 --check 的 FAIL 行；scripts/setup-sim.sh 会说怎么修）"
    fi
    echo "smoke-g1-sim: cargo build -p oeh-cli"
    cargo build -p oeh-cli --quiet
    export OEH_SMOKE_G1_SIM_TIMEBOX=1
    # 比 mock 那条宽：MuJoCo 编场景、onnxruntime 加载、软件渲染第一帧，各要几秒；内核自己的
    # `--for 45` 封住了主体的上界。
    exec timeout 240 "$self" "$@"
fi

oeh="./target/debug/oeh"
[[ -x "$oeh" ]] || { echo "smoke-g1-sim: $oeh is missing — unset OEH_SMOKE_G1_SIM_TIMEBOX and run this script again" >&2; exit 1; }

tmp_dir="$(mktemp -d)"
export OEH_RPC_UDS="$tmp_dir/oeh.sock"
log_dir="$tmp_dir/logs"
patch="$tmp_dir/patch.yaml"
printf -- '- { id: world-log, config: { dir: %s, segment_mb: 16 } }\n' "$log_dir" >"$patch"
kernel_pid=""
adapter_pid=""
vision_pid=""
tail_pid=""

cleanup() {
    local status=$?
    for pid in "$vision_pid" "$adapter_pid" "$tail_pid" "$kernel_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    local orphans
    orphans="$(pgrep -f -- "$tmp_dir" 2>/dev/null | grep -v "^$$\$" || true)"
    if [[ -n "$orphans" ]]; then
        echo "smoke-g1-sim: 留下了进程（pid: $(echo "$orphans" | tr '\n' ' ')）" >&2
        # shellcheck disable=SC2086
        kill $orphans 2>/dev/null || true
        status=1
    fi
    rm -rf "$tmp_dir"
    exit "$status"
}
trap cleanup EXIT
trap 'echo "smoke-g1-sim: timed out" >&2; exit 124' TERM INT

rpc() { "$oeh" rpc --uds "$OEH_RPC_UDS" call "$@"; }

wait_for() {
    local what="$1" tries="$2"
    shift 2
    local i=0
    until "$@" >/dev/null 2>&1; do
        i=$((i + 1))
        if [[ -n "$kernel_pid" ]] && ! kill -0 "$kernel_pid" 2>/dev/null; then
            echo "smoke-g1-sim: 内核在「$what」之前就退出了：" >&2
            cat "$tmp_dir/kernel.log" >&2
            [[ -f "$tmp_dir/adapter.log" ]] && { echo "--- 适配器 ---" >&2; tail -30 "$tmp_dir/adapter.log" >&2; }
            exit 1
        fi
        if [[ -n "$adapter_pid" ]] && ! kill -0 "$adapter_pid" 2>/dev/null; then
            echo "smoke-g1-sim: 适配器在「$what」之前就退出了：" >&2
            tail -40 "$tmp_dir/adapter.log" >&2
            exit 1
        fi
        if (( i >= tries )); then
            echo "smoke-g1-sim: 等不到「$what」（$tries 次 × 0.2 s）" >&2
            [[ -f "$tmp_dir/adapter.log" ]] && { echo "--- 适配器最后 30 行 ---" >&2; tail -30 "$tmp_dir/adapter.log" >&2; }
            exit 1
        fi
        sleep 0.2
    done
    echo "smoke-g1-sim: ok - $what"
}

fiber_active() { rpc robot/health | tr ',' '\n' | grep -q "\"plugin\": \"$1\""; }
lowstate_fresh() { rpc robot/state | grep -q '"fresh.lowstate": true'; }
head_rgb_fresh() { rpc robot/state | grep -q '"fresh.head_rgb": true'; }
fsm_standing() { rpc robot/state | grep -q '"fsm": "STANDING"'; }
tail_has() { grep -q -- "$1" "$tmp_dir/tail.jsonl"; }
adapter_log_has() { grep -q -- "$1" "$tmp_dir/adapter.log"; }

echo "smoke-g1-sim: $oeh run --profile profiles/g1-sim-scripted.yaml --for 45 (uds=$OEH_RPC_UDS, logs=$log_dir)"
"$oeh" run --profile profiles/g1-sim-scripted.yaml --patch "$patch" --for 45 >"$tmp_dir/kernel.log" 2>&1 &
kernel_pid=$!

wait_for "rpc 起来了（robot/health）" 50 rpc robot/health
# 刺激要等脑 attach 之后（attach 之前的事件不重放）。两个脑都是 `brain-native`，profile 里的
# `name` 就是 fiber 名。
wait_for "快脑 attach 了（brain-fast 的 fiber）" 50 fiber_active brain-fast
wait_for "慢脑 attach 了（brain-slow 的 fiber）" 50 fiber_active brain-slow

# 世界日志的实时镜像：`rpc tail` 打印每一条匹配的事件，内核没了就退出。live 断言都读它。
: >"$tmp_dir/tail.jsonl"
"$oeh" rpc --uds "$OEH_RPC_UDS" tail --prefix act --prefix brain --prefix health --prefix obs >"$tmp_dir/tail.jsonl" 2>"$tmp_dir/tail.err" &
tail_pid=$!

echo "smoke-g1-sim: oeh-adapter-unitree --backend mujoco --config $adapter_config --scene person:2.5"
"$VENV/bin/oeh-adapter-unitree" --socket "$OEH_RPC_UDS" --backend mujoco --config "$adapter_config" --scene person:2.5 \
    >"$tmp_dir/adapter.log" 2>&1 &
adapter_pid=$!
wait_for "机器人连上来了（oeh-adapter-unitree 的 fiber）" 150 fiber_active oeh-adapter-unitree
# 物理子进程要编场景、加载策略；ready 之前 lowstate 是 None（fail-closed：FSM 停在 BOOT）。
wait_for "lowstate 在流（fresh.lowstate）" 300 lowstate_fresh
wait_for "FSM 到 STANDING（策略把机器人站住了）" 150 fsm_standing
# 软件渲染第一帧可能要一秒多。
wait_for "head_rgb 在流（fresh.head_rgb）" 150 head_rgb_fresh
wait_for "health/adapter 报 rl_policy_active:true" 100 tail_has '"rl_policy_active":true'

# 告诉世界路是空的（这条冒烟不装眼睛也要能走通），再叫醒快脑。
rpc event/emit '{"kind":"obs/detections","payload":{"clear_path_raw":true,"nearest_person_m":3.0,"nearest_obstacle_m":3.0,"source":"smoke-g1-sim"}}' >/dev/null
sleep 0.3
rpc event/emit '{"kind":"obs/gesture","payload":{"gesture":"wave"}}' >/dev/null
echo "smoke-g1-sim: emitted obs/detections{clear_path_raw:true} + obs/gesture{wave}"

wait_for "act/proposed{walk}" 100 tail_has '"kind":"act/proposed"'
wait_for "act/started" 100 tail_has '"kind":"act/started"'
# 2 s 的 walk + 租约收尾。
wait_for "act/result" 100 tail_has '"kind":"act/result"'
wait_for "适配器记下了 walk ended: moved" 50 adapter_log_has 'walk ended: moved'

# 可选的第五步：装了 YOLO 就让它看一眼（在 walk **之后**起，免得它对胶囊人形的判断影响准入链）。
vision_ran=0
if "$VENV/bin/python" -c "import ultralytics" >/dev/null 2>&1 && [[ -f "$weights" ]]; then
    echo "smoke-g1-sim: oeh-distill-vision --detector yolo --weights $weights"
    "$VENV/bin/oeh-distill-vision" --socket "$OEH_RPC_UDS" --detector yolo --weights "$weights" >"$tmp_dir/vision.log" 2>&1 &
    vision_pid=$!
    vision_ran=1
else
    echo "smoke-g1-sim: 没有 ultralytics 或 $weights，跳过眼睛那一步（不是回归）"
fi

echo "smoke-g1-sim: waiting for the kernel's own --for 45 to finish"
if ! wait "$kernel_pid"; then
    echo "smoke-g1-sim: kernel exited non-zero:" >&2
    cat "$tmp_dir/kernel.log" >&2
    exit 1
fi
kernel_pid=""
wait "$tail_pid" 2>/dev/null || true
tail_pid=""

replay="$tmp_dir/replay.jsonl"
"$oeh" log replay "$log_dir" >"$replay" 2>"$tmp_dir/replay.err"

fail() {
    echo "smoke-g1-sim: 缺了「$1」" >&2
    echo "--- 世界日志最后 40 行（$log_dir）---" >&2
    tail -40 "$replay" >&2
    echo "--- 适配器最后 20 行 ---" >&2
    tail -20 "$tmp_dir/adapter.log" >&2
    exit 1
}

# 3. 那条链，同一个 trace_id，按序。
wake="$(grep -n '"kind":"brain/wake"' "$replay" | grep '"brain_id":"fast"' | grep '"kind":"obs/gesture"' | head -1 || true)"
[[ -n "$wake" ]] || fail 'brain/wake{fast, obs/gesture}'
trace="$(sed -n 's/.*"trace_id":"\([^"]*\)".*/\1/p' <<<"$wake" | head -1)"
[[ -n "$trace" ]] || fail "那条 brain/wake 上的 trace_id"
n1="${wake%%:*}"
link() { # <what> <kind> <extra grep>
    local out
    out="$(grep -n "\"kind\":\"$2\"" "$replay" | grep -- "$trace" | grep -- "$3" | head -1 || true)"
    [[ -n "$out" ]] || fail "$1（trace $trace）"
    echo "${out%%:*}"
}
n2="$(link 'act/proposed{walk}' act/proposed '"capability":"walk"')"
n3="$(link 'act/admitted' act/admitted '')"
n4="$(link 'act/started' act/started '')"
n5="$(link 'act/result{ok:true}' act/result '"ok":true')"
(( n1 < n2 && n2 < n3 && n3 < n4 && n4 < n5 )) || fail "按序的那条链（wake $n1 < proposed $n2 < admitted $n3 < started $n4 < result $n5）"
echo "smoke-g1-sim: ok - brain/wake($n1) → act/proposed{walk}($n2) → act/admitted($n3) → act/started($n4) → act/result{ok:true}($n5)，trace $trace"

by_trace="$tmp_dir/by_trace.jsonl"
"$oeh" log replay "$log_dir" --trace "$trace" >"$by_trace"
for kind in brain/wake act/proposed act/admitted act/started act/result; do
    grep -q "\"kind\":\"$kind\"" "$by_trace" || fail "log replay --trace $trace 里的 $kind"
done
echo "smoke-g1-sim: ok - oeh log replay --trace $trace（$(wc -l <"$by_trace") 条）"

# 2. 策略在驱动。
grep -q '"kind":"health/adapter"' "$replay" && grep '"kind":"health/adapter"' "$replay" | grep -q '"rl_policy_active":true' \
    || fail 'health/adapter{rl_policy_active:true}'
echo "smoke-g1-sim: ok - health/adapter{rl_policy_active:true}"

# 4. 机器人真的挪了：适配器在 walk 结束时用共享内存里的 base_pos 算位移。
moved_line="$(grep 'walk ended: moved' "$tmp_dir/adapter.log" | head -1)"
moved="$(sed -n 's/.*moved \([0-9.]*\) m.*/\1/p' <<<"$moved_line")"
[[ -n "$moved" ]] || fail "适配器日志里的 walk ended: moved"
awk -v m="$moved" 'BEGIN { exit !(m > 0.2) }' || { echo "smoke-g1-sim: 走了 $moved m，少于 0.2 m（2 s × 0.3 m/s 该有半米上下）: $moved_line" >&2; fail "机器人位移 > 0.2 m"; }
echo "smoke-g1-sim: ok - $moved_line"

# 5. 眼睛（可选）。
if (( vision_ran )); then
    scan="$(grep -n '"kind":"obs/detections"' "$replay" | grep '"source":"rpc:oeh-distill-vision"' | head -1 || true)"
    [[ -n "$scan" ]] || fail "obs/detections（YOLO 一条扫描都没发出来）"
    echo "smoke-g1-sim: ok - obs/detections（源是 oeh-distill-vision，第 ${scan%%:*} 行）"
fi

echo "smoke-g1-sim: ok"
