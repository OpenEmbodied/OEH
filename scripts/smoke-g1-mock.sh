#!/usr/bin/env bash
# 冒烟：在**本机**把规格 §13 的那条端到端链跑一遍，三个进程都是真的——
#
#   oeh run --profile profiles/g1-mock.yaml      内核（公共内核 + 快脑 + 慢脑 + 无人值守放行）
#   oeh-adapter-unitree --backend mock           机器人（lowstate / head_rgb 两条流 + 八条能力）
#   oeh-distill-vision  --detector synthetic     眼睛（head_rgb → obs/detections）
#
# 断言的六条，按序：
#
#   1. `obs/detections`（源是 `rpc:oeh-distill-vision`，人在 0.6 m）
#   2. `obs/person{near:true}`（`distill-ground` 蒸出来的，0.6 ≤ 0.8 m）
#   3. `brain/wake{brain_id:"fast", kind:"obs/person", suppressed:false}`
#   4. `act/proposed{capability:"walk"}`，**和第 3 条同一个 `trace_id`**
#   5. 同一个 trace 的 `act/refused{stage:"rules"}`，`trace` 里 `rule-scene` 的 outgoing
#      是 `deny`（人在前方锥形里 → `clear_path=false`；同一个人也让 `obs/person` 为真）
#   6. `oeh log replay --trace <那个 trace_id>` 能把这一条链单独捞出来（§12：日志可查）
#
# 第 3–5 条用 **trace_id** 串起来而不是只比行号：一个 `--for 12` 的世界里 `walk` 会被提
# 好几次（开机那一次连 `walk` 都还没注册，是 `stage:"vocabulary"`），按行号断言会让
# "哪一次提案是那条链的" 变成运气。trace_id 是内核自己给同一个 turn 的提案、裁决、结果
# 打的那根线。
#
# 时序上只有两处是"等"，两处都不是在等一个能当判据的东西：
#   - 起适配器**之前**等两个脑的 fiber 报 active（内核不重放 attach 之前的事件，控制器
#     2026-09-21 裁定）；起眼睛之前等适配器的 fiber active + `fresh.lowstate`。两处都是
#     对内核自己的答复做有界轮询。
#   - 适配器起来之后 `sleep 1`：`wake/fast.yaml` 的唤醒预算是 `min_interval_ms: 500`，
#     适配器第一帧 lowstate 会让 `distill-fsm` 发一条 `safety/fsm`（对快脑是 steer，
#     Idle 时等同唤醒）。紧跟着到的 `obs/person` 会被压成 `accumulate{suppressed:true}`
#     ——链的第 3 条就没了。这一秒是把两次刺激隔开，不是在拿墙上时钟当判据：每一条断言
#     仍然只看世界日志。
#
# 和 `scripts/smoke-native.sh` 一样：`cargo build` 在时限之外只跑一次，冒烟本体重新
# exec 自己、套 `timeout 90`；UDS 与世界日志都走临时目录，两次调用不会互相踩。
set -euo pipefail

# 绝对路径先留一份：下面 `cd` 之后 `$0` 可能是个相对路径，`exec` 就找不着自己了。
self="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.."

# 工作区唯一的那个 venv（`python/oeh-sdk/README.md` 建的那个，`scripts/test-python.sh`
# 用的也是它）。三个 Python 包都以 editable 装在里面。
venv="$PWD/python/oeh-sdk/.venv"

if [[ -z "${OEH_SMOKE_G1_MOCK_TIMEBOX:-}" ]]; then
    echo "smoke-g1-mock: cargo build -p oeh-cli"
    cargo build -p oeh-cli --quiet
    export OEH_SMOKE_G1_MOCK_TIMEBOX=1
    exec timeout 90 "$self" "$@"
fi

for bin in oeh-adapter-unitree oeh-distill-vision; do
    if [[ ! -x "$venv/bin/$bin" ]]; then
        echo "smoke-g1-mock: $venv/bin/$bin 不在。先按 docs/local-env.md 把三个 Python 包装进那个 venv：" >&2
        echo "  uv venv --python 3.12 python/oeh-sdk/.venv" >&2
        echo "  uv pip install --python python/oeh-sdk/.venv/bin/python -e 'python/oeh-sdk[dev,frames]' -e python/oeh-adapter-unitree -e python/oeh-distill-vision -e python/oeh-console" >&2
        exit 1
    fi
done

oeh="./target/debug/oeh"
if [[ ! -x "$oeh" ]]; then
    echo "smoke-g1-mock: $oeh is missing — unset OEH_SMOKE_G1_MOCK_TIMEBOX and run this script again" >&2
    exit 1
fi

tmp_dir="$(mktemp -d)"
export OEH_RPC_UDS="$tmp_dir/oeh.sock"
log_dir="$tmp_dir/logs"
patch="$tmp_dir/patch.yaml"
# 世界日志挪进临时目录：仓库里的 `./logs/g1` 是给人看的，不该被冒烟塞满，两次并发调用
# 也不该共用一个 run 目录（`rpc-server` 拿 run 目录名当帧通道的 run_tag，而 iceoryx2
# 的服务名是机器全局的）。
printf -- '- { id: world-log, config: { dir: %s, segment_mb: 16 } }\n' "$log_dir" >"$patch"
kernel_pid=""
adapter_pid=""
vision_pid=""

cleanup() {
    local status=$?
    # 先收外面那两个（它们连着内核），再收内核：反过来的话适配器会先看见连接断掉，
    # 在自己的日志里留一串和这次冒烟无关的错。
    for pid in "$vision_pid" "$adapter_pid" "$kernel_pid"; do
        if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
            kill "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    # 三个进程的命令行里都有这个临时目录（内核是 `--patch`，另外两个是 `--socket`），
    # 所以这一条 pgrep 就是"这次冒烟有没有留下孤儿"的完整答案。
    local orphans
    orphans="$(pgrep -f -- "$tmp_dir" 2>/dev/null | grep -v "^$$\$" || true)"
    if [[ -n "$orphans" ]]; then
        echo "smoke-g1-mock: 留下了进程（pid: $(echo "$orphans" | tr '\n' ' ')）" >&2
        # shellcheck disable=SC2086
        kill $orphans 2>/dev/null || true
        status=1
    fi
    rm -rf "$tmp_dir"
    exit "$status"
}
trap cleanup EXIT
# `timeout` 到点发的是 SIGTERM，而没有 TERM 陷阱的非交互 bash 会直接死掉、**不跑** EXIT
# 陷阱——三个进程就都成了孤儿。显式 `exit 124`（`timeout` 自己的退出码）让收尾走回上面
# 那条路。
trap 'echo "smoke-g1-mock: timed out" >&2; exit 124' TERM INT

rpc() { "$oeh" rpc --uds "$OEH_RPC_UDS" call "$@"; }

# 有界轮询：`<描述> <次数> <命令…>`，命令成功就返回，次数用光就带着最后一次的输出失败。
# 每一次轮询都会先确认内核还活着——内核死了的话再等下去只是在等一个不会来的答案。
wait_for() {
    local what="$1" tries="$2"
    shift 2
    local i=0
    until "$@" >/dev/null 2>&1; do
        i=$((i + 1))
        if [[ -n "$kernel_pid" ]] && ! kill -0 "$kernel_pid" 2>/dev/null; then
            echo "smoke-g1-mock: 内核在「$what」之前就退出了：" >&2
            cat "$tmp_dir/kernel.log" >&2
            exit 1
        fi
        if (( i >= tries )); then
            echo "smoke-g1-mock: 等不到「$what」（$tries 次 × 0.1 s）" >&2
            "$@" >&2 2>&1 || true
            exit 1
        fi
        sleep 0.1
    done
    echo "smoke-g1-mock: ok - $what"
}

fiber_active() { rpc robot/health | tr ',' '\n' | grep -q "\"plugin\": \"$1\"" ; }
fiber_active_and_lowstate_fresh() { rpc robot/state | grep -q '"fresh.lowstate": true'; }

echo "smoke-g1-mock: $oeh run --profile profiles/g1-mock.yaml --for 12 (uds=$OEH_RPC_UDS, logs=$log_dir)"
"$oeh" run --profile profiles/g1-mock.yaml --patch "$patch" --for 12 >"$tmp_dir/kernel.log" 2>&1 &
kernel_pid=$!

# UDS 文件是 bind() 那一刻就有的，但"文件存在"跟"监听器已经在 accept"中间没有别的信号
# 可看，不如直接重试要调用的那个方法。
wait_for "rpc 起来了（robot/health）" 50 rpc robot/health
# 控制器 2026-09-21 裁定：刺激必须等两个脑**都 attach 之后**才开始——内核不重放 attach
# 之前的事件，抢在前面的那一条 `obs/person` 对快脑来说等于没发生过。
wait_for "快脑 attach 了（brain-fast 的 fiber）" 50 fiber_active brain-fast
wait_for "慢脑 attach 了（brain-slow 的 fiber）" 50 fiber_active brain-slow

echo "smoke-g1-mock: oeh-adapter-unitree --backend mock --scene person:0.6"
"$venv/bin/oeh-adapter-unitree" --socket "$OEH_RPC_UDS" --backend mock --scene person:0.6 \
    >"$tmp_dir/adapter.log" 2>&1 &
adapter_pid=$!
wait_for "机器人连上来了（oeh-adapter-unitree 的 fiber）" 100 fiber_active oeh-adapter-unitree
wait_for "lowstate 在流（fresh.lowstate）" 100 fiber_active_and_lowstate_fresh

# 跨过 `wake/fast.yaml` 的 500 ms 唤醒预算窗口（理由见文件头）。
sleep 1

echo "smoke-g1-mock: oeh-distill-vision --detector synthetic"
"$venv/bin/oeh-distill-vision" --socket "$OEH_RPC_UDS" --detector synthetic \
    >"$tmp_dir/vision.log" 2>&1 &
vision_pid=$!

echo "smoke-g1-mock: waiting for the kernel's own --for 12 to finish"
if ! wait "$kernel_pid"; then
    echo "smoke-g1-mock: kernel exited non-zero:" >&2
    cat "$tmp_dir/kernel.log" >&2
    exit 1
fi
kernel_pid=""

replay="$tmp_dir/replay.jsonl"
"$oeh" log replay "$log_dir" >"$replay" 2>"$tmp_dir/replay.err"

fail() {
    echo "smoke-g1-mock: 缺了「$1」" >&2
    echo "--- 世界日志最后 40 行（$log_dir）---" >&2
    tail -40 "$replay" >&2
    echo "--- 适配器最后 10 行 ---" >&2
    tail -10 "$tmp_dir/adapter.log" >&2
    echo "--- 视觉 sidecar 最后 10 行 ---" >&2
    tail -10 "$tmp_dir/vision.log" >&2
    exit 1
}

# 一条链接 = 一串 grep 的与。第一个参数是描述，其余每个都是一条 grep 的模式，全部命中
# 的**第一行**就是这一条链接，拿到的是 `<行号>:<整行>`。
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

# 1. 眼睛看见了人。`source` 也断言：这条事件必须是那个 Python sidecar 发的，不是内核
#    自己造的。
l1="$(link 'obs/detections{label:"person", 0.6 m}（源：oeh-distill-vision）' \
    '"kind":"obs/detections"' '"source":"rpc:oeh-distill-vision"' '"label":"person"' '"nearest_person_m":0.6')"
# 2. 内核把"看见什么"蒸成"这意味着什么"：0.6 ≤ `distill-ground` 的 0.8 m。
l2="$(link 'obs/person{near:true}（distill-ground）' \
    '"kind":"obs/person","source":"distill-ground"' '"near":true')"
# 3. 那一条 `obs/person` 真的叫醒了快脑（没有被唤醒预算压掉）。
l3="$(link 'brain/wake{brain_id:"fast", kind:"obs/person", suppressed:false}' \
    '"kind":"brain/wake"' '"brain_id":"fast"' '"kind":"obs/person"' '"suppressed":false')"
trace="$(printf '%s' "$l3" | sed -n 's/.*"trace_id":"\([^"]*\)".*/\1/p')"
[[ -n "$trace" ]] || fail "那条 brain/wake 上的 trace_id"
# 4/5. 同一个 turn 的提案与裁决。
l4="$(link "act/proposed{capability:\"walk\"}（trace $trace）" \
    "\"trace_id\":\"$trace\"" '"kind":"act/proposed"' '"capability":"walk"')"
l5="$(link "act/refused{stage:\"rules\"} by rule-scene（trace $trace）" \
    "\"trace_id\":\"$trace\"" '"kind":"act/refused","source":"admission"' '"stage":"rules"' \
    '"verdict":"deny"},"panicked":false,"rule":"rule-scene"')"

n1="${l1%%:*}"; n2="${l2%%:*}"; n3="${l3%%:*}"; n4="${l4%%:*}"; n5="${l5%%:*}"
if ! (( n1 < n2 && n2 < n3 && n3 < n4 && n4 < n5 )); then
    echo "smoke-g1-mock: 五条都在，但顺序不对（行号 $n1 $n2 $n3 $n4 $n5）" >&2
    fail "按序的那条链"
fi
echo "smoke-g1-mock: ok - obs/detections($n1) → obs/person($n2) → brain/wake($n3) → act/proposed{walk}($n4) → act/refused by rule-scene($n5)"

# 6. §12：一个 turn 的 `brain/*` 与 `act/*` 共用一个 trace_id，`--trace` 能把这条链单独
#    捞出来——"日志可查"是这条链的最后一环，不是一句形容。
by_trace="$tmp_dir/trace.jsonl"
"$oeh" log replay "$log_dir" --trace "$trace" >"$by_trace" 2>/dev/null
for kind in brain/wake brain/turn_start act/proposed act/refused; do
    grep -q "\"kind\":\"$kind\"" "$by_trace" || fail "log replay --trace $trace 里的 $kind"
done
if grep -v "\"trace_id\":\"$trace\"" "$by_trace" | grep -q .; then
    fail "log replay --trace 只回这一个 trace（混进了别的）"
fi
echo "smoke-g1-mock: ok - oeh log replay --trace $trace（$(wc -l <"$by_trace") 条，全是这一条链）"

echo "smoke-g1-mock: ok"
