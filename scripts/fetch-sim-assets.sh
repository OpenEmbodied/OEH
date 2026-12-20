#!/usr/bin/env bash
# 把 `--backend mujoco` 要的两份上游资产按**提交号**取到 third_party/：
#   unitree_mujoco/unitree_robots/g1/…            机器人 MJCF + mesh（BSD-3-Clause，~36 MB）
#   unitree_rl_mjlab/deploy/robots/g1/…/velocity/v0  训练好的速度策略 policy.onnx + deploy.yaml（Apache-2.0）
#
# 只用 git（稀疏检出 + depth 1），Linux / macOS / WSL2 通用；重复跑是幂等的（提交号没变就
# 什么都不做）。不进 git 的理由见 third_party/README.md；不在运行时下载的理由和 YOLO 权重
# 一样：一台开机自己去联网拉模型的机器人不是个好机器人。
#
#   scripts/fetch-sim-assets.sh                       # -> ./third_party
#   OEH_SIM_ASSETS=/data/oeh-assets scripts/fetch-sim-assets.sh   # 换目录（适配器认同一个变量）
set -euo pipefail
cd "$(dirname "$0")/.."
root="${OEH_SIM_ASSETS:-$PWD/third_party}"

# 钉死的提交。升级 = 改这两行、跑一遍、把新的 ASSETS.lock 里的 sha256 对一眼。
UNITREE_MUJOCO_COMMIT="1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"    # unitreerobotics/unitree_mujoco  main @ 2026-09-07
UNITREE_RL_MJLAB_COMMIT="1425b15f73bd4095f0df53709d7c389c3eb9e790"  # unitreerobotics/unitree_rl_mjlab main @ 2026-04-13

command -v git >/dev/null 2>&1 || { echo "fetch-sim-assets: 需要 git" >&2; exit 1; }
mkdir -p "$root"

fetch() { # <name> <url> <commit> <sparse paths...>
    local name="$1" url="$2" commit="$3"
    shift 3
    local dir="$root/$name"
    if [[ -f "$dir/.oeh-commit" && "$(cat "$dir/.oeh-commit")" == "$commit" ]]; then
        echo "fetch-sim-assets: $name @ ${commit:0:12} 已在 $dir"
        return
    fi
    rm -rf "$dir"
    mkdir -p "$dir"
    git -C "$dir" init -q
    git -C "$dir" remote add origin "$url"
    git -C "$dir" sparse-checkout init --cone
    git -C "$dir" sparse-checkout set "$@"
    git -C "$dir" fetch -q --depth 1 origin "$commit"
    git -C "$dir" checkout -q FETCH_HEAD
    # 只留文件：.git 里是整包对象，而这个目录的身份由 .oeh-commit 与 ASSETS.lock 记录。
    rm -rf "$dir/.git"
    echo "$commit" >"$dir/.oeh-commit"
    echo "fetch-sim-assets: $name @ ${commit:0:12} -> $dir ($*)"
}

fetch unitree_mujoco   https://github.com/unitreerobotics/unitree_mujoco.git   "$UNITREE_MUJOCO_COMMIT"   unitree_robots/g1
fetch unitree_rl_mjlab https://github.com/unitreerobotics/unitree_rl_mjlab.git "$UNITREE_RL_MJLAB_COMMIT" deploy/robots/g1/config/policy/velocity/v0

files=(
    unitree_mujoco/unitree_robots/g1/g1_29dof.xml
    unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx
    unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/params/deploy.yaml
)
for f in "${files[@]}"; do
    [[ -f "$root/$f" ]] || { echo "fetch-sim-assets: 取完之后 $f 不在——上游布局变了？" >&2; exit 1; }
done

# macOS 没有 sha256sum，有 shasum。
if command -v sha256sum >/dev/null 2>&1; then sha=sha256sum; else sha="shasum -a 256"; fi
{
    echo "# 由 scripts/fetch-sim-assets.sh 写出，不要手改。升级提交号改脚本。"
    echo "unitree_mujoco $UNITREE_MUJOCO_COMMIT"
    echo "unitree_rl_mjlab $UNITREE_RL_MJLAB_COMMIT"
    (cd "$root" && $sha "${files[@]}")
} >"$root/ASSETS.lock"
echo "fetch-sim-assets: ok ($root/ASSETS.lock)"
