#!/usr/bin/env bash
# 一条命令把内嵌 MuJoCo 仿真（`--backend mujoco`）在这台机器上装好：venv、四个 Python 包
# + [sim]、上游资产，最后跑一遍 `--check` 告诉你还缺什么。Linux / macOS（Apple Silicon）/
# WSL2 通用；不需要 conda、不需要 C 编译器、不需要 root（GL 库缺了会**告诉**你 apt 命令，
# 不会替你 sudo）。重复跑是幂等的。
#
#   scripts/setup-sim.sh            # 然后：scripts/smoke-g1-sim.sh，或 README「Plan 6」的四个终端
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="$PWD/python/oeh-sdk/.venv"

os="$(uname -s)"
platform="linux"
case "$os" in
    Darwin) platform="macos" ;;
    Linux)  if grep -qi microsoft /proc/version 2>/dev/null; then platform="wsl2"; fi ;;
    *)      echo "setup-sim.sh: 不支持 $os（原生 Windows 请用 WSL2）" >&2; exit 1 ;;
esac
arch="$(uname -m)"
echo "setup-sim.sh: 平台 $platform ($arch)"
if [[ "$platform" == "macos" && "$arch" != "arm64" ]]; then
    echo "setup-sim.sh: 提醒：Intel Mac 上 onnxruntime>=1.20 与 iceoryx2 都没有 wheel（见 docs/local-env.md §3）；继续，但可能装不上。" >&2
fi

# 1. venv（有 uv 用 uv，没有用 python3 -m venv）
if [[ ! -x "$VENV/bin/python" ]]; then
    if command -v uv >/dev/null 2>&1; then
        echo "setup-sim.sh: uv venv --python 3.12 $VENV"
        uv venv --python 3.12 "$VENV"
    else
        py="$(command -v python3.12 || command -v python3.11 || command -v python3 || true)"
        [[ -n "$py" ]] || { echo "setup-sim.sh: 需要 python3.11+（或装 uv：https://docs.astral.sh/uv/）" >&2; exit 1; }
        echo "setup-sim.sh: $py -m venv $VENV"
        "$py" -m venv "$VENV"
    fi
fi
"$VENV/bin/python" - <<'PY'
import sys
if sys.version_info < (3, 11):
    sys.exit(f"setup-sim.sh: venv 里的 Python 是 {sys.version.split()[0]}，需要 3.11+（mujoco 3.5.0 有 3.10–3.13 的 wheel，oeh-sdk 要 3.11+）")
PY

# 2. 四个包 + [sim]（帧通道 iceoryx2 在 frames extra 里；Linux aarch64 / Intel Mac 没有它的 wheel）
pkgs=(-e "python/oeh-sdk[dev,frames]" -e "python/oeh-adapter-unitree[sim]" -e python/oeh-distill-vision -e python/oeh-console)
echo "setup-sim.sh: 装 ${#pkgs[@]} 个包进 $VENV"
if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" "${pkgs[@]}"
else
    "$VENV/bin/python" -m pip install --upgrade pip >/dev/null
    "$VENV/bin/python" -m pip install "${pkgs[@]}"
fi

# 3. 资产
scripts/fetch-sim-assets.sh

# 4. 平台提示（只提示，不动系统）
if [[ "$platform" != "macos" ]]; then
    if ! ldconfig -p 2>/dev/null | grep -q libEGL.so.1; then
        echo "setup-sim.sh: 这台机器上没有 libEGL.so.1——头部相机渲染不了。Debian/Ubuntu/WSL2：" >&2
        echo "    sudo apt install libegl1 libgl1-mesa-dri" >&2
        echo "  没有 root 的话见 docs/local-env.md §3（conda-forge mesalib）。物理与 lowstate 不受影响。" >&2
    fi
    if [[ "$platform" == "wsl2" ]]; then
        echo "setup-sim.sh: WSL2：--viewer 的窗口走 WSLg；想用宿主机 GPU 渲染，export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA（见 docs/local-env.md §3）"
    fi
else
    command -v mjpython >/dev/null 2>&1 || echo "setup-sim.sh: macOS 上 --viewer 需要 mjpython 在 PATH 上（$VENV/bin/mjpython；`source $VENV/bin/activate` 之后就有）"
fi

# 5. 这台机器缺什么
echo "setup-sim.sh: oeh-adapter-unitree --backend mujoco --check"
"$VENV/bin/oeh-adapter-unitree" --backend mujoco --check --config python/oeh-adapter-unitree/configs/g1-sim.yaml || {
    echo "setup-sim.sh: 上面 FAIL 的那几行是还差的东西；修完再跑一次这个脚本或直接 --check。" >&2
    exit 1
}
echo "setup-sim.sh: ok。下一步：scripts/smoke-g1-sim.sh，或 README「Plan 6」的四个终端。"
