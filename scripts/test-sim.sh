#!/usr/bin/env bash
# 仿真那一半的**全量**测试：需要 `[sim]` 依赖与 third_party/ 的资产，所以不在核心 CI 里
# （核心 CI 的 python job 跑同一批文件，但没资产的测试会 skip）。这里把资产取来、把
# 依赖装上，再跑一遍——带真物理（`test_sim_worker.py`）和真渲染（`test_head_camera.py`，
# 没有 GL 的机器上 skip 而不是 fail：GL 有没有是 `--check` 的事）。整段 `timeout 300`。
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="$PWD/python/oeh-sdk/.venv"
[ -x "$VENV/bin/pytest" ] || { echo "test-sim.sh: $VENV 不在。先 scripts/setup-sim.sh（或按 docs/local-env.md §2 建 venv）。" >&2; exit 1; }
if ! "$VENV/bin/python" -c "import mujoco, onnxruntime, PIL, yaml" 2>/dev/null; then
    echo "test-sim.sh: 装 [sim] 依赖"
    if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$VENV/bin/python" -e 'python/oeh-adapter-unitree[sim]'
    else
        "$VENV/bin/python" -m pip install -e 'python/oeh-adapter-unitree[sim]'
    fi
fi
scripts/fetch-sim-assets.sh
start=$(date +%s)
timeout 300 bash -eo pipefail -c "
  cd python/oeh-adapter-unitree
  '$VENV/bin/pytest' -q -rs tests/test_sim_assets.py tests/test_sim_gestures.py tests/test_sim_policy.py \
      tests/test_sim_locomotion.py tests/test_sim_scene.py tests/test_sim_proxy.py tests/test_sim_worker.py \
      tests/test_backend_common.py tests/test_mujoco_backend.py tests/test_head_camera.py tests/test_cli_sim.py
"
echo "test-sim.sh: ok in $(( $(date +%s) - start ))s"
