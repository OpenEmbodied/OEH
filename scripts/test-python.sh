#!/usr/bin/env bash
# Python 侧的核心测试：每个包各跑一次 pytest，整段套一个硬上限。
#
# 一个解释器跑全部：`python/oeh-sdk/.venv` 是这个工作区唯一的 venv（SDK 的 README 建的
# 那个），别的包以 editable 装进它——这些包彼此是依赖关系（适配器、视觉 sidecar、控制台
# 都依赖 SDK，视觉 sidecar 和控制台的 e2e 还依赖适配器），各自一个 venv 只会让"装了哪一版"
# 变成一个要查的问题。建法（macOS/Linux 一样）：
#
#   python3.14 -m venv python/oeh-sdk/.venv
#   python/oeh-sdk/.venv/bin/pip install \
#     -e 'python/oeh-sdk[dev,frames]' -e 'python/oeh-vla[dev,openwam]' -e python/oeh-jev \
#     -e 'python/oeh-adapter-unitree[dev]' -e 'python/oeh-distill-vision[dev]' \
#     -e 'python/oeh-console[dev]'
#
# `frames`（iceoryx2）装不上的机器仍然是绿的：三个用到共享内存的文件都在模块顶端
# `pytest.importorskip("iceoryx2", ...)`，于是降级成 skip 而不是 collection error。
#
# 包的**源码目录**下面还会再显式进一次 PYTHONPATH，原因见那一段注释（macOS 的
# `UF_HIDDEN` 会让 Python 3.14 静默跳过 editable 安装的 `.pth`）。所以这个脚本即使在
# editable 安装失效的机器上也是可复现的。
#
# `python/oeh-eval` 不在这里：它和 `python/oeh-policy` 一起由 `scripts/test-eval.sh` 对着真内核跑（CI 的 `eval` job），
# 那里列出每一个 skip 并给 skip 数设上限。
#
# 跑的是**六个包加两个独立测试目录**，不是原来的四个包。`oeh-vla`、`oeh-jev`、
# `experiments/harness-vla/tests` 和 `tests/` 当初不在这个循环里，意味着这个分支真正新增
# 的那些测试一次都没进过仓库自己的门禁——门禁绿不代表这棵树绿，这正是要避免的事。
#
# 还不存在的包/目录跳过：它们按计划分任务落地，缺一个不该让整个脚本变红。
set -euo pipefail
cd "$(dirname "$0")/.."
VENV="$PWD/python/oeh-sdk/.venv"
if [ ! -x "$VENV/bin/pytest" ]; then
  echo "test-python.sh: $VENV/bin/pytest 不在。先按上面的注释（或 python/oeh-sdk/README.md）建 venv。" >&2
  exit 1
fi

# GNU `timeout` 不在 macOS 的默认 PATH 上（coreutils 里叫 `gtimeout`）。没有这一段的话，
# 在开发机上跑这个脚本得到的是 `timeout: command not found`——一条与被测代码毫无关系的
# 失败，而下面一个测试都没跑过。和 `scripts/ci.sh` 里的那个 shim 逐字一致。
timebox() {
    if command -v timeout >/dev/null 2>&1; then
        timeout "$@"
    elif command -v gtimeout >/dev/null 2>&1; then
        gtimeout "$@"
    else
        echo "test-python.sh: 没有 timeout/gtimeout，这一次没有 $1 s 的硬上限" >&2
        shift
        "$@"
    fi
}

# 预先构建一次内核，而不是让第一个用到它的 pytest 会话去构建：`cargo build` 的时间会被
# 算进下面的时间盒，而一次冷构建比所有测试加起来都长。已经构建过就是个空操作。
KERNEL=""
if command -v cargo >/dev/null 2>&1; then
  cargo build -p oeh-cli
  [ -x "$PWD/target/debug/oeh" ] && KERNEL="$PWD/target/debug/oeh"
fi
# 有内核就把那几条"选择加入"的真内核测试打开（ARX S1 的端到端、原生内核那几条）。没有
# cargo 的机器上它们照旧 skip，而不是失败。
export OEH_TEST_KERNEL="$KERNEL"

# 六个包的源码目录显式放进 PYTHONPATH，而不是只依赖上面那几个 editable 安装。
#
# 为什么要多这一道：editable 安装靠 site-packages 里的 `__editable__*.pth` 在解释器启动
# 时 `exec` 一行 import 把 finder 挂上去，而 **Python 3.14 的 `site.addpackage` 会跳过带
# macOS `UF_HIDDEN` 标志的 `.pth` 文件**（`_trace("Skipping hidden .pth file")`，然后静默
# return）。这棵树在 `~/Documents` 下，这里的文件会被打上 `UF_HIDDEN`——于是 pip 刚装完
# 是好的，过一会儿同一个 venv 里 `import oeh_sdk` 就变成 `ModuleNotFoundError`，而且没有
# 任何报错说明原因。`chflags nohidden python/oeh-sdk/.venv/lib/*/site-packages/*.pth` 能救
# 回来，但那是要人记得的一步。
#
# PYTHONPATH 先于 site-packages，所以它同时也保证跑的是**这棵树**的源码，而不是别的
# worktree 装进来的同名包——这个工作区里并排放着好几个 worktree，那正是会发生的事。
PYTHONPATH_PARTS=""
for pkg in oeh-sdk oeh-vla oeh-jev oeh-eval oeh-adapter-unitree oeh-distill-vision oeh-console; do
  [ -d "$PWD/python/$pkg" ] || continue
  PYTHONPATH_PARTS="${PYTHONPATH_PARTS:+$PYTHONPATH_PARTS:}$PWD/python/$pkg"
done
export PYTHONPATH="${PYTHONPATH_PARTS}${PYTHONPATH:+:$PYTHONPATH}"

# 默认跑快集（PR 跑的就是它）：标了 `slow` 的用例（真实时钟的长等待，例如 `oeh-vla` 那条
# 20 s 的租约保持；标记登记在各包 pyproject.toml 里）被 `-m 'not slow'` 筛掉，pytest 把它们
# 报成 "deselected"。`OEH_TEST_FULL=1` 跑全部，合并之后的那一遍就是这样跑的。
if [ "${OEH_TEST_FULL:-0}" = 1 ]; then
  SELECT=""
  echo "test-python.sh: 全集（OEH_TEST_FULL=1）"
else
  SELECT="-m 'not slow'"
  echo "test-python.sh: 快集，标了 slow 的用例不跑（OEH_TEST_FULL=1 连它们一起跑）"
fi

start=$(date +%s)
# 300 s 而不是原来的 180：多了四个测试目录，而且 `OEH_TEST_KERNEL` 一开，`oeh-vla` 里
# 三条真内核集成测试就从 skip 变成真的跑（各自启一个内核；快集里是其中两条，全集合计约半分钟）。
timebox 300 bash -eo pipefail -c "
  for d in \\
    \"$PWD/python/oeh-sdk\" \\
    \"$PWD/python/oeh-vla\" \\
    \"$PWD/python/oeh-jev\" \\
    \"$PWD/python/oeh-adapter-unitree\" \\
    \"$PWD/python/oeh-distill-vision\" \\
    \"$PWD/python/oeh-console\" \\
    \"$PWD/experiments/harness-vla\" \\
    \"$PWD\" ; do
    label=\"\${d#$PWD/}\"; [ \"\$label\" = \"$PWD\" ] && label='.'
    [ -d \"\$d/tests\" ] || { echo \"skip \$label (no tests)\"; continue; }
    echo \"== \$label ==\"
    (cd \"\$d\" && \"$VENV/bin/pytest\" -q $SELECT tests)
  done
"
echo "test-python.sh: ok in $(( $(date +%s) - start ))s"
