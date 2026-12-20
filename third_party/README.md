# third_party/

`--backend mujoco`（内嵌 MuJoCo 仿真）要的两份**上游**资产放在这里，由
`scripts/fetch-sim-assets.sh` 按提交号取来。**这个目录只有这一个文件进 git**（见根目录
`.gitignore`）：机器人的 mesh 有 36 MB，二进制进 git 是永久的，而上游本身就是公开仓库。

| 子目录 | 来源 | 许可 | 取什么 |
|---|---|---|---|
| `unitree_mujoco/` | https://github.com/unitreerobotics/unitree_mujoco | BSD-3-Clause | `unitree_robots/g1/`（`g1_29dof.xml` + `meshes/`） |
| `unitree_rl_mjlab/` | https://github.com/unitreerobotics/unitree_rl_mjlab | Apache-2.0 | `deploy/robots/g1/config/policy/velocity/v0/`（`policy.onnx` + `deploy.yaml`） |

提交号钉在脚本里；每个子目录下的 `.oeh-commit` 记着它是哪个提交，`ASSETS.lock` 记着三个
关键文件的 sha256。想换位置：`OEH_SIM_ASSETS=<dir>`，脚本和适配器认同一个变量。

不在运行时下载，理由和 YOLO 权重一样：一台开机自己去联网拉模型的机器人不是个好机器人。
