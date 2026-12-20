# OEH VLA contracts and trajectories / VLA 契约与轨迹

This package adds an ARX X5 joint14 action contract, a single-owner executor,
an OEH motion plugin, and lossless episode archives. Model inference and Isaac
remain separate services; importing this package does not start either.

本包实现 ARX X5 双臂动作契约、独占执行器、OEH 插件、无损轨迹及 OpenWAM 显式转换。
范围检查不等同于机械臂碰撞或动力学安全验证，不能直接用于真机安全认证。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e 'python/oeh-vla[dev,openwam,trial]' -e python/oeh-sdk
PYTHONPATH=python/oeh-vla:python/oeh-sdk .venv/bin/python -m pytest python/oeh-vla/tests -q
```

- `contracts.py`: immutable episode/epoch/observation/model-bound chunks, robot-sourced limits, same-clock monotonic deadlines.
- `executor.py`: one owner, exact values, native terminal receipts, acknowledged stop, reset/replay protection.
- `plugin.py`: `arx_x5.execute_chunk`, submitted through the real OEH kernel; stops on disposal/connection loss.
- `native_action.py`: `arx_x5_vla_act`, translating an admitted Rust NativeBrain intent into a VLA chunk. The brain selects the subgoal and execution prefix; the checkpoint produces joint targets. Observation identity, expiry, reset and cancellation are checked before execution.
- `trajectory.py`: NPY arrays + fsynced JSONL + versioned SHA-256 manifests, including failed/aborted episodes.
- `openwam_export.py`: opt-in HDF5 conversion for the pinned OpenWAM reader; preserves source archives and distinguishes commanded/measured grippers.

See [trajectory contract / 轨迹格式](../../docs/vla-integration-open/trajectory-format.md)
and [live trial / 运行方案](../../experiments/harness-vla/README.md).
The [native-brain report / 内置 brain 报告](../../docs/vla-integration-open/native-brain-proposals.md)
separates synthetic integration evidence from the earlier real pure-VLA episodes.

Direct executor tests are separate from kernel admission and simulator evidence.
The experiment's dev simulation profile uses mock standing/watchdog signals;
the new robot contract adds joint-range checks, not general manipulation safety.

单元测试、真实 OEH 准入、模型推理和原生仿真分别验收。训练导出默认关闭：
需要明确的数据选择、完整时序、原生结果及坐标约定；禁止把 mock/replay 改称真实训练轨迹。
