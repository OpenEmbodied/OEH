"""ops/pod/sample_resources.py: pod CPU and RAM from the container's cgroup, not the host's /proc."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

OPS = Path(__file__).resolve().parents[1] / "ops/pod"


def _module():
    spec = importlib.util.spec_from_file_location("sample_resources", OPS / "sample_resources.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(root: Path, files: dict[str, str]) -> Path:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text + "\n", encoding="utf-8")
    return root


def test_cgroup_v2_reads_the_containers_group_and_working_set(tmp_path):
    sampler = _module()
    group = {"cpu.stat": "usage_usec 5000000\nuser_usec 4000000", "memory.current": str(10 * 2**30),
             "memory.stat": f"anon 1\ninactive_file {2 * 2**30}", "cpu.max": "1600000 100000",
             "memory.max": str(64 * 2**30)}
    root = _write(tmp_path / "private", group)  # a private cgroup namespace: the group is the mount's root
    self_cgroup = _write(tmp_path, {"self-private": "0::/"}) / "self-private"
    assert sampler.cgroup(root, self_cgroup) == {"scope": "cgroup v2", "cpu_usec": 5_000_000,
                                                 "mem_bytes": 8 * 2**30, "mem_limit_bytes": 64 * 2**30,
                                                 "cpu_limit_cores": 16.0}
    host = _write(tmp_path / "host", {"cpu.stat": "usage_usec 99999999999",
                                      **{f"kubepods/pod1/{k}": v for k, v in group.items()}})
    self_cgroup = _write(tmp_path, {"self-host": "0::/kubepods/pod1"}) / "self-host"
    assert sampler.cgroup(host, self_cgroup)["cpu_usec"] == 5_000_000
    unlimited = _write(tmp_path / "unlimited", {**group, "cpu.max": "max 100000", "memory.max": "max"})
    reading = sampler.cgroup(unlimited, tmp_path / "missing")
    assert reading["cpu_limit_cores"] is None and reading["mem_limit_bytes"] is None


def test_cgroup_v1_and_no_cgroup(tmp_path):
    sampler = _module()
    root = _write(tmp_path / "v1", {"cpu,cpuacct/cpuacct.usage": "7000000000", "cpu,cpuacct/cpu.cfs_quota_us": "-1",
                                    "cpu,cpuacct/cpu.cfs_period_us": "100000",
                                    "memory/memory.usage_in_bytes": str(3 * 2**30),
                                    "memory/memory.stat": f"cache 5\ntotal_inactive_file {2**30}",
                                    "memory/memory.limit_in_bytes": "9223372036854771712"})
    assert sampler.cgroup(root, tmp_path / "missing") == {"scope": "cgroup v1", "cpu_usec": 7_000_000,
                                                          "mem_bytes": 2 * 2**30, "mem_limit_bytes": None,
                                                          "cpu_limit_cores": None}
    assert sampler.cgroup(tmp_path / "empty", tmp_path / "missing") is None


def test_rows_use_the_pod_figures_and_keep_the_host_apart(tmp_path):
    sampler = _module()
    host = {"cpus": 256, "host_memory": {"total_mb": 1_000_000, "used_mb": 140_000}, "load1": 30.0}
    group = {"scope": "cgroup v2", "mem_limit_bytes": 64 * 2**30, "cpu_limit_cores": 16.0}
    before = {**host, "t": 0.0, "host_ticks": (1000, 900), "gpus": [],
              "cgroup": {**group, "cpu_usec": 1_000_000, "mem_bytes": 0}}
    after = {**host, "t": 10.0, "host_ticks": (2000, 1800),
             "gpus": [{"index": 0, "mem_used_mb": 24303, "mem_total_mb": 46068, "util_pct": 4}],
             "cgroup": {**group, "cpu_usec": 31_000_000, "mem_bytes": 9 * 2**30}}
    row = sampler._row(before, after, 10.0, 2, 0, 1)
    assert (row["scope"], row["cpu_busy_cores"], row["used_mb"], row["limit_mb"], row["cpu_limit_cores"]) \
        == ("cgroup v2", 3.0, 9 * 1024, 64 * 1024, 16.0)
    assert (row["host_cpu_busy_cores"], row["host_used_mb"], row["attempts"], row["shared_services"]) \
        == (25.6, 140_000, 2, 1)
    bare = sampler._row({**before, "cgroup": None}, {**after, "cgroup": None}, 10.0, 0, 1, 0)
    assert (bare["scope"], bare["cpu_busy_cores"], bare["used_mb"], bare["attempts"]) == ("host", 25.6, 140_000, 1)

    out = tmp_path / "samples.jsonl"
    old = {"t": 1, "cpus": 256, "cpu_busy_cores": 26.5, "load1": 1, "total_mb": 1_000_000, "used_mb": 143_757,
           "gpus": [{"index": 0, "mem_used_mb": 24303, "mem_total_mb": 46068, "util_pct": 0}], "attempts": 0,
           "shared_services": 1}  # a row from before the cgroup columns
    out.write_text("\n".join(json.dumps(r) for r in (old, row, {**row, "used_mb": 10 * 1024})) + "\n")
    zero, two = sampler.summary(out)
    assert (zero["scope"], zero["peak_ram_mb"], zero["cpu_limit_cores"], zero["ram_limit_mb"]) \
        == ("host", 143_757, 256, 1_000_000)
    assert (two["attempts"], two["samples"], two["scope"], two["peak_ram_mb"], two["ram_limit_mb"]) \
        == (2, 2, "cgroup v2", 10 * 1024, 64 * 1024)
    assert (two["host_cpus"], two["host_peak_ram_mb"], two["gpus"]) \
        == (256, 140_000, {0: {"peak_mem_mb": 24303, "mean_util_pct": 4.0}})
