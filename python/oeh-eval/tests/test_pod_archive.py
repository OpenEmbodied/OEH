"""Archive safety without a pod, network access, or real shutdown calls."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import pytest

POD = Path(__file__).resolve().parents[1] / "ops/pod"
spec = importlib.util.spec_from_file_location("archive_freshness", POD / "archive_freshness.py")
freshness = importlib.util.module_from_spec(spec)
spec.loader.exec_module(freshness)


def executable(path, body):
    path.write_text(body)
    path.chmod(0o755)


def manifest(directory, *, corrupt=False):
    directory.mkdir()
    (directory / "data").write_text("corrupt" if corrupt else "correct")
    path = directory / "manifest.sha256"
    path.write_text(hashlib.sha256(b"correct").hexdigest() + "  data\n")
    return path


def test_concurrent_verifiers_cannot_certify_each_others_corrupt_archive(tmp_path):
    real_sha = shutil.which("sha256sum")
    assert real_sha, "archive verification requires sha256sum"
    manifests = [manifest(tmp_path / "bad", corrupt=True), manifest(tmp_path / "good")]
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    unrelated = scratch / "af-chunk.unrelated"
    unrelated.write_text("another job owns this")
    markers = tmp_path / "markers"
    markers.mkdir()
    binary = tmp_path / "bin"
    binary.mkdir()
    # Both verifiers must reach checksum execution before either may finish.
    executable(binary / "sha256sum", f'''#!{sys.executable}
import os, pathlib, sys, time
markers = pathlib.Path({str(markers)!r})
(markers / pathlib.Path.cwd().name).touch()
deadline = time.monotonic() + 10
while len(list(markers.iterdir())) < 2:
    if time.monotonic() > deadline: sys.exit(99)
    time.sleep(.01)
os.execv({real_sha!r}, [{real_sha!r}] + sys.argv[1:])
''')
    env = {**os.environ, "TMPDIR": str(scratch), "PATH": str(binary) + os.pathsep + os.environ["PATH"]}
    jobs = [subprocess.Popen(["bash", str(POD / "archive_verify.sh"), str(path.parent), path.name],
                            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for path in manifests]
    try:
        outputs = [job.communicate(timeout=15)[0] for job in jobs]
        assert jobs[0].returncode != 0, outputs
        assert jobs[1].returncode == 0, outputs
        assert "verified 1 files" in outputs[1]
        assert list(scratch.iterdir()) == [unrelated]
    finally:
        for job in jobs:
            if job.poll() is None:
                job.kill()
                job.wait()


@pytest.mark.parametrize("failure", ["empty", "split", "checksum"])
def test_verifier_requires_nonempty_manifest_and_successful_children(tmp_path, failure):
    path = manifest(tmp_path / "archive")
    binary = tmp_path / "bin"
    binary.mkdir()
    if failure == "empty":
        path.write_text("")
    else:
        executable(binary / ("split" if failure == "split" else "sha256sum"), "#!/bin/sh\nexit 7\n")
    result = subprocess.run(["bash", str(POD / "archive_verify.sh"), str(path.parent), path.name],
                            env={**os.environ, "PATH": str(binary) + os.pathsep + os.environ["PATH"]},
                            capture_output=True, text=True, timeout=10)
    assert result.returncode != 0
    assert "verified " not in result.stdout


@pytest.mark.parametrize("corrupt_last", [False, True])
def test_verifier_waits_for_every_chunk(tmp_path, corrupt_last):
    archive = tmp_path / "archive"
    archive.mkdir()
    rows = []
    for index in range(17):
        value = f"contents {index}".encode()
        (archive / f"file-{index}").write_bytes(b"corrupt" if corrupt_last and index == 16 else value)
        rows.append(hashlib.sha256(value).hexdigest() + f"  file-{index}\n")
    (archive / "manifest.sha256").write_text("".join(rows))
    result = subprocess.run(["bash", str(POD / "archive_verify.sh"), str(archive), "manifest.sha256"],
                            capture_output=True, text=True, timeout=10)
    assert (result.returncode == 0) is not corrupt_last, result.stdout + result.stderr
    if not corrupt_last:
        assert "verified 17 files in 6 chunks" in result.stdout


def archived_source(tmp_path):
    source = tmp_path / "records"
    source.mkdir()
    data = source / "attempt.json"
    data.write_text("archived contents")
    started = time.time_ns()
    (tmp_path / "snapshot.json").write_text(json.dumps(freshness.source_inventory(tmp_path, ["records"])))
    return source, data, started


def status_file(root, started):
    status = root / "status.json"
    snapshot = root / "snapshot.json"
    status.write_text(json.dumps({"ok": True, "root": str(root), "sources": ["records"], "stamp": "pass",
                                  "snapshot": str(snapshot),
                                  "snapshot_sha256": hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                                  "snapshot_started_ns": started}))
    return status


def test_source_changed_during_verification_is_not_hidden_by_later_status(tmp_path):
    _, data, started = archived_source(tmp_path)
    data.write_text("new unarchived contents")
    status = status_file(tmp_path, started)  # later than the unarchived write, as in the original bug
    assert data.stat().st_mtime_ns <= status.stat().st_mtime_ns
    with pytest.raises(ValueError, match="changed-since-archive"):
        freshness.check_status(status, tmp_path)


@pytest.mark.parametrize("change", ["backdated", "added", "deleted", "missing_source"])
def test_freshness_detects_changed_inventory_and_restored_mtime(tmp_path, change):
    source, data, started = archived_source(tmp_path)
    if change == "backdated":
        old = data.stat()
        data.write_text("changed")
        os.utime(data, ns=(old.st_atime_ns, old.st_mtime_ns))
    elif change == "added":
        (source / "new").write_text("new")
    elif change == "deleted":
        data.unlink()
    else:
        shutil.rmtree(source)
    with pytest.raises((OSError, ValueError)):
        freshness.check_status(status_file(tmp_path, started), tmp_path)


def test_unchanged_snapshot_passes_but_old_status_without_boundary_fails(tmp_path):
    _, _, started = archived_source(tmp_path)
    status = status_file(tmp_path, started)
    assert freshness.check_status(status, tmp_path)["stamp"] == "pass"
    value = json.loads(status.read_text())
    del value["snapshot_started_ns"]
    status.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="snapshot boundary"):
        freshness.check_status(status, tmp_path)


def test_inventory_catches_deletion_with_unchanged_directory_timestamps(tmp_path, monkeypatch):
    _, data, started = archived_source(tmp_path)
    status = status_file(tmp_path, started)
    inventory = json.loads((tmp_path / "snapshot.json").read_text())
    data.unlink()
    # Linux can leave directory times unchanged within a clock tick. Reproduce that deterministically.
    del inventory["records/attempt.json"]
    monkeypatch.setattr(freshness, "source_inventory", lambda *_: inventory)
    with pytest.raises(ValueError, match="changed-since-archive"):
        freshness.check_status(status, tmp_path)


@pytest.mark.parametrize("change", ["unchanged", "during_verification", "before_stop"])
def test_archive_finish_gates_status_and_stop_on_snapshot_freshness(tmp_path, change):
    root, destination, scripts, binary = [tmp_path / name for name in ("source", "dest", "scripts", "bin")]
    for path in (root, scripts, binary):
        path.mkdir()
    records = root / "records"
    records.mkdir()
    data = records / "attempt.json"
    data.write_text("archived contents")
    for name in ("archive_finish.sh", "archive_verify.sh", "archive_freshness.py"):
        shutil.copy(POD / name, scripts / name)
    stopped = tmp_path / "stop-called"
    (scripts / "pod_self.sh").write_text(f'stop_this_pod() {{ touch "{stopped}"; }}\n')
    real_sha = shutil.which("sha256sum")
    assert real_sha and shutil.which("rsync")
    if change == "during_verification":
        executable(binary / "sha256sum", f'''#!{sys.executable}
import os, pathlib, sys
if '-c' in sys.argv:
    pathlib.Path({str(data)!r}).write_text('new unarchived contents')
os.execv({real_sha!r}, [{real_sha!r}] + sys.argv[1:])
''')
    elif change == "before_stop":
        executable(binary / "cp", f'''#!{sys.executable}
import pathlib, subprocess, sys
subprocess.run([{shutil.which("cp")!r}] + sys.argv[1:], check=True)
if any(arg.endswith('/status.json') for arg in sys.argv[1:]):
    pathlib.Path({str(data)!r}).write_text('changed after status publication')
''')
    result = subprocess.run(["bash", str(scripts / "archive_finish.sh"), str(destination), "records"],
                            env={**os.environ, "OEH_ARCHIVE_ROOT": str(root),
                                 "PATH": str(binary) + os.pathsep + os.environ["PATH"]},
                            capture_output=True, text=True, timeout=20)
    status = json.loads((root / "logs/archive/status.json").read_text())
    assert (result.returncode == 0) == (change == "unchanged"), result.stdout + result.stderr
    assert status["ok"] == (change != "during_verification")
    assert stopped.exists() == (change == "unchanged")
    assert (destination / "records/attempt.json").read_text() == "archived contents"
    if change == "unchanged":
        assert freshness.check_status(root / "logs/archive/status.json", root)["ok"]
    else:
        with pytest.raises(ValueError):
            freshness.check_status(root / "logs/archive/status.json", root)
