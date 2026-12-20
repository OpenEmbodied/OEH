"""Fixtures that run the tests against a **real kernel**, not a mock of one.

There is no fake server here on purpose. The things this SDK can get wrong — a method
name, a field spelling, who answers a reverse request, what happens to a capability
when its connection drops — are all things a hand-written stub would agree with, being
written from the same misunderstanding. So every test below boots `oeh run` on the
`dev-mock-rpc` profile in its own temp directory and talks to it over a real socket.

Each test gets its own kernel, which is also what keeps them isolated: the world log's
run directory is `run-<boot_unix_ms>`, and `rpc-server` uses that name as the frame
channels' `run_tag` — iceoryx2 service names are machine-global, so two kernels sharing
a namespace would deliver each other's frames.
"""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import signal
import subprocess
import tempfile
import time

import pytest

from oeh_sdk import Client

REPO = pathlib.Path(__file__).resolve().parents[3]
PROFILE = REPO / "profiles" / "dev-mock-rpc.yaml"
BUNDLES = REPO / "bundles"

#: How long to wait for the socket to appear. A debug-build kernel boots in well under
#: a second; this only has to be longer than a loaded machine's worst case.
BOOT_TIMEOUT_S = 10.0
#: How long SIGINT gets before SIGKILL.
STOP_TIMEOUT_S = 5.0
#: `sockaddr_un.sun_path` is 108 bytes including the NUL on Linux. pytest's `tmp_path`
#: is normally far shorter, but a long `TMPDIR` or a long test name can cross it, and
#: the failure ("path must be shorter than SUN_LEN") looks like a kernel bug rather
#: than a path-length problem.
SUN_PATH_MAX = 100


@pytest.fixture(scope="session")
def kernel_bin() -> pathlib.Path:
    """The `oeh` binary. `OEH_BIN` wins; otherwise build it once per session.

    A build failure *skips* rather than fails: this suite tests the SDK against the
    kernel, and "the Rust tree does not compile" is the Rust suite's finding to report,
    not something to be re-reported here as a Python failure.
    """
    override = os.environ.get("OEH_BIN")
    if override:
        return pathlib.Path(override)
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not on PATH and OEH_BIN is not set")
    r = subprocess.run(
        ["cargo", "build", "-p", "oeh-cli"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        pytest.skip(f"`cargo build -p oeh-cli` failed:\n{r.stderr[-2000:]}")
    path = REPO / "target" / "debug" / "oeh"
    if not path.exists():
        pytest.skip(f"{path} does not exist after a successful build")
    return path


@pytest.fixture
def kernel(kernel_bin: pathlib.Path, tmp_path: pathlib.Path, request):
    """Boot a kernel for one test; yields the path to its UDS socket.

    `cwd` is the temp directory, so every relative path in the profile (the world log,
    session logs, the e-stop flag) lands inside it and nothing leaks between tests.
    `OEH_RPC_UDS` moves the socket; `rpc-server` honours it only because the profile's
    `uds` is non-null, which is the whole point of that rule — an env var can relocate
    a listener but must not switch one on.

    A test that needs a different world says so with
    `@pytest.mark.kernel_patch([{"id": "rule-run-mode", "config": {"mode": "confirm"}}])`,
    which becomes a `--patch` layer on top of the profile. That is the same mechanism
    an operator uses, rather than a second profile that would drift from this one.
    """
    sockdir = tmp_path
    borrowed: pathlib.Path | None = None
    if len(str(tmp_path / "oeh.sock")) > SUN_PATH_MAX:
        borrowed = pathlib.Path(tempfile.mkdtemp(prefix="oeh-"))
        sockdir = borrowed
    sock = sockdir / "oeh.sock"

    argv = [
        str(kernel_bin),
        "run",
        "--profile",
        str(PROFILE),
        "--bundles-dir",
        str(BUNDLES),
    ]
    marker = request.node.get_closest_marker("kernel_patch")
    if marker is not None:
        # JSON is a subset of YAML, so a patch layer can be written without a YAML
        # dependency the SDK does not otherwise need.
        patch = tmp_path / "patch.yaml"
        patch.write_text(json.dumps(list(marker.args[0])))
        argv += ["--patch", str(patch)]

    out = open(tmp_path / "kernel.out", "w")
    err = open(tmp_path / "kernel.err", "w")
    proc = subprocess.Popen(
        argv,
        cwd=tmp_path,
        env={**os.environ, "OEH_RPC_UDS": str(sock)},
        stdout=out,
        stderr=err,
    )

    def diagnostics() -> str:
        out.flush()
        err.flush()
        tail = (tmp_path / "kernel.err").read_text()[-4000:]
        return f"kernel stderr:\n{tail}"

    deadline = time.monotonic() + BOOT_TIMEOUT_S
    while not sock.exists():
        if proc.poll() is not None:
            raise AssertionError(f"kernel exited with {proc.returncode}\n{diagnostics()}")
        if time.monotonic() > deadline:
            proc.kill()
            raise AssertionError(
                f"socket {sock} did not appear in {BOOT_TIMEOUT_S}s\n{diagnostics()}"
            )
        time.sleep(0.02)

    try:
        yield sock
    finally:
        if proc.poll() is None:
            # SIGINT, not SIGKILL: `oeh run` runs its dispose chain on Ctrl-C, and
            # a killed kernel would leave iceoryx2 services and a half-written log
            # segment behind for the next test to trip over.
            proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=STOP_TIMEOUT_S)
        out.close()
        err.close()
        if borrowed is not None:
            shutil.rmtree(borrowed, ignore_errors=True)


#: State-registry keys a motion proposal needs before it can possibly be admitted.
#: `rule-watchdog` denies until it knows when the last lowstate frame arrived, and
#: `rule-pose` denies until it knows which way is down — both deny on *absence*, which
#: is the fail-closed reading of "nobody is watching this".
READY_KEYS = ("last_frame_t_kernel.lowstate", "gravity_proj_z")


async def _await_ready(c: Client, timeout: float = 5.0) -> None:
    """Wait for a determinate starting world, the way the Rust harness does.

    A kernel answers RPC the instant it is up, but the distillers that the rule chain
    reads from run on their own periods: `distill-fsm` needs a lowstate frame to walk
    the FSM off BOOT, and `distill-watchdog` writes its registers every 50 ms. A test
    that proposes before then does not get a flaky failure — it gets a *deterministic*
    refusal ("no frame time for stream `lowstate`") that has nothing to do with what it
    was testing. Waiting here is the difference between testing the boundary protocol
    and testing the kernel's startup timing.
    """
    deadline = time.monotonic() + timeout
    while True:
        r = await c.call("robot/state")
        state = r.get("state") or {}
        if r.get("fsm") == "STANDING" and all(k in state for k in READY_KEYS):
            return
        if time.monotonic() > deadline:
            raise AssertionError(f"kernel did not settle within {timeout}s: {r}")
        await asyncio.sleep(0.02)


@pytest.fixture
async def client(kernel: pathlib.Path):
    """A connected client on a settled kernel, with a per-call timeout so a hung test
    fails fast rather than hanging the suite."""
    c = await Client.connect_uds(kernel, default_timeout=5.0)
    try:
        await _await_ready(c)
        yield c
    finally:
        await c.close()
