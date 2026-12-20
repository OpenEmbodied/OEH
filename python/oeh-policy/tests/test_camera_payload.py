"""Real-size camera frames through the real kernel (reviewer B2).

The fixtures elsewhere use 12x16 zero images, which PNG compresses to nothing. Here the three RoboDojo
cameras carry 320x240 uniform noise, which PNG cannot compress, so the camera event is as large as it
gets after the runtime's 320x240 thumbnail.
"""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from oeh_sdk.rpc import RpcError

from oeh_policy import runtime as runtime_module
from oeh_policy.contracts import CAMERAS
from oeh_policy.evidence import validate_attempt
from oeh_policy.runtime import Runtime

from test_runtime import FAKE_CODEX, execute, hybrid, run_decisions

pytestmark = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")

# The fake Codex also records the size of every attached image while the call's work directory exists.
SIZE_CODEX = FAKE_CODEX.replace(
    'stream.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt}) + "\\n")',
    'stream.write(json.dumps({"argv": sys.argv[1:], "prompt": prompt, "image_bytes": [os.path.getsize(a) '
    'for f, a in zip(sys.argv[1:], sys.argv[2:]) if f == "--image"]}) + "\\n")')


def textured(observation, seed=7):
    rng = np.random.default_rng(seed)
    for camera in CAMERAS:
        observation["vision"][camera]["color"] = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    return observation


def test_size_codex_patch_applied():
    assert "image_bytes" in SIZE_CODEX


async def test_fast_decisions_carry_real_size_textured_cameras(config, observation, backend):
    textured(observation)
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        size = len(json.dumps(runtime.camera_payload()))
        assert size > 12 * 64 * 1024  # three uncompressible 320x240 PNGs: far over the kernel's 64 KiB default
        rows = await runtime.get_action()
        await execute(runtime, rows, observation)
        rows = await runtime.get_action()
        await execute(runtime, rows, observation, terminal=True)
    finally:
        await runtime.close()
    assert runtime.gate.step == 4 and backend.calls == 2
    assert [e["kind"] for e in runtime.kernel_events].count("act/admitted") == 2
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


async def test_the_kernel_default_event_cap_refuses_the_same_frames(config, observation, backend, monkeypatch):
    # Reproduces B2: with the kernel's 64 KiB default the first fast decision cannot be emitted.
    monkeypatch.setattr(runtime_module, "MAX_EVENT_BYTES", 64 * 1024)
    textured(observation)
    runtime = Runtime(config, backend)
    try:
        await runtime.start()
        await runtime.update_obs(observation)
        with pytest.raises(RpcError, match="byte limit"):
            await runtime.get_action()
    finally:
        await runtime.close()


async def test_hybrid_escalation_hands_codex_three_real_size_frames(config, observation, backend, tmp_path,
                                                                    monkeypatch):
    home = hybrid(config, tmp_path, monkeypatch)
    (tmp_path / "codex").write_text(SIZE_CODEX)
    textured(observation)
    runtime = Runtime(config, backend)
    try:
        await run_decisions(runtime, observation, 4)
    finally:
        await runtime.close()
    calls = [json.loads(line) for line in (home / "calls.jsonl").read_text().splitlines()]
    assert calls and len(calls) == runtime.slow_calls
    for call in calls:
        # Each view arrives whole: a 320x240 noise PNG is ~230 KB.
        assert len(call["image_bytes"]) == 3 and min(call["image_bytes"]) > 200_000
    assert not [e for e in runtime.events if e["kind"] == "execution_stopped"
                and e["payload"]["reason"] not in {"episode_closed"}]
    assert validate_attempt(Path(config["output"]))["integrity_ok"]
