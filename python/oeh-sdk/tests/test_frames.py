"""Frames across the language boundary, in both directions, against a real kernel.

This is the one part of the SDK that a Python-only test cannot check at all. Everything
about a frame channel is an agreement with the Rust side — the service name, the queue
depths, the event service hanging off `<channel>/ev`, the byte layout of a `Slice<u8>`
sample — and every one of those is agreed *outside* the JSON-RPC protocol, so there is
no fixture to compare against. If `oeh_sdk.frames` and `crates/oeh-rpc/src/frames.rs`
disagree about any of it, the symptom is not an error: it is a channel that stays empty
while both sides report themselves healthy. Only a real kernel on the other end of the
shared memory can tell the difference.

So the two tests here are the two directions:

* Python publishes into a channel the kernel named in `plugin/register`, and the
  kernel's ingress thread turns those bytes into frames in its `FrameStore` — visible
  as `robot/health`'s `frames` counter climbing for that stream.
* Python subscribes to a channel the kernel named in `stream/subscribe`, and reads the
  `lowstate` frames a kernel-side producer is publishing at 500 Hz.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from oeh_sdk import Plugin, StreamDecl

pytest.importorskip("iceoryx2", reason="frame transport needs the `frames` extra")

from oeh_sdk.frames import FramePublisher, FrameSubscriber  # noqa: E402


async def test_python_publishes_frames_the_kernel_ingests(kernel, client):
    """A cross-process plugin's stream is a stream like any other, once bytes flow.

    `robot/health` is the observation that matters. It reports what the kernel's
    `FrameStore` believes, so a rising `frames` for `arm_state` means the bytes made it
    all the way in — through the channel, through the ingress thread, into the store
    the distillers and the rule chain read from. A test that only asserted the
    publisher did not raise would pass with the two sides on different channels.
    """
    p = Plugin(
        name="py-src",
        streams=[StreamDecl("arm_state", "oeh.ArmState", 50.0)],
        heartbeat_ms=500,
    )
    r = await p.register(client)
    assert r.state == "active"

    # The channel comes from the register result, never from string formatting here:
    # it carries this run's tag, and the kernel is already subscribed to that exact
    # name (`plugin/register` waits for the ingress thread's ports before answering).
    pub = FramePublisher(p.channels["arm_state"].channel)
    try:
        # Belt and braces on top of that handshake: the ingress loop polls with a
        # backoff, so a frame published in the first instant would still be picked up,
        # just later. Waiting here keeps the assertion about *transport* rather than
        # about how quickly a freshly started thread gets to its first `receive`.
        await asyncio.sleep(0.3)
        for i in range(20):
            pub.publish_json({"i": i})
            await asyncio.sleep(0.01)

        async def seen():
            while True:
                h = await client.call("robot/health")
                s = next(
                    (s for s in h["streams"] if s["stream_id"] == "arm_state"), None
                )
                if s and s["frames"] >= 20:
                    return s
                await asyncio.sleep(0.05)

        s = await asyncio.wait_for(seen(), 5)
    finally:
        pub.close()

    # `age_ms` is how the watchdog knows a stream is alive; a frame that arrived but
    # was never timestamped would leave it `None` and every motion proposal would be
    # denied for a stream that is in fact flowing.
    assert s["age_ms"] is not None and s["age_ms"] < 2000


async def test_python_reads_a_kernel_stream(kernel, client):
    """The other direction: `stream/subscribe` is what makes a local stream leave.

    `lowstate` is produced *inside* the kernel, and nothing publishes it to shared
    memory until someone asks — the egress thread is started by this very call, which
    is why the subscriber below can be built immediately afterwards and expect frames.
    """
    ch = await client.call("stream/subscribe", {"stream_id": "lowstate"})
    assert ch["schema_id"] == "oeh.LowState@json"

    sub = FrameSubscriber(ch["channel"])
    try:
        frames = []
        for _ in range(100):
            frames += sub.poll_json()
            if len(frames) >= 5:
                break
            await asyncio.sleep(0.02)
    finally:
        sub.close()

    # Not just "five samples arrived" but "five samples that are the payload the
    # `schema_id` promised" — the `LowState` in `crates/oeh-proto/src/payload.rs`.
    assert len(frames) >= 5 and "gravity_proj_z" in json.dumps(frames[0])
