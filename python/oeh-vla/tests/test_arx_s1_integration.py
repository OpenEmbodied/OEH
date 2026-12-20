"""S1 integration: the Python half of the acceptance rows, plus the opt-in real kernel.

Two halves, and they prove different things.

**In process** (always runs, no kernel): the lease heartbeat really fires for the whole
of a ``finish`` hold, the ledger event payloads a run emits really reconstruct the
runtime ledger through ``distill-arx-ledger``'s ordering guard, and the payload's
``gripper_measured`` really differs from ``states[6]/[13]`` when something is held — the
correction of CONTRACT §2.1, pinned end to end rather than at one layer.

**Against a real kernel** (``OEH_TEST_KERNEL=/abs/path/to/oeh``, built with
``cargo build -p oeh-cli --locked``): the shipped ``bundles/robodojo-arx-x5.yaml`` and
``profiles/robodojo-eval.yaml`` are booted by the real binary over a real Unix socket,
``ArxMotionPlugin`` registers against a fake backend, a Python ``Brain`` attaches, and
every proposal goes through the real admission chain. That is the only place in the
repository where the plugin, the rules, the distillers and the profile are all the real
thing at once; ``crates/oeh-admission/tests/robodojo_s1_e2e.rs`` covers the same rows
with the capabilities registered in-process, and does so inside ``cargo test``.

Nothing here is a RoboDojo result. The backend is a kinematic fixture and the policy is
a constant; ``training_eligible`` is false for everything these tests produce.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pytest

from arx_fakes import FakeArxBackend, FixtureClient, make_primitives
from oeh_sdk import Brain, Client, ExecCtx, Plugin
from oeh_vla.arx_ledger import ARMS
from oeh_vla.arx_plugin import LEASE_TTL_S, LEDGER_KIND, ArxMotionPlugin

#: `python/oeh-vla/tests` → `python/oeh-vla` → `python` → the repository root.
#: Built from `__file__`, never from the cwd: pytest may be invoked from anywhere.
REPO = Path(__file__).resolve().parents[3]

#: CONTRACT §4.1. The ledger event carries exactly these keys — no more, no fewer.
LEDGER_KEYS = {
    "schema", "episode_id", "seq", "registration", "primitive", "outcome", "stop_reason",
    "executed_steps", "gripper_cmd", "gripper_measured", "holding", "native_step",
    "native_step_limit", "native_steps_remaining", "native_terminal", "native_success",
    "arms_home", "eef",
}


# ==========================================================================================
# Shared doubles
# ==========================================================================================


class SlowBackend(FakeArxBackend):
    """:class:`FakeArxBackend` with a per-step wall cost.

    The offline fake steps instantly, so a hold over it takes no measurable time and
    nothing about heartbeating could be observed. RPent's evidence puts a real simulator
    step at ~0.45 s; a couple of milliseconds here reproduces the *shape* (a hold is a
    long sequence of slow round trips) at a length a test can afford.
    """

    def __init__(self, *, step_delay_s: float = 0.0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.step_delay_s = float(step_delay_s)

    async def step(self, action: Any) -> dict[str, Any]:
        if self.step_delay_s:
            await asyncio.sleep(self.step_delay_s)
        return await super().step(action)


class TimedFixtureClient(FixtureClient):
    """:class:`FixtureClient` that timestamps notifications.

    "How many heartbeats" is only half the lease question; the half that actually
    decides whether a lease survives is "how long was the longest gap between two of
    them". Only a timestamped record can answer the second one.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stamped: list[tuple[float, str, dict]] = []

    def notify(self, method: str, params: dict) -> None:
        self.stamped.append((time.monotonic(), method, params))
        super().notify(method, params)

    def beats(self) -> list[float]:
        return [t for t, m, _ in self.stamped if m == "capability/heartbeat"]


class LedgerMirror:
    """A pure-Python mirror of ``distill-arx-ledger``: ordering guard + register writes.

    Deliberately a re-implementation and not a binding: this file cannot run the Rust
    distiller, so what it can prove is that the payloads the plugin *emits* carry
    everything the guard needs and reconstruct the runtime ledger when replayed in
    order. The Rust side of the same claim is
    ``crates/oeh-distill/tests/arx_ledger.rs``; the two must agree on the guard's key,
    which is ``(episode_id, registration, seq)``.
    """

    def __init__(self) -> None:
        self.registers: dict[str, Any] = {}
        self.accepted: list[int] = []
        self._key: tuple[str, int] | None = None
        self._seq = -1

    def consume(self, payload: dict) -> bool:
        key = (payload["episode_id"], int(payload["registration"]))
        seq = int(payload["seq"])
        if key == self._key and seq <= self._seq:
            return False  # stale: a reordered or duplicated event
        if key != self._key:
            # A different episode OR a different registration re-arms the high-water
            # mark, which is what lets a mid-episode plugin reconnect (seq back to 0)
            # recover instead of freezing the registers forever.
            self._seq = -1
        self._key = key
        self._seq = seq
        for arm in ARMS:
            self.registers[f"gripper_cmd.{arm}"] = payload["gripper_cmd"][arm]
            self.registers[f"gripper_measured.{arm}"] = payload["gripper_measured"][arm]
            self.registers[f"holding.{arm}"] = payload["holding"][arm]
            self.registers[f"eef_position.{arm}"] = payload["eef"][arm]["position"]
            self.registers[f"eef_quaternion.{arm}"] = payload["eef"][arm]["quaternion_wxyz"]
        for key_name in (
            "native_step",
            "native_step_limit",
            "native_steps_remaining",
            "native_terminal",
            "native_success",
            "arms_home",
        ):
            self.registers[key_name] = payload[key_name]
        self.registers["arx_episode_id"] = payload["episode_id"]
        self.registers["arx_ledger_seq"] = seq
        self.registers["arx_ledger_registration"] = int(payload["registration"])
        self.accepted.append(seq)
        return True


def ctx_for(client: FixtureClient, params: dict | None = None) -> ExecCtx:
    return ExecCtx(client, "exec-1", "trace-1", params or {})


# ==========================================================================================
# 1. The lease heartbeat across a real `finish` hold
# ==========================================================================================


async def test_a_finish_hold_heartbeats_throughout_and_sends_one_row_per_backend_step():
    """CONTRACT §7.2 and design §4's S1 row 5, at the plugin layer.

    Two facts in one run, because they are the two halves of the same claim:

    * ``hold_block`` is an amortisation of ``observe`` and chunk bookkeeping, NOT a
      batch — 15 rows is 15 ``backend.step`` awaits. Anyone who later "optimises" the
      hold into one call per chunk will fail the ``15 * chunks == steps`` assertion,
      and the wall-clock model that ``finish_wait_s`` was sized from goes with it.
    * the lease is held the whole way. The count bound is CONTRACT §4's
      ``floor(hold_wall_s / interval)``, minus one beat of slack: ``asyncio.sleep``
      never returns early, so the loop's true period is ``interval`` plus scheduling
      delay and the accumulated drift can cost at most a beat at this length. The
      assertion that actually matters is the one after it — no gap between consecutive
      beats came anywhere near ``lease_ttl_s``.
    """
    interval = 0.05
    backend = SlowBackend(step_delay_s=0.002, terminal_at_step=45)
    backend.outcome_data = {
        "native_success": True,
        "native_score": 1.0,
        "status": "success",
        "native_control_steps": 45,
    }
    _, executor, primitives, _ = await make_primitives(backend, clock=time.monotonic)
    assert primitives.hold_block == 15, "the contract's default; the arithmetic below assumes it"
    client = TimedFixtureClient()
    plugin = ArxMotionPlugin(primitives, heartbeat_interval_s=interval)
    await plugin.register(client)

    started = time.monotonic()
    result = await plugin.cap_finish(
        {"status": "failure", "summary": "hold to native termination"}, ctx_for(client)
    )
    hold_wall_s = time.monotonic() - started
    await plugin.unregister()

    # One row per backend step, three chunks of fifteen.
    hold_chunks = len(executor.chunks)
    assert backend.steps == 45, backend.steps
    assert hold_chunks == 3, hold_chunks
    assert backend.steps == 15 * hold_chunks, (backend.steps, hold_chunks)
    assert result["held_steps_until_native_termination"] == 45
    assert result["native_outcome"] == "resolved"

    beats = client.beats()
    expected = math.floor(hold_wall_s / interval)
    assert len(beats) >= max(1, expected - 1), (len(beats), expected, hold_wall_s)
    gaps = [b - a for a, b in zip(beats, beats[1:])]
    assert gaps, "a hold this long must have produced more than one beat"
    assert max(gaps) < LEASE_TTL_S, (
        f"the longest gap between two heartbeats was {max(gaps):.3f}s, and the lease is "
        f"{LEASE_TTL_S}s — a real kernel would have expired it"
    )
    # No lease task outlives the body.
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "oeh-arx-lease"]


def test_the_plugin_overrides_nothing_the_sdk_dispatches_through():
    """A subclass may not shadow a private the SDK calls on itself.

    `Plugin._on_execute` calls `self._run(decl, call, ctx)` for every execution, and
    `ArxMotionPlugin` once had a `_run(name, ctx, coro_factory)` of its own. Python
    resolved `self._run` to the subclass, the bodies were handed the wrong three
    arguments, the lease task died on `AttributeError` before its first beat, and every
    primitive came back to the brain as `cancelled{reason: "lease expired"}` five
    seconds later. The offline tests could not see it — they call the bodies directly —
    so this is the guard: the plugin must not redefine ANY private of the base class it
    does not deliberately extend.
    """
    theirs = {
        name
        for name in vars(Plugin)
        if name.startswith("_") and not name.startswith("__")
    }
    ours = {name for name in vars(ArxMotionPlugin) if name.startswith("_")}
    assert theirs & ours == set(), sorted(theirs & ours)
    # `register` IS deliberately extended, and it must chain.
    assert "register" in vars(ArxMotionPlugin)


# ==========================================================================================
# 2. Ledger → event → payload → registers
# ==========================================================================================


async def test_the_emitted_ledger_events_reconstruct_the_runtime_ledger_through_the_guard():
    """The Python half of the "the ledger reconstructs" acceptance row.

    Drive a scripted episode through the real ``ArxPrimitives`` and the real
    ``ArxMotionPlugin``, take the ``obs/arx_x5_ledger`` payloads off the wire, and
    replay them through the ordering guard. What comes out must be what the runtime
    ledger holds — if the payload dropped a channel, or the guard's key were wrong, the
    two would drift and every rule downstream would be reading a ledger that never
    existed.
    """
    backend = FakeArxBackend(held_width={"left": 0.71})
    _, _, primitives, _ = await make_primitives(backend)
    client = FixtureClient()
    plugin = ArxMotionPlugin(primitives, heartbeat_interval_s=0.005)
    await plugin.register(client)  # emits seq 0, `primitive: null`

    await plugin.cap_set_gripper({"arm": "left", "opening": 0.0, "steps": 4}, ctx_for(client))
    await plugin.cap_move_relative(
        {"left": {"dz": 0.01}, "speed": 0.3, "max_steps": 6}, ctx_for(client)
    )
    await plugin.cap_wait({"steps": 3}, ctx_for(client))
    await plugin.unregister()

    payloads = [e["payload"] for e in client.events(LEDGER_KIND)]
    assert len(payloads) == 4, [p["primitive"] for p in payloads]
    assert [p["seq"] for p in payloads] == [0, 1, 2, 3]
    assert [p["primitive"] for p in payloads] == [
        None,
        "arx_x5_set_gripper",
        "arx_x5_move_relative",
        "arx_x5_wait",
    ]
    for payload in payloads:
        # JSON-clean: no NaN, no Inf, no numpy scalars (CONTRACT §4.1, §7.8).
        json.dumps(payload, allow_nan=False)
        assert set(payload) == LEDGER_KEYS, set(payload) ^ LEDGER_KEYS

    mirror = LedgerMirror()
    assert all(mirror.consume(p) for p in payloads), "an in-order replay drops nothing"
    for arm in ARMS:
        assert mirror.registers[f"gripper_cmd.{arm}"] == pytest.approx(
            primitives.ledger.gripper_cmd[arm]
        ), arm
    assert mirror.registers["arx_episode_id"] == primitives.ledger.episode_id
    assert mirror.registers["arx_ledger_seq"] == 3
    assert mirror.registers["holding.left"] is True

    # The guard: a stale seq under the same (episode, registration) is dropped, while a
    # reconnect — same episode, seq back to 0, registration bumped — is accepted.
    stale = dict(payloads[1])
    assert mirror.consume(stale) is False
    reconnect = dict(payloads[0], registration=payloads[0]["registration"] + 1)
    assert mirror.consume(reconnect) is True
    assert mirror.registers["arx_ledger_seq"] == 0


async def test_the_payload_measures_the_object_not_the_command_it_was_given():
    """CONTRACT §2.1, pinned at the event layer.

    Squeezing the alarm clock leaves ``states[6]`` at the command (0.0) while the
    measurement is the clock's width (0.71). Sourcing ``gripper_measured`` from
    ``states`` — the bug that cost 3/3 analytic carries in RPent — would make these two
    numbers equal and ``holding`` false for every real grasp. This test fails in exactly
    that case.
    """
    backend = FakeArxBackend(held_width={"left": 0.71})
    _, _, primitives, _ = await make_primitives(backend)
    client = FixtureClient()
    plugin = ArxMotionPlugin(primitives, heartbeat_interval_s=0.005)
    await plugin.register(client)
    await plugin.cap_set_gripper({"arm": "left", "opening": 0.0, "steps": 4}, ctx_for(client))
    await plugin.unregister()

    payload = client.events(LEDGER_KIND)[-1]["payload"]
    states = backend.observe()["states"]
    commanded = float(states[6])
    measured = payload["gripper_measured"]["left"]
    assert commanded == pytest.approx(0.0), commanded
    assert measured == pytest.approx(0.71), measured
    assert measured != pytest.approx(commanded), (
        "gripper_measured came out equal to states[6] — it is being read from the "
        "command channel again (design §1.1)"
    )
    assert payload["gripper_cmd"]["left"] == pytest.approx(commanded)
    assert payload["holding"]["left"] is True
    # The right arm is untouched: open command, open measurement, not holding.
    assert payload["holding"]["right"] is False


# ==========================================================================================
# 3. The real kernel (opt-in)
# ==========================================================================================

KERNEL = os.environ.get("OEH_TEST_KERNEL")
needs_kernel = pytest.mark.skipif(
    not KERNEL,
    reason="set OEH_TEST_KERNEL=/abs/path/to/oeh (cargo build -p oeh-cli --locked) to opt in",
)

sys.path.insert(0, str(REPO / "experiments" / "harness-vla"))
from arx_kernel_patch import await_arx_ready, kernel_patch  # noqa: E402

class ScriptedBrain(Brain):
    """A brain the test drives one proposal at a time, inside one long-lived turn.

    One turn rather than one turn per proposal, on purpose. Opening a turn needs a wake,
    a wake is rate limited by the wake budget, and rebuilding the kernel's budget
    bookkeeping in a test is both verbose and easy to get subtly wrong (see
    ``crates/oeh-admission/tests/plan2b_e2e.rs``, which decided the same thing). The
    turn timeout is the profile's 30 minutes, so holding one open costs nothing.
    """

    brain_id = "slow"
    #: Sent inline on `brain/attach`, which is how a remote brain's wake policy reaches
    #: the kernel at all — `wake/arx.yaml` is the file the RUNNER hands its brain, and
    #: nothing in the bundle reads it. `obs/arx_test_poke` is this test's doorbell.
    wake_policy = {
        "default": "accumulate",
        "rules": {"obs/arx_test_poke": "wake", "act/refused": "accumulate"},
        "budget": {"max_consecutive_wakes": 64, "min_interval_ms": 0},
    }

    def __init__(self) -> None:
        super().__init__()
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.turn_open = asyncio.Event()

    async def on_turn(self, turn) -> None:
        self.turn_open.set()
        while True:
            item = await self.inbox.get()
            if item is None:
                break
            capability, params, future = item
            try:
                future.set_result(await turn.propose(capability, params, timeout=600))
            except Exception as exc:  # noqa: BLE001 - handed to the awaiting test
                future.set_exception(exc)
        await turn.done()

    async def propose(self, capability: str, params: dict) -> dict:
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        await self.inbox.put((capability, params, future))
        return await future

    async def finish_turn(self) -> None:
        await self.inbox.put(None)


class LogWatcher:
    """`log/tail` on its own connection: the world log, live, as the test's evidence."""

    def __init__(self, client) -> None:
        self.client = client
        self.events: list[dict] = []

    async def start(self) -> None:
        self.client.on_notification("event", self.events.append)
        await self.client.call("log/tail", {"prefixes": ["act", "brain", "safety", "health"]})

    def of_kind(self, kind: str) -> list[dict]:
        return [e for e in self.events if e.get("kind") == kind]

    def refusal(self, proposal_id: str) -> dict:
        found = [
            e
            for e in self.of_kind("act/refused")
            if e.get("payload", {}).get("proposal_id") == proposal_id
        ]
        assert found, f"no act/refused for {proposal_id}: {[e['kind'] for e in self.events]}"
        return found[-1]

    def rules_in_trace(self, event: dict) -> list[str]:
        return [step.get("rule") for step in event.get("payload", {}).get("trace", [])]


def ledger_event(
    *,
    seq: int,
    registration: int = 99,
    episode_id: str,
    gripper: dict,
    holding: dict,
    remaining: int = 800,
    arms_home: bool = False,
    native_terminal: bool = False,
) -> dict:
    """A CONTRACT §4.1 payload the test emits itself.

    Used only where the run has to be put into a state the fake backend cannot reach on
    its own — an unknown ledger, or arms already home. `event/emit` cannot set `source`
    (the kernel stamps `rpc:<conn>`), and `distill-arx-ledger` does not look at it.
    """
    return {
        "schema": "oeh.arx_x5.ledger.v1",
        "episode_id": episode_id,
        "seq": seq,
        "registration": registration,
        "primitive": None,
        "outcome": None,
        "stop_reason": None,
        "executed_steps": 0,
        "gripper_cmd": gripper,
        "gripper_measured": {"left": 0.71, "right": 0.99},
        "holding": holding,
        "native_step": 1000 - remaining,
        "native_step_limit": 1000,
        "native_steps_remaining": remaining,
        "native_terminal": native_terminal,
        "native_success": False,
        "arms_home": arms_home,
        "eef": {
            arm: {"position": [0.0, 0.0, 0.30], "quaternion_wxyz": [1.0, 0.0, 0.0, 0.0]}
            for arm in ARMS
        },
    }


class KernelRun:
    """A real `oeh run` over the shipped profile, with the plugin and a brain attached."""

    def __init__(self, tmp: Path, *, exploration: bool, backend: FakeArxBackend) -> None:
        self.tmp = tmp
        self.exploration = exploration
        self.backend = backend
        self.proc: subprocess.Popen | None = None
        self.plugin_client = None
        self.brain_client = None
        self.watch_client = None
        self.plugin: ArxMotionPlugin | None = None
        self.primitives = None
        self.brain: ScriptedBrain | None = None
        self.watcher: LogWatcher | None = None
        self._log = None

    async def start(self) -> None:
        socket = self.tmp / "oeh.sock"
        patch = kernel_patch(
            socket=socket,
            exploration=self.exploration,
            wake_path=REPO / "wake/arx.yaml",
            session_dir=self.tmp / "sessions",
            log_dir=self.tmp / "logs",
            estop_flag=self.tmp / "estop",
            spec_path=REPO / "task/robodojo/organize_table.json",
        )
        patch_path = self.tmp / "kernel-patch.json"
        patch_path.write_text(json.dumps(patch, indent=2) + "\n")
        profile = "robodojo-explore.yaml" if self.exploration else "robodojo-eval.yaml"
        self._log = (self.tmp / "kernel.log").open("w")
        self.proc = subprocess.Popen(
            [
                KERNEL,
                "run",
                "--profile",
                str(REPO / "profiles" / profile),
                "--bundles-dir",
                str(REPO / "bundles"),
                "--patch",
                str(patch_path),
            ],
            cwd=self.tmp,
            stdout=self._log,
            stderr=self._log,
        )
        for _ in range(400):
            if socket.exists():
                break
            if self.proc.poll() is not None:
                raise RuntimeError((self.tmp / "kernel.log").read_text())
            await asyncio.sleep(0.025)
        else:
            raise RuntimeError(f"no socket after 10 s: {(self.tmp / 'kernel.log').read_text()}")

        # 1. The motion plugin. Its `register()` emits the seq-0 ledger event, which is
        #    what `distill-arx-ledger` turns into BOOT → STANDING.
        self.plugin_client = await Client.connect_uds(socket)
        _, _, self.primitives, _ = await make_primitives(self.backend, clock=time.monotonic)
        self.plugin = ArxMotionPlugin(self.primitives)
        await self.plugin.register(self.plugin_client)
        # 2. Only now is the readiness predicate satisfiable (see `await_arx_ready`).
        await await_arx_ready(self.plugin_client, timeout_s=30.0)
        # 3. The log, live, on its own connection.
        self.watch_client = await Client.connect_uds(socket)
        self.watcher = LogWatcher(self.watch_client)
        await self.watcher.start()
        # 4. The brain, then one poke to open its turn. Attach first: the kernel does
        #    not replay events from before the attach.
        self.brain_client = await Client.connect_uds(socket)
        self.brain = ScriptedBrain()
        await self.brain.attach(self.brain_client)
        await self.plugin_client.call(
            "event/emit", {"kind": "obs/arx_test_poke", "payload": {"why": "open a turn"}}
        )
        await asyncio.wait_for(self.brain.turn_open.wait(), timeout=20)

    async def emit_ledger(self, payload: dict) -> None:
        await self.watch_client.call(
            "event/emit",
            {
                "kind": LEDGER_KIND,
                "payload": payload,
                "salience": 90,
                "collapse_key": "arx_ledger",
            },
        )

    async def state(self) -> dict:
        return await self.plugin_client.call("robot/state")

    async def registers(self, predicate, *, what: str, cap_s: float = 5.0) -> dict:
        """Poll `robot/state` until the registers satisfy `predicate`. Never a sleep.

        The plugin awaits its `event/emit` before returning the capability result, and
        `distill-arx-ledger` runs inline on `WorldLog::append`, so in practice this
        returns on the first read — the loop is here so that a slower machine reports a
        real timeout instead of a confusing assertion on a half-written ledger.
        """
        deadline = time.monotonic() + cap_s
        while True:
            state = await self.state()
            registers = state.get("state", {})
            if predicate(registers):
                return registers
            if time.monotonic() >= deadline:
                raise AssertionError(f"timed out waiting for {what}: {state}")
            await asyncio.sleep(0.02)

    async def stop(self) -> None:
        if self.brain is not None:
            with _quiet():
                await self.brain.finish_turn()
                await self.brain.detach()
        if self.plugin is not None:
            with _quiet():
                await self.plugin.unregister()
        for client in (self.brain_client, self.watch_client, self.plugin_client):
            if client is not None:
                with _quiet():
                    await client.close()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGINT)
            try:
                await asyncio.to_thread(self.proc.wait, timeout=10)
            except subprocess.TimeoutExpired:  # pragma: no cover - a wedged kernel
                self.proc.kill()
                await asyncio.to_thread(self.proc.wait)
        if self._log is not None:
            self._log.close()


class _quiet:
    """Swallow teardown errors: a half-closed connection must not mask the real failure."""

    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: Any) -> bool:
        return True


@needs_kernel
async def test_the_shipped_eval_profile_clamps_refuses_and_admits_through_a_real_kernel():
    """Design §4's S1 acceptance rows 1-3, plus "a normal recipe is not falsely refused".

    Everything here is the shipped article: the real `oeh` binary, the real
    `bundles/robodojo-arx-x5.yaml`, the real `profiles/robodojo-eval.yaml`, the real
    `ArxMotionPlugin` over a Unix socket, a real Python `Brain` proposing through
    `turn/propose`. The only fixtures are the robot (a kinematic fake) and the policy.
    """
    with tempfile.TemporaryDirectory(prefix="oeharx-") as short:
        tmp = Path(short)
        backend = FakeArxBackend(held_width={"left": 0.71}, max_episode_steps=100_000)
        run = KernelRun(tmp, exploration=False, backend=backend)
        try:
            await run.start()
            brain, watch = run.brain, run.watcher

            state = await run.state()
            assert state["fsm"] == "STANDING", state
            assert "gripper_cmd.left" in state["state"]

            # -- squeeze, so the ledger says "holding" ------------------------------------
            outcome = await brain.propose(
                "arx_x5_set_gripper", {"arm": "left", "opening": 0.0, "steps": 4}
            )
            assert outcome["outcome"] == "executed", outcome
            registers = await run.registers(
                lambda r: r.get("holding.left") is True,
                what="the squeeze to reach `holding.left`",
            )
            assert registers["gripper_cmd.left"] == pytest.approx(0.0), registers

            # -- S1 row 1: a full-speed carry is clamped ----------------------------------
            outcome = await brain.propose(
                "arx_x5_move_relative", {"speed": 1.0, "left": {"dz": 0.10}, "max_steps": 6}
            )
            assert outcome["outcome"] == "executed", outcome
            clamped = watch.of_kind("act/clamped")
            assert len(clamped) == 2, [c["payload"]["rule"] for c in clamped]
            rules = {c["payload"]["rule"] for c in clamped}
            assert rules == {"rule-carry-speed", "rule-hold-no-rotation"}, rules
            started = watch.of_kind("act/started")[-1]["payload"]["params"]
            assert started["speed"] == pytest.approx(0.4), started
            assert started["left"]["dz"] == pytest.approx(0.03), started

            # -- S1 row 2: a wrist turn while holding is refused --------------------------
            outcome = await brain.propose(
                "arx_x5_move_relative", {"left": {"dyaw_deg": 10.0}}
            )
            assert outcome["outcome"] == "refused", outcome
            refused = watch.of_kind("act/refused")[-1]
            assert refused["payload"]["stage"] == "rules", refused
            assert "rule-hold-no-rotation" in watch.rules_in_trace(refused), refused

            # -- S1 row 3: an unknown ledger refuses the two moves ------------------------
            # A reconnect shape: same episode, `registration` bumped, `seq` back to 0 —
            # which is exactly what the distiller's guard is built to accept.
            episode = run.primitives.ledger.episode_id
            await run.emit_ledger(
                ledger_event(
                    seq=0,
                    registration=101,
                    episode_id=episode,
                    gripper={"left": None, "right": None},
                    holding={"left": None, "right": None},
                )
            )
            registers = await run.registers(
                lambda r: "holding.left" in r and r["holding.left"] is None,
                what="the unknown ledger to reach the registers",
            )
            assert registers["gripper_cmd.left"] is None, registers

            outcome = await brain.propose("arx_x5_move_eef", {"left": {"position": [0.31, 0.2, 0.25]}})
            assert outcome["outcome"] == "refused", outcome
            refused = watch.of_kind("act/refused")[-1]
            assert "rule-carry-speed" in watch.rules_in_trace(refused), refused

            # ... but the escape hatches stay reachable (CONTRACT §2.2). The body fails
            # on its own ledger (`act/result{ok:false}`) rather than being refused by the
            # chain — that asymmetry is deliberate, so the arms can always get home.
            outcome = await brain.propose("arx_x5_wait", {"steps": 2})
            assert outcome["outcome"] in ("executed", "failed"), outcome
            assert not [
                e
                for e in watch.of_kind("act/refused")
                if e["payload"].get("capability") == "arx_x5_wait"
            ], "wait must never be refused by the chain on an unknown ledger"
        finally:
            await run.stop()


@needs_kernel
async def test_a_normal_short_recipe_is_never_refused_by_the_shipped_chain():
    """The falsification side of design §5's "fail-closed might refuse a good run".

    Establish the ledger, close the gripper, carry at 3 cm, settle, go home, finish. If
    any of it is refused or clamped, the chain is too tight for the recipe that actually
    produced the three organize_table successes.
    """
    with tempfile.TemporaryDirectory(prefix="oeharx-") as short:
        tmp = Path(short)
        backend = FakeArxBackend(held_width={"left": 0.71}, max_episode_steps=100_000)
        run = KernelRun(tmp, exploration=False, backend=backend)
        try:
            await run.start()
            brain, watch = run.brain, run.watcher
            recipe = [
                ("arx_x5_set_gripper", {"arm": "left", "opening": 0.0, "steps": 4}),
                ("arx_x5_move_relative", {"speed": 0.3, "left": {"dz": 0.02}, "max_steps": 6}),
                ("arx_x5_wait", {"steps": 3}),
                ("arx_x5_return_to_start", {"lift_m": 0.05, "max_steps": 40, "open_grippers": True}),
            ]
            for capability, params in recipe:
                outcome = await brain.propose(capability, params)
                assert outcome["outcome"] == "executed", (capability, outcome)

            # Arms home, grippers open: `rule-finish-gate` has nothing to ask about.
            await run.emit_ledger(
                ledger_event(
                    seq=0,
                    registration=201,
                    episode_id=run.primitives.ledger.episode_id,
                    gripper={"left": 1.0, "right": 1.0},
                    holding={"left": False, "right": False},
                    arms_home=True,
                )
            )
            outcome = await brain.propose(
                "arx_x5_finish", {"status": "failure", "summary": "fixture run, no score"}
            )
            assert outcome["outcome"] == "executed", outcome

            assert watch.of_kind("act/refused") == [], [
                e["payload"] for e in watch.of_kind("act/refused")
            ]
            assert watch.of_kind("act/clamped") == [], [
                e["payload"] for e in watch.of_kind("act/clamped")
            ]
            assert watch.of_kind("act/ask") == [], [e["payload"] for e in watch.of_kind("act/ask")]
            assert len(watch.of_kind("act/admitted")) == len(recipe) + 1
        finally:
            await run.stop()


@pytest.mark.slow  # 20 s of real wall clock: the 5 s lease turns over four times
@needs_kernel
async def test_a_finish_success_holds_its_lease_across_a_long_real_hold():
    """Design §4's S1 row 5, against the real kernel's own lease sweep.

    `arx_x5_finish` has a 5 s lease and this hold runs for about 20 s of wall clock, so
    the lease turns over four times; the only thing keeping the execution registered is
    `ArxMotionPlugin._hold_lease` sending `capability/heartbeat` every 0.25 s. The
    shortened-but-real 20 s stands in for the 5-8 minutes a real episode holds for — the
    mechanism is identical, and the arithmetic (TTL vs interval) is what is under test.

    `crates/oeh-admission/tests/arx_lease.rs` covers the same guarantee at 480 simulated
    seconds on a `ManualClock`, because the kernel's clock plugin cannot be swapped.
    """
    hold_s = 20.0
    step_delay = 0.01
    steps = int(hold_s / step_delay)
    with tempfile.TemporaryDirectory(prefix="oeharx-") as short:
        tmp = Path(short)
        backend = SlowBackend(
            step_delay_s=step_delay,
            terminal_at_step=steps,
            max_episode_steps=100_000,
            held_width={"left": 0.71},
        )
        backend.outcome_data = {
            "native_success": False,
            "native_score": 0.0,
            "status": "timeout",
            "native_control_steps": steps,
        }
        run = KernelRun(tmp, exploration=False, backend=backend)
        try:
            await run.start()
            # Grippers open and arms home, so `rule-finish-gate` lets a `success` claim
            # through without an Ask — this test is about the lease, not the gate.
            await run.emit_ledger(
                ledger_event(
                    seq=0,
                    registration=301,
                    episode_id=run.primitives.ledger.episode_id,
                    gripper={"left": 1.0, "right": 1.0},
                    holding={"left": False, "right": False},
                    arms_home=True,
                )
            )
            started = time.monotonic()
            outcome = await run.brain.propose(
                "arx_x5_finish",
                {"status": "success", "summary": "fixture hold to native termination"},
            )
            elapsed = time.monotonic() - started

            assert outcome["outcome"] == "executed", outcome
            assert elapsed > hold_s / 2, (
                f"the hold returned after {elapsed:.1f}s, which is too fast to have held "
                f"{steps} steps — the lease arithmetic was not exercised"
            )
            assert run.watcher.of_kind("act/lease_expired") == [], [
                e["payload"] for e in run.watcher.of_kind("act/lease_expired")
            ]
            assert run.watcher.of_kind("act/cancelled") == [], [
                e["payload"] for e in run.watcher.of_kind("act/cancelled")
            ]
            assert backend.steps >= steps, backend.steps
            # A requested success never overrides the native verdict (CONTRACT §1.2).
            result = outcome["result"]
            assert result["requested_success"] is True
            assert result["native_success"] is False
            assert result["status"] == "failure"
        finally:
            await run.stop()
