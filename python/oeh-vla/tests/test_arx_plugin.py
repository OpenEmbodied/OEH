"""The motion/control capability surface and the ledger event, against a transport fixture.

No kernel here, so no admission and no rule chain: this pins what the plugin *declares*
and *emits*, which is what the Rust side keys on.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from oeh_sdk import ExecCtx

from arx_fakes import FixtureClient, make_primitives
from oeh_vla.arx_plugin import (
    CAPABILITIES,
    LEASE_TTL_S,
    LEDGER_KIND,
    LEDGER_SCHEMA,
    ArxMotionPlugin,
)

LEDGER_KEYS = {
    "schema", "episode_id", "seq", "registration", "primitive", "outcome", "stop_reason",
    "executed_steps", "gripper_cmd", "gripper_measured", "holding", "native_step",
    "native_step_limit", "native_steps_remaining", "native_terminal", "native_success",
    "arms_home", "eef",
}


async def until(predicate, *, what: str, cap_s: float = 2.0) -> None:
    """Wait on a condition, never on a fixed sleep."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + cap_s
    while loop.time() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"timed out waiting for {what}")


async def wired(**kwargs):
    backend, executor, primitives, clock = await make_primitives(**kwargs)
    client = FixtureClient()
    plugin = ArxMotionPlugin(primitives, heartbeat_interval_s=0.005)
    return backend, executor, primitives, client, plugin


def ctx_for(client: FixtureClient, params: dict) -> ExecCtx:
    return ExecCtx(client, "exec-1", "trace-1", params)


# -- 1: the declared surface ---------------------------------------------------------------


async def test_declares_the_eight_capabilities_with_their_contract_shapes():
    _, _, _, client, plugin = await wired()
    try:
        await plugin.register(client)
        declared = {
            cap["name"]: cap
            for cap in client.calls[0][1]["capabilities"]
        }
        assert set(declared) == set(CAPABILITIES)
        for name, (class_, risk, schema) in CAPABILITIES.items():
            assert declared[name]["class"] == class_, name
            assert declared[name]["risk_level"] == risk, name
            assert declared[name]["params_schema"] == schema, name
            assert declared[name]["lease_ttl_s"] == LEASE_TTL_S, name
        # The two deliberate class deviations from design §3.1.
        assert declared["arx_x5_reset"]["class"] == "motion"
        assert declared["arx_x5_finish"]["class"] == "control"
        # `hold` is derived, never proposed.
        assert "hold" not in declared["arx_x5_finish"]["params_schema"]["properties"]
        manifest = client.calls[0][1]["manifest"]
        assert manifest["provide"] == ["adapter.arx_x5.primitives"]
    finally:
        await plugin.unregister()


async def test_every_schema_refuses_unknown_keys():
    _, _, _, _, plugin = await wired()
    for name, (_class, _risk, schema) in CAPABILITIES.items():
        assert schema["additionalProperties"] is False, name
        assert schema["type"] == "object", name


async def test_every_per_arm_sub_schema_refuses_the_other_capabilitys_keys():
    """The per-arm sub-schemas must close too, not just the top level.

    ``_absolute_target`` reads ``position``/``quaternion_wxyz`` and ignores
    ``dx``/``dy``/``dz``; ``_relative_target`` reads the deltas and ignores
    ``position``. An arm object carrying a key from the *other* capability is therefore
    a request whose meaning differs between the rule that measures it and the body that
    executes it — and the kernel's validator defaults ``additionalProperties`` to true
    for any sub-schema that does not say otherwise (``capability.rs``:
    ``.and_then(as_bool).unwrap_or(true)``).

    That default is what made ``{"left": {"position": <current eef>, "dx": 0.9}}`` a
    schema-legal ``arx_x5_move_relative``: ``rule-hold-no-rotation`` measured
    ``position - eef`` = 0 m, clamped nothing, and the adapter then commanded a 0.90 m
    single-step translation while holding — straight through the 3 cm bound. The rule
    refuses that shape on its own now as well; this test pins the vocabulary half, so
    the hole cannot reopen by editing only one of the two.
    """
    for name, (_class, _risk, schema) in CAPABILITIES.items():
        for arm in ("left", "right"):
            sub = schema["properties"].get(arm)
            if sub is None:
                continue
            assert sub["additionalProperties"] is False, f"{name}.{arm}"
            # Absence, never null (contract §1.1): the union type keeps `check_type`
            # away, but `properties` still forces `as_object()`.
            assert sub["type"] == ["object", "null"], f"{name}.{arm}"

    abs_keys = set(CAPABILITIES["arx_x5_move_eef"][2]["properties"]["left"]["properties"])
    rel_keys = set(CAPABILITIES["arx_x5_move_relative"][2]["properties"]["left"]["properties"])
    assert abs_keys == {"position", "quaternion_wxyz", "gripper"}
    assert rel_keys == {"dx", "dy", "dz", "drot_rotvec", "dyaw_deg", "gripper"}
    # `gripper` is the only key the two share; every other key belongs to exactly one of
    # them, which is why a stray one is a contradiction rather than a harmless extra.
    assert abs_keys & rel_keys == {"gripper"}


def test_the_kernel_validator_rejects_a_mixed_arm_object():
    """A mirror of ``capability.rs``'s ``additionalProperties`` check, run on the real
    schema objects this module exports.

    Python cannot call the Rust validator, so this reproduces the one rule that matters
    here (``properties`` present + ``additionalProperties: False`` ⇒ unknown keys are
    refused) and applies it to the shipped schemas. The Rust side pins the same shape
    end to end in ``crates/oeh-admission/tests/robodojo_s1_e2e.rs``
    (``a_move_relative_arm_that_mixes_position_with_a_delta_is_refused_at_both_layers``),
    where the real validator answers ``act/refused{stage:"vocabulary"}``.
    """

    def refuses(schema: dict, value: dict) -> str | None:
        if schema.get("additionalProperties") is not False:
            return None
        known = set(schema.get("properties", {}))
        for key in value:
            if key not in known:
                return key
        return None

    rel_arm = CAPABILITIES["arx_x5_move_relative"][2]["properties"]["left"]
    abs_arm = CAPABILITIES["arx_x5_move_eef"][2]["properties"]["left"]

    assert refuses(rel_arm, {"position": [0.1, 0.2, 0.3], "dx": 0.9}) == "position"
    assert refuses(abs_arm, {"position": [0.1, 0.2, 0.3], "dx": 0.9}) == "dx"
    # Each on its own stays legal, so what is refused is the *combination*.
    assert refuses(rel_arm, {"dx": 0.01}) is None
    assert refuses(abs_arm, {"position": [0.1, 0.2, 0.3]}) is None


# -- 2: registration publishes the ledger ----------------------------------------------------


async def test_register_emits_the_seq_zero_ledger_event():
    _, _, _, client, plugin = await wired()
    try:
        await plugin.register(client)
        events = client.events(LEDGER_KIND)
        assert len(events) == 1
        event = events[0]
        assert event["salience"] == 90
        assert event["collapse_key"] == "arx_ledger"
        payload = event["payload"]
        assert payload["schema"] == LEDGER_SCHEMA
        assert payload["seq"] == 0
        assert payload["primitive"] is None
        assert payload["registration"] == 1
        assert set(payload) == LEDGER_KEYS
        json.dumps(payload, allow_nan=False)
    finally:
        await plugin.unregister()


async def test_a_reconnect_restarts_seq_and_bumps_registration():
    _, _, _, client, plugin = await wired()
    try:
        await plugin.register(client)
        await plugin.cap_wait({"steps": 1}, ctx_for(client, {}))
        assert client.events(LEDGER_KIND)[-1]["payload"]["seq"] == 1
        await plugin.register(client)
        payload = client.events(LEDGER_KIND)[-1]["payload"]
        # Contract §4.1: the distiller's ordering guard keys on
        # (episode_id, registration, seq), so a seq-0 event after a reconnect is
        # accepted rather than dropped as stale.
        assert payload["seq"] == 0
        assert payload["registration"] == 2
    finally:
        await plugin.unregister()


# -- 3: one ledger event per primitive --------------------------------------------------------


async def test_a_successful_primitive_emits_exactly_one_json_clean_ledger_event():
    backend, _, _, client, plugin = await wired(held_width={"left": 0.71})
    try:
        await plugin.register(client)
        before = len(client.events(LEDGER_KIND))
        result = await plugin.cap_move_relative(
            {"left": {"dz": 0.01}, "speed": 0.25}, ctx_for(client, {})
        )
        assert result["success"] is True
        events = client.events(LEDGER_KIND)
        assert len(events) == before + 1
        payload = events[-1]["payload"]
        assert payload["primitive"] == "arx_x5_move_relative"
        assert payload["seq"] == 1
        assert set(payload) == LEDGER_KEYS
        json.dumps(payload, allow_nan=False)
        for value in payload["gripper_cmd"].values():
            assert value is None or type(value) is float
        for value in payload["gripper_measured"].values():
            assert type(value) is float
        assert type(payload["native_step"]) is int
        assert payload["eef"]["left"]["position"] and all(
            type(v) is float for v in payload["eef"]["left"]["position"]
        )
        assert not isinstance(payload["native_step"], np.generic)
    finally:
        await plugin.unregister()


async def test_gripper_measured_is_not_the_commanded_state():
    backend, _, primitives, client, plugin = await wired(
        joints=np.concatenate(
            [np.zeros(6, np.float32), [0.0], np.zeros(6, np.float32), [1.0]]
        ).astype(np.float32),
        held_width={"left": 0.71},
    )
    try:
        await plugin.register(client)
        payload = client.events(LEDGER_KIND)[-1]["payload"]
        # `states[6]` is the command (0.0); the measurement is the object's width.
        assert payload["gripper_cmd"]["left"] == 0.0
        assert payload["gripper_measured"]["left"] == pytest.approx(0.71)
        assert payload["holding"]["left"] is True
        assert payload["holding"]["right"] is False
    finally:
        await plugin.unregister()


# -- 4: a raising body emits nothing -------------------------------------------------------------


async def test_a_raising_body_emits_no_ledger_event():
    _, _, _, client, plugin = await wired()
    try:
        await plugin.register(client)
        before = len(client.events(LEDGER_KIND))
        with pytest.raises(ValueError):
            await plugin.cap_move_relative({"left": [0.0, 0.0, 0.01]}, ctx_for(client, {}))
        # Contract §4.3: an emit from a `finally` reaches admission's observers
        # synchronously and can cancel the very execution still inside this body.
        assert len(client.events(LEDGER_KIND)) == before
    finally:
        await plugin.unregister()


async def test_a_non_dict_arm_spec_is_a_clear_value_error():
    # The kernel schema already refuses `{"left": null}` at the vocabulary stage
    # (contract §1.1: `properties` makes `is_object_schema` true, so `as_object()`
    # rejects null), so the body never has to handle it. It does have to say something
    # useful about a wrong-typed arm spec.
    _, _, primitives, client, plugin = await wired()
    try:
        with pytest.raises(ValueError, match="object of target fields"):
            await primitives.move_eef(left=[0.1, 0.2, 0.3])
        with pytest.raises(ValueError, match="object of target fields"):
            await primitives.move_relative(right="dz=0.01")
    finally:
        await plugin.unregister()


# -- 5: the lease is held for the whole body ---------------------------------------------------------


async def test_a_long_primitive_keeps_beating_its_lease():
    backend, _, _, client, plugin = await wired()
    try:
        await plugin.register(client)
        ctx = ctx_for(client, {})
        backend.release.clear()
        task = asyncio.create_task(plugin.cap_wait({"steps": 3}, ctx))
        await asyncio.wait_for(backend.step_started.wait(), 2)
        await until(
            lambda: sum(1 for m, _ in client.notifications if m == "capability/heartbeat") >= 2,
            what="two capability/heartbeat notifications",
        )
        backend.release.set()
        result = await asyncio.wait_for(task, 2)
        assert result["success"] is True
        # The lease task is cancelled and awaited inside the body's `finally`, so by the
        # time the body has returned nothing is left beating.
        assert not [
            live
            for live in asyncio.all_tasks()
            if live.get_name() == "oeh-arx-lease" and not live.done()
        ]
    finally:
        await plugin.unregister()


async def test_cap_finish_returns_pending_on_the_bound_after_heartbeating_throughout():
    """The plugin-level shape of the criterion, in one place.

    ``arx_x5_finish(success)`` holds in the background, keeps its OEH lease alive with
    ``ctx.heartbeat()`` while it waits, and — when ``finish_wait_s`` runs out — answers
    ``native_outcome: "pending"`` instead of killing the hold. The detached hold has no
    lease any more, which is correct: the execution that asked for this finish is over
    the moment the body returns, and the hold is now the runner's to join.
    """
    backend, executor, primitives, client, plugin = await wired()
    try:
        await plugin.register(client)
        primitives.finish_wait_s = 0.05
        backend.release.clear()
        before = len(client.events(LEDGER_KIND))

        result = await asyncio.wait_for(
            plugin.cap_finish({"status": "success", "summary": "held past the bound"}, ctx_for(client, {})),
            timeout=5.0,
        )
        assert result["native_outcome"] == "pending"
        assert result["success"] is False, "nothing is verified yet"
        assert executor.cancel_calls == 0, "the bound must not kill the hold"
        assert backend.finish_calls == [], "the episode must not be finalised behind the hold"
        assert sum(1 for m, _ in client.notifications if m == "capability/heartbeat") >= 1

        # Exactly one ledger event, emitted after the (pending) result was complete.
        assert len(client.events(LEDGER_KIND)) == before + 1
        payload = client.events(LEDGER_KIND)[-1]["payload"]
        assert payload["primitive"] == "arx_x5_finish"
        json.dumps(payload, allow_nan=False)

        # No lease task is left beating for a hold that no longer has a lease.
        assert not [
            live
            for live in asyncio.all_tasks()
            if live.get_name() == "oeh-arx-lease" and not live.done()
        ]

        # The hold really is still running, and joining it settles the verdict.
        hold = primitives._finish_hold_task
        assert hold is not None and not hold.done()
        backend.terminal_at_step = backend.step_id + 1
        backend.release.set()
        final = await asyncio.wait_for(primitives.join_finish_hold(), timeout=5.0)
        assert final is not None and final["native_outcome"] == "resolved"
        assert backend.finish_calls == ["terminal"]
    finally:
        backend.release.set()
        await primitives.close()
        await plugin.unregister()


async def test_the_body_sees_the_execution_cancellation_flag():
    backend, executor, primitives, client, plugin = await wired()
    try:
        await plugin.register(client)
        ctx = ctx_for(client, {})
        ctx.cancelled.set()
        result = await plugin.cap_move_relative({"left": {"dz": 0.05}}, ctx)
        assert result["stop_reason"] == "executor_halted"
        assert backend.steps == 0
        # ... and it is handed back afterwards, so a later body is not pre-cancelled.
        assert primitives.cancelled is None
    finally:
        await plugin.unregister()


# -- bodies route their parameters ----------------------------------------------------------------------


async def test_every_body_routes_its_parameters():
    backend, _, primitives, client, plugin = await wired(
        joints=np.concatenate(
            [np.zeros(6, np.float32), [0.0], np.zeros(6, np.float32), [0.0]]
        ).astype(np.float32)
    )
    try:
        await plugin.register(client)
        opened = await plugin.cap_set_gripper(
            {"arm": "left", "opening": 1.0, "steps": 2}, ctx_for(client, {})
        )
        assert opened["arm"] == "left"
        assert opened["executed_steps"] == 2
        waited = await plugin.cap_wait({"steps": 2}, ctx_for(client, {}))
        assert waited["executed_steps"] == 2
        home = await plugin.cap_return_to_start(
            {"arms": ["left"], "lift_m": 0.0, "max_steps": 20, "open_grippers": False},
            ctx_for(client, {}),
        )
        assert home["stop_reason"] == "completed"
        finished = await plugin.cap_finish(
            {"status": "failure", "summary": "done"}, ctx_for(client, {})
        )
        assert finished["_finish"] is True
        kinds = [e["payload"]["primitive"] for e in client.events(LEDGER_KIND)]
        assert kinds == [
            None,
            "arx_x5_set_gripper",
            "arx_x5_wait",
            "arx_x5_return_to_start",
            "arx_x5_finish",
        ]
        assert [e["payload"]["seq"] for e in client.events(LEDGER_KIND)] == [0, 1, 2, 3, 4]
    finally:
        await plugin.unregister()
