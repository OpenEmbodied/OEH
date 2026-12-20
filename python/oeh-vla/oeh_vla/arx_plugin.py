"""The ARX X5 motion/control capability surface: eight capabilities on one connection.

One :class:`Plugin` per :class:`Client` is an SDK hard limit (``plugin.py`` class
docstring: ``capability/execute`` is a single reverse-request handler per connection),
so this plugin carries only the motion and control capabilities. The four ``query``
capabilities live in a second plugin on a second connection.

Two deliberate deviations from design §3.1, both about which class a capability is
declared in, and both about serialisation rather than taste:

* ``arx_x5_reset`` is **motion**, not control. ``execution.rs`` takes the motion-slot /
  preemption gate only for ``CapabilityClass::Motion``; a ``control`` reset would swap
  the backend out from under a live servo with nothing to refuse it. The body also
  cancels the executor before it swaps anything.
* ``arx_x5_finish`` stays **control**. ``rules/fsm.rs`` denies only motion, so a control
  finish can still run when the FSM is not STANDING — which is the state a dead episode
  is in, and finalising it is the only way the run gets a native score.

Every body emits one ``obs/arx_x5_ledger`` event **after** its result dict is complete
and **outside** every ``finally``. Not in a ``finally``: an event appended from a
cancellation path reaches admission's observers synchronously and can cancel the very
execution still inside this body, so the brain would get ``Cancelled`` instead of the
terminal primitive's result — for the last primitive of essentially every episode.
"""

from __future__ import annotations

import asyncio
from typing import Any

from oeh_sdk import Client, ExecCtx, Plugin

from .arx_primitives import ArxPrimitives

LEDGER_KIND = "obs/arx_x5_ledger"
LEDGER_SCHEMA = "oeh.arx_x5.ledger.v1"
LEDGER_COLLAPSE_KEY = "arx_ledger"
LEDGER_SALIENCE = 90

#: Shared per-arm sub-schemas. ``"type": ["object", "null"]`` is an array, so the
#: kernel's ``check_type`` is skipped; ``properties`` still makes ``is_object_schema``
#: true, so ``as_object()`` rejects ``null``. Absence, never null.
#:
#: ``additionalProperties: False`` sits on the per-arm schemas as well as on the top
#: level, and it is load-bearing rather than tidiness. The two executors read disjoint
#: key sets — ``_absolute_target`` reads ``position``/``quaternion_wxyz`` and ignores
#: ``dx``/``dy``/``dz``; ``_relative_target`` reads the deltas and ignores ``position``
#: — so an arm object carrying a key belonging to the *other* capability is a request
#: whose meaning differs between the rule that measures it and the body that executes
#: it. Without this line the kernel's validator defaults ``additionalProperties`` to
#: true (``capability.rs``: ``.and_then(as_bool).unwrap_or(true)``) and a
#: ``move_relative`` arm carrying a stray ``position`` sailed past
#: ``rule-hold-no-rotation``'s 3 cm clamp with a 0.9 m ``dx`` still in it. With it the
#: same params are ``act/refused{stage:"vocabulary"}`` before admission runs at all.
#: ``rule-hold-no-rotation`` refuses the same shape independently, so neither layer is
#: the only guard.
_ARM_ABS: dict[str, Any] = {
    "type": ["object", "null"],
    "additionalProperties": False,
    "properties": {
        "position": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
        "quaternion_wxyz": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 4,
            "maxItems": 4,
        },
        "gripper": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

_ARM_REL: dict[str, Any] = {
    "type": ["object", "null"],
    "additionalProperties": False,
    "properties": {
        "dx": {"type": "number"},
        "dy": {"type": "number"},
        "dz": {"type": "number"},
        "drot_rotvec": {
            "type": "array",
            "items": {"type": "number"},
            "minItems": 3,
            "maxItems": 3,
        },
        "dyaw_deg": {"type": "number"},
        "gripper": {"type": "number", "minimum": 0, "maximum": 1},
    },
}

VLA_ACT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["observation_id", "subgoal", "execute_steps"],
    "properties": {
        "observation_id": {"type": "string", "minLength": 1},
        "subgoal": {"type": "string", "minLength": 1, "maxLength": 512},
        "execute_steps": {"type": "integer", "minimum": 1, "maximum": 50},
    },
}

MOVE_EEF_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "left": _ARM_ABS,
        "right": _ARM_ABS,
        "speed": {"type": "number", "minimum": 0.1, "maximum": 1.0},
        "max_steps": {"type": "integer", "minimum": 1, "maximum": 200},
        "tolerance_m": {"type": "number", "minimum": 0.001, "maximum": 0.2},
        "tolerance_rad": {"type": "number", "minimum": 0.005, "maximum": 1.0},
    },
}

MOVE_RELATIVE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "left": _ARM_REL,
        "right": _ARM_REL,
        "speed": {"type": "number", "minimum": 0.1, "maximum": 1.0},
        "max_steps": {"type": "integer", "minimum": 1, "maximum": 200},
        "tolerance_m": {"type": "number", "minimum": 0.001, "maximum": 0.2},
        "tolerance_rad": {"type": "number", "minimum": 0.005, "maximum": 1.0},
    },
}

SET_GRIPPER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["arm", "opening"],
    "properties": {
        "arm": {"type": "string", "enum": ["left", "right"]},
        "opening": {"type": "number", "minimum": 0, "maximum": 1},
        "steps": {"type": "integer", "minimum": 1, "maximum": 40},
    },
}

WAIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"steps": {"type": "integer", "minimum": 1, "maximum": 60}},
}

RETURN_TO_START_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "arms": {
            "type": "array",
            "items": {"type": "string", "enum": ["left", "right"]},
            "minItems": 1,
            "maxItems": 2,
        },
        "lift_m": {"type": "number", "minimum": 0, "maximum": 0.5},
        "max_steps": {"type": "integer", "minimum": 1, "maximum": 400},
        "open_grippers": {"type": "boolean"},
    },
}

RESET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["reason"],
    "properties": {"reason": {"type": "string", "minLength": 1, "maxLength": 512}},
}

FINISH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["status", "summary"],
    "properties": {
        "status": {"type": "string", "enum": ["success", "failure"]},
        "summary": {"type": "string", "minLength": 1, "maxLength": 4096},
    },
}

#: ``name -> (class, risk_level, schema)``. ``lease_ttl_s`` is 5.0 for all of them.
CAPABILITIES: dict[str, tuple[str, str, dict[str, Any]]] = {
    "arx_x5_vla_act": ("motion", "high", VLA_ACT_SCHEMA),
    "arx_x5_move_eef": ("motion", "high", MOVE_EEF_SCHEMA),
    "arx_x5_move_relative": ("motion", "high", MOVE_RELATIVE_SCHEMA),
    "arx_x5_set_gripper": ("motion", "medium", SET_GRIPPER_SCHEMA),
    "arx_x5_wait": ("motion", "low", WAIT_SCHEMA),
    "arx_x5_return_to_start": ("motion", "medium", RETURN_TO_START_SCHEMA),
    "arx_x5_reset": ("motion", "high", RESET_SCHEMA),
    "arx_x5_finish": ("control", "low", FINISH_SCHEMA),
}

LEASE_TTL_S = 5.0


class ArxMotionPlugin(Plugin):
    """Eight capabilities over one :class:`ArxPrimitives`, plus the ledger event."""

    def __init__(
        self,
        primitives: ArxPrimitives,
        *,
        name: str = "oeh-vla-arx-x5",
        heartbeat_interval_s: float = 0.25,
    ) -> None:
        if not 0 < heartbeat_interval_s < float("inf"):
            raise ValueError("heartbeat interval must be finite and positive")
        super().__init__(name=name, provide=["adapter.arx_x5.primitives"])
        self.primitives = primitives
        self.heartbeat_interval_s = float(heartbeat_interval_s)
        #: Bumped on every ``register()``; the distiller's ordering guard keys on it so
        #: a mid-episode reconnect (``seq`` back to 0) recovers instead of freezing.
        self.registration = 0
        self.ledger_seq = 0
        bodies = {
            "arx_x5_vla_act": self.cap_vla_act,
            "arx_x5_move_eef": self.cap_move_eef,
            "arx_x5_move_relative": self.cap_move_relative,
            "arx_x5_set_gripper": self.cap_set_gripper,
            "arx_x5_wait": self.cap_wait,
            "arx_x5_return_to_start": self.cap_return_to_start,
            "arx_x5_reset": self.cap_reset,
            "arx_x5_finish": self.cap_finish,
        }
        for cap_name, (class_, risk, schema) in CAPABILITIES.items():
            self.capability(cap_name, class_, risk, schema, lease_ttl_s=LEASE_TTL_S)(
                bodies[cap_name]
            )

    # -- lease and event plumbing --------------------------------------------------------

    async def _hold_lease(self, ctx: ExecCtx) -> None:
        while True:
            ctx.heartbeat()
            await asyncio.sleep(self.heartbeat_interval_s)

    def _ledger_payload(
        self,
        primitive: str | None,
        outcome: str | None,
        stop_reason: str | None,
        executed_steps: int,
    ) -> dict[str, Any]:
        payload = self.primitives.ledger_payload(
            primitive=primitive,
            outcome=outcome,
            stop_reason=stop_reason,
            executed_steps=executed_steps,
        )
        return {
            "schema": LEDGER_SCHEMA,
            "seq": int(self.ledger_seq),
            "registration": int(self.registration),
            **payload,
        }

    async def _emit_ledger(
        self, primitive: str | None, result: dict[str, Any] | None = None
    ) -> None:
        """Append one ledger event. Never from inside a ``finally`` (see module doc)."""
        outcome = None
        stop_reason = None
        executed = 0
        if result is not None:
            outcome = "ok" if result.get("success") else "stopped"
            stop_reason = result.get("stop_reason")
            if stop_reason is None:
                stop_reason = result.get("status")
            executed = int(result.get("executed_steps", 0) or 0)
        payload = self._ledger_payload(primitive, outcome, stop_reason, executed)
        self.ledger_seq += 1
        client = self._client
        if client is None:
            return
        await client.call(
            "event/emit",
            {
                "kind": LEDGER_KIND,
                "payload": payload,
                "salience": LEDGER_SALIENCE,
                "collapse_key": LEDGER_COLLAPSE_KEY,
            },
        )

    async def _with_lease(
        self, name: str, ctx: ExecCtx, coro_factory: Any
    ) -> dict[str, Any]:
        """Run one capability body under a held lease, then publish the ledger.

        NOT named ``_run``: :class:`oeh_sdk.Plugin` has a private ``_run(decl, call,
        ctx)`` of its own that ``_on_execute`` calls for every execution, and a
        subclass method of that name silently takes its place. The bodies would then
        be handed ``(CapabilityDecl, CapabilityExecute, ExecCtx)``, the lease task
        would raise ``AttributeError`` on the second argument, no heartbeat would ever
        go out, and every single primitive would come back to the brain as
        ``cancelled{reason: 'lease expired'}`` about five seconds later. Nothing in
        the offline tests sees this, because they call the bodies directly; it takes a
        real kernel dispatching ``capability/execute`` to surface it.
        """
        lease = asyncio.create_task(self._hold_lease(ctx), name="oeh-arx-lease")
        previous_cancelled = self.primitives.cancelled
        previous_heartbeat = self.primitives.heartbeat
        self.primitives.cancelled = ctx.cancelled
        self.primitives.heartbeat = ctx.heartbeat
        try:
            result = await coro_factory()
        finally:
            self.primitives.cancelled = previous_cancelled
            self.primitives.heartbeat = previous_heartbeat
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)
        # Outside every `finally`, after the result is complete: a raising body emits
        # nothing, which is what keeps the cancel race of contract §4.3 closed.
        await self._emit_ledger(name, result)
        return result

    # -- capability bodies ----------------------------------------------------------------

    async def cap_vla_act(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_vla_act",
            ctx,
            lambda: self.primitives.vla_act(
                observation_id=params["observation_id"],
                subgoal=params["subgoal"],
                execute_steps=params["execute_steps"],
            ),
        )

    async def cap_move_eef(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_move_eef",
            ctx,
            lambda: self.primitives.move_eef(
                left=params.get("left"),
                right=params.get("right"),
                speed=params.get("speed", 1.0),
                max_steps=params.get("max_steps", 40),
                tolerance_m=params.get("tolerance_m", 0.006),
                tolerance_rad=params.get("tolerance_rad", 0.06),
            ),
        )

    async def cap_move_relative(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_move_relative",
            ctx,
            lambda: self.primitives.move_relative(
                left=params.get("left"),
                right=params.get("right"),
                speed=params.get("speed", 1.0),
                max_steps=params.get("max_steps", 30),
                tolerance_m=params.get("tolerance_m", 0.006),
                tolerance_rad=params.get("tolerance_rad", 0.06),
            ),
        )

    async def cap_set_gripper(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_set_gripper",
            ctx,
            lambda: self.primitives.set_gripper(
                arm=params["arm"],
                opening=params["opening"],
                steps=params.get("steps", 8),
            ),
        )

    async def cap_wait(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_wait", ctx, lambda: self.primitives.wait(steps=params.get("steps", 10))
        )

    async def cap_return_to_start(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_return_to_start",
            ctx,
            lambda: self.primitives.return_to_start(
                arms=params.get("arms"),
                lift_m=params.get("lift_m", 0.05),
                max_steps=params.get("max_steps", 150),
                open_grippers=params.get("open_grippers", True),
            ),
        )

    async def cap_reset(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        return await self._with_lease(
            "arx_x5_reset", ctx, lambda: self.primitives.reset(reason=params["reason"])
        )

    async def cap_finish(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        # `hold` is derived, never a parameter: (success) or (not exploration).
        return await self._with_lease(
            "arx_x5_finish",
            ctx,
            lambda: self.primitives.finish(
                status=params["status"], summary=params["summary"]
            ),
        )

    # -- lifecycle --------------------------------------------------------------------------

    async def register(self, client: Client, timeout: float | None = None):
        """Register, then publish the ledger immediately as ``seq 0``.

        The kernel boots with the FSM in BOOT and no ``distill-fsm`` on this route, so
        this first event is what drives ``BOOT -> STANDING`` and what populates the
        registers every motion rule reads. Nothing may propose before it lands.
        """
        result = await super().register(client, timeout)
        self.registration += 1
        self.ledger_seq = 0
        await self._emit_ledger(None, None)
        return result
