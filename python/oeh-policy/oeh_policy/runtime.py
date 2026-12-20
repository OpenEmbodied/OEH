"""One episode, one OEH kernel, one decision at a time, one native command owner."""
from __future__ import annotations

import asyncio
import base64
import copy
import io
import json
import os
from pathlib import Path
import signal
import tempfile
import time
import uuid

from PIL import Image
from oeh_sdk import Brain, Client, Plugin

from . import brain_preflight
from .actions import Method, intent_schema, validate_action
from .escalation import Escalation
from .contracts import (CAMERAS, CAPABILITY, digest, encoded, file_digest,
                        observation_digest, plain, project_observation, project_state, validate_config)
from .gateway import ExecutionGate
from .review import ARMS, ReviewMethod, executed_record
from .review_guard import ReviewGuard
from .takeover import Takeover
from .teacher import WINDOW_CLOSED
from .teacher_bridge import FROM_LANE


def _unbounded_teacher_turn(cfg):
    """Explicit validated Python Codex mode; omitted timeouts retain finite defaults."""
    teacher = cfg.get("review", {}).get("teacher", {})
    return (teacher.get("api") == "codex_app_server"
            and teacher.get("channel", "python") == "python"
            and "request_timeout_s" in teacher and teacher["request_timeout_s"] is None)



RETRY_HOLDS_DAMAGE = 3  # hold rows during teacher retry phases that mark an episode as Codex-damaged


class SharedInferencePending(RuntimeError):
    """A shared OpenWAM session is being recovered: this call answers with a hold row and the next decision resends
    the observation (oeh_policy.openwam_protocol.RemoteModel.recover_session)."""


def serving_timing(backend) -> dict:
    """{"openwam_serving": {calls, generates, queue_ms, gpu_ms}} for a backend whose OpenWAM is a shared service's
    session (its time waiting behind other sessions is not this model call's own); {} for an in-process OpenWAM."""
    take = getattr(backend, "take_serving_timing", None)
    timing = take() if callable(take) else None
    return {"openwam_serving": timing} if timing is not None else {}

class FastRefused(RuntimeError):
    """OEH refused a fast chunk. In hybrid mode this escalates instead of ending the episode."""


class SlowFailed(RuntimeError):
    """A hybrid slow decision ended before anything reached the gate; the fast path takes the same observation."""

    def __init__(self, reason, *, no_action=False, **detail):
        super().__init__(reason)
        self.kind = "slow_decision_no_action" if no_action else "slow_decision_failed"
        self.evidence = {"reason": reason, **detail}


FAST_TICK = "obs/fast_tick"
# RoboTwin runs this runtime inside its simulator process, where native calls (the first render, planner setup) can
# hold the GIL for seconds and the runtime's loop thread then sends nothing. The kernel disposes a plugin 3 x
# heartbeat_ms after its last beat (oeh-rpc conn.rs; the plugin's requested period is honoured) and cancels an
# execution lease_ttl_s after its last lease beat, so both tolerate a 30 s stall: on the pod (2026-09-25) a 7 s
# first-frame stall disposed the 1 s-heartbeat plugin before the first decision. They bound only how long a dead
# plugin goes unnoticed; admission is unchanged. The same values serve every benchmark.
PLUGIN_HEARTBEAT_MS = 10_000
LEASE_TTL_S = 30.0
EXECUTE_ACCEPT_MS = 30_000
MAX_EVENT_BYTES = 8 * 1024 * 1024


class RoboDojoContract:
    """Default native contract. Other benchmarks supply these exact boundaries."""

    action_contract = "XPolicyLab OpenWAM native EE, env-relative world, wxyz"
    ledger_kind = "obs/arx_x5_ledger"
    benchmark = "robodojo"
    robot_id = "arx_x5"
    persona_path = Path(__file__).with_name("method.txt")

    def validate_config(self, value):
        return validate_config(value)

    def make_method(self, cfg, backend=None):
        return ReviewMethod(cfg) if cfg.get("mode") in {"review", "review-stmem", "planner"} else Method(cfg)

    def intent_schema(self, max_steps):
        return intent_schema(max_steps)

    def project_observation(self, obs):
        return project_observation(obs)

    def project_state(self, state):
        return project_state(state)

    def validate_action(self, action, limits):
        return validate_action(action, limits)

    def motion_features(self, state, action):
        """Arm positions observed after a step and the grippers it commanded, binarized at 0.5
        (previous_command semantics: 1 open, 0 closed), so only open/closed crossings count as reversals."""
        return ([state[arm + "_ee_pose"][:3] for arm in ("left", "right")],
                [float(float(action[arm + "_ee_joint_state"][0]) > 0.5) for arm in ("left", "right")])

    def camera_payload(self, runtime):
        return runtime._robodojo_camera_payload()

    # The review port (review mode; docs/benchmark-adapters/README.md): where the candidate and the teacher's views come
    # from. A benchmark's contract implements these with make_method's review.ReviewMethod (its action space).
    review_cameras = CAMERAS  # the views every review packet carries, in order

    def review_chunk(self, backend):
        """The review candidate: one fresh OpenWAM chunk of native rows on the current observation."""
        return backend.get_action()

    def review_views(self, observation):
        """The camera views the teacher sees, exactly ``review_cameras`` in order: name -> HxWx3 uint8 RGB."""
        return {name: observation["vision"][name]["color"] for name in self.review_cameras}

    def model_observation(self, runtime, projected):
        """What the VLA backend receives for a new native observation."""
        return projected

    def subgoal_observation(self, runtime, subgoal):
        """The backend input for a slow VLA decision: this decision's prefix only."""
        obs = copy.deepcopy(runtime.observation)
        obs["instruction"] = subgoal
        obs.pop("task_instruction", None)
        return obs

    def escalated(self, runtime):
        """Hook run once the slow brain's escalation payload has been built."""

    def ledger_payload(self, runtime, projected):
        return {"episode_id": runtime.episode_id, "seq": runtime.gate.step, "registration": 1,
                "gripper_cmd": runtime.method.gripper_commands,
                "eef": {arm: {"position": plain(projected["state"][arm + "_ee_pose"][:3]),
                               "quaternion_wxyz": plain(projected["state"][arm + "_ee_pose"][3:])}
                        for arm in ("left", "right")}}


class MotionPlugin(Plugin):
    def __init__(self, runtime):
        super().__init__(name="oeh-policy-motion", provide=["adapter.oeh-policy"], heartbeat_ms=PLUGIN_HEARTBEAT_MS)
        self.runtime = runtime
        if runtime.cfg["mode"] in {"review", "review-stmem", "planner"}:
            schema = runtime.method.review_schema()
        else:
            schema = runtime.contract.intent_schema(runtime.cfg["max_chunk_steps"])
        self.capability(CAPABILITY, "motion", "high", schema, lease_ttl_s=LEASE_TTL_S)(self.act)

    async def act(self, params, ctx):
        runtime = self.runtime
        if getattr(runtime, "closed", False):
            raise RuntimeError("intent cancelled: runtime is closing")
        if runtime.cfg["mode"] in {"review", "review-stmem", "planner"}:
            return await self._act_review(params, ctx)
        hybrid = runtime.cfg["mode"] == "hybrid"
        if hybrid and (runtime.consumed or params.get("observation_id") != runtime.observation_id):
            # A late intent from a slow turn whose decision already went to the fast path: refused without
            # touching the current decision or the gate.
            runtime.emit("stale_intent_refused", {"trace_id": ctx.trace_id, "exec_id": ctx.exec_id,
                                                  "active": runtime.active})
            raise ValueError("intent has a stale or consumed observation")
        task = asyncio.current_task()
        runtime.executing = task
        ready = runtime.ready  # this decision's result; a later decision has its own
        slow = runtime.active == "slow"
        offered = False
        async def heartbeat():
            while True:
                ctx.heartbeat()
                await asyncio.sleep(.2)
        lease = asyncio.create_task(heartbeat())
        try:
            runtime.method.check_intent(params)
            if runtime.consumed or params["observation_id"] != runtime.observation_id:
                raise ValueError("intent has a stale or consumed observation")
            runtime.consumed = True
            if ctx.cancelled.is_set() or runtime.gate.stopped:
                raise RuntimeError("intent cancelled")
            runtime.emit("policy_intent", {"params": params, "trace_id": ctx.trace_id,
                                           "exec_id": ctx.exec_id, "brain": "slow" if slow else "fast"})
            if params["mode"] == "vla":
                if slow:
                    obs = runtime.contract.subgoal_observation(runtime, params["subgoal"])
                    await asyncio.to_thread(runtime.backend.update_obs, obs)
                    runtime.backend_input_sha256 = observation_digest(obs)
                start = time.monotonic_ns()
                request_id = "vla:" + ctx.exec_id
                runtime.emit("model_call", {"model_id": runtime.cfg["model_id"],
                             "method": "vla_inference", "request_id": request_id,
                             "input_sha256": runtime.backend_input_sha256})
                try:
                    rows = await asyncio.to_thread(runtime.backend.get_action)
                except BaseException as exc:
                    runtime.emit("model_failure", {"request_id": request_id, "error": type(exc).__name__})
                    raise
                finally:
                    runtime.emit("model_timing", {"request_id": request_id,
                                 "duration_ms": (time.monotonic_ns() - start) / 1e6,
                                 **serving_timing(runtime.backend)})
                if not isinstance(rows, list) or not rows or len(rows) > runtime.cfg["max_chunk_steps"]:
                    raise ValueError("model chunk violates frozen horizon")
                try:
                    rows = [runtime.contract.validate_action(row, runtime.cfg["action_limits"]) for row in rows]
                except ValueError as exc:
                    if hybrid and not slow:
                        runtime.emit("fast_chunk_rejected", {"reason": str(exc), "request_id": request_id})
                        raise FastRefused(str(exc)) from None
                    raise
                runtime.emit("vla_full_proposal", {"actions": rows, "sha256": digest(rows)})
                if slow:
                    rows = rows[:params["execute_steps"]]
            else:
                if not slow:
                    raise ValueError("fast condition cannot select analytic primitives")
                rows = runtime.method.primitives(params, runtime.observation["state"])
            if (ctx.cancelled.is_set() or self.disposed.is_set() or getattr(runtime, "closed", False)
                    or time.monotonic() >= runtime.decision_deadline
                    or params["observation_id"] != runtime.observation_id):
                raise RuntimeError("intent expired during generation")
            # The decision deadline ends when the intent is accepted: slow rows run to the episode deadline
            # and native step limit, however long the model took (reviewer m3).
            done = runtime.gate.offer(rows, ctx, runtime.gate.deadline if slow else runtime.decision_deadline)
            offered = True
            ready.set_result(copy.deepcopy(list(rows)))
            result = await done  # lease is held until the native acknowledgements
            if slow:
                if params["phase"] != runtime.method.phase:
                    runtime.emit("phase_transition", {"from": runtime.method.phase, "to": params["phase"],
                                                      "native_step": runtime.gate.step})
                runtime.method.phase = params["phase"]
                runtime.method.target = params["target"]
            runtime.previous_receipt = result
            return result  # only executed count, never native outcome or score
        except FastRefused as exc:
            # Nothing was offered to the native gate; the episode continues via escalation.
            if ready and not ready.done():
                ready.set_exception(FastRefused(str(exc)))
            raise
        except BaseException as exc:
            if hybrid and slow and not offered:
                # Nothing reached the gate: only this slow decision failed; the fast path takes over.
                if isinstance(exc, ValueError):
                    runtime.emit("slow_intent_refused", {"source": "oeh_method", "reason": str(exc),
                                                         "trace_id": ctx.trace_id})
                if ready and not ready.done():
                    ready.set_exception(SlowFailed(f"intent refused: {exc}" if isinstance(exc, ValueError)
                                                   else f"intent failed: {type(exc).__name__}: {exc}"))
                raise
            runtime.gate.stop(type(exc).__name__)
            if ready and not ready.done():
                ready.set_exception(RuntimeError(type(exc).__name__))
            raise
        finally:
            runtime.executing = None
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)

    async def _act_review(self, params, ctx):
        """Review mode: build the rows of one admitted decision and hand them to the gate.

        A teacher intent is taken only while the runtime is waiting for one (the window) and only for the current
        candidate; a harness intent (hold or fallback, proposed by the fast brain) is the one the runtime asked
        for. Everything is decided under the review lock, so a teacher decision and a hold never both reach the
        gate for one call of the official loop.
        """
        runtime = self.runtime
        state = runtime.review
        harness = runtime.fast_request is not None and digest(params) == digest(runtime.fast_request)
        runtime.executing = asyncio.current_task()
        offered = False
        receipt_known = False
        async def heartbeat():
            while True:
                ctx.heartbeat()
                await asyncio.sleep(.2)
        lease = asyncio.create_task(heartbeat())
        try:
            runtime.method.check_intent(params)
            async with state.lock:
                packet = state.packet
                if (packet is None or params["candidate_id"] != state.candidate_id
                        or params["observation_id"] != state.observation_id):
                    raise ValueError("stale candidate: the decision does not match the current proposal")
                if harness:
                    ready = runtime.ready
                elif not state.window.is_set() or state.ready is None or state.ready.done():
                    raise ValueError(f"{WINDOW_CLOSED}: the harness is holding the robot for this call; "
                                     "the same decision is proposed at the next call")
                else:
                    ready = state.ready
                if getattr(runtime, 'cfg', {}).get('mode') == 'planner' and params['mode'] in ('student', 'edit'):
                    from .planner import check_candidate
                    if harness:
                        raise ValueError('planner WAM motion requires an explicit LLM decision')
                    check_candidate(runtime, params['candidate_id'], getattr(runtime, 'task_action_binding', None))
                if ctx.cancelled.is_set() or runtime.gate.stopped or getattr(runtime, "closed", False):
                    raise RuntimeError("intent cancelled")
                if params["mode"] != "hold" and getattr(runtime, "context_recovery_pending", False):
                    raise ValueError("memory context recovery required before motion")
                if params["mode"] != "hold" and getattr(runtime, "task_tree", None) is not None:
                    # Recheck at the actual admission boundary, including delayed proposals.
                    if harness:
                        raise ValueError("automatic task-tree motion has no main-LLM leaf binding")
                    runtime.task_tree.check_binding(getattr(runtime, "task_action_binding", None))
                replayed = None
                if params['mode'] == 'code':
                    if harness:
                        raise ValueError('code motion requires an explicit primary decision')
                    from .planner_code import admit_rows
                    rows = admit_rows(runtime, params, getattr(runtime, 'task_action_binding', None))
                    runtime.method.clip = None  # code rejects out-of-workspace starts; no inherited clip event
                elif params['mode'] == 'observe':
                    if harness:
                        raise ValueError('observation motion requires an explicit LLM decision')
                    from .active_view import admit_rows
                    rows = admit_rows(runtime, params, getattr(runtime, 'task_action_binding', None))
                elif harness and runtime.replay is not None and runtime.replay.current is not None \
                        and runtime.replay.current[0] == packet["request_id"]:
                    # The recorded rows of one original decision, unchanged (oeh_policy.review_replay).
                    replayed = runtime.replay.current[1]
                    runtime.replay.current = None
                    rows = copy.deepcopy(replayed["rows"])
                    runtime.method.clip = None
                else:
                    rows = runtime.method.rows(params, state.candidate, runtime.observation["state"])
                record = runtime.method.executed_rows(rows, runtime.observation["state"])
                if getattr(runtime, 'cfg', {}).get('mode') == 'planner' and not harness:
                    runtime.planner_eef_budget = runtime.method.eef_command_budget(params, runtime.observation['state'])
                    if runtime.planner_eef_budget is not None:
                        runtime.planner_eef_budget.update(source_decision=packet['decision'],
                                                         source_native_step=runtime.gate.step)
                        runtime.emit('planner_eef_command_budget', runtime.planner_eef_budget)
                clip = getattr(runtime.method, "clip", None)
                if clip:
                    kind = "hold_clipped" if clip["mode"] == "hold" else "start_clipped"
                    runtime.emit("review_harness_action", {"kind": kind, "mode": clip["mode"],
                                                           "request_id": packet["request_id"],
                                                           "reason": "measured pose outside the workspace bounds",
                                                           "arms": clip["arms"], "native_step": runtime.gate.step})
                runtime.emit("policy_intent", {"params": params, "trace_id": ctx.trace_id, "exec_id": ctx.exec_id,
                                               "brain": "replay" if replayed else "fast" if harness else "teacher",
                                               "request_id": packet["request_id"]})
                done = runtime.gate.offer(rows, ctx, runtime.gate.deadline)
                offered = True
                if getattr(runtime, 'cfg', {}).get('active_view') is not None:
                    from .active_view import offered as view_offered
                    view_offered(runtime, params, rows)
                if not harness and packet.get("finish_budget"):
                    budget = packet["finish_budget"]
                    slack = budget.get("budget_slack")
                    runtime.emit("finish_budget_decision", {
                        "request_id": packet["request_id"], "decision": packet.get("decision"),
                        "mode": params["mode"], "requested_steps": len(rows),
                        "finish_reserve_steps": budget.get("finish_reserve_steps"), "budget_slack": slack,
                        "selected_home": params["mode"] == "home",
                        "non_home_rows_exceed_slack": (len(rows) > slack if slack is not None
                            and params["mode"] != "home" else None),
                        "stage": "admitted; execution and model reasoning not inferred"})
                memory = getattr(runtime, "memory", None)
                if memory is not None:
                    runtime._record_action_memory("admitted", request_id=packet["request_id"],
                        candidate_id=state.candidate_id,
                        exec_id=ctx.exec_id, params=params, proposed_rows=record)
                if not harness:
                    state.window.clear()
                source = "teacher" if not harness else "auto" if packet.get("auto") else "harness"
                if replayed:
                    # Recorded as the original decision was: its source, its intent and its assessment.
                    source, params = replayed["source"], copy.deepcopy(replayed["intent"])
                    if replayed["kind"] == "decision":
                        state.assessments[packet["request_id"]] = {"assessment": replayed.get("assessment"),
                                                                   "trigger": replayed.get("trigger")}
                if params["mode"] != "hold" or getattr(runtime, 'cfg', {}).get('mode') == 'planner' and not harness:
                    # The decision is consumed: the next call of the official loop gets a fresh proposal.
                    state.finished[packet["request_id"]] = {"teacher": "executed", "harness": "fallback",
                                                            "auto": "auto"}[source]
                    state.packet = None
                ready.set_result(copy.deepcopy(list(rows)))
            result = await done  # lease is held until the native acknowledgements
            receipt_known = True
            from .endpoint_feedback import capture_receipt
            capture_receipt(runtime, list(rows), result, exec_id=ctx.exec_id,
                            mode=params['mode'], source=source)
            if params['mode'] == 'observe':
                from .active_view import receipt as view_receipt
                view_receipt(runtime, params, result)
            memory = getattr(runtime, "memory", None)
            if memory is not None:
                runtime._record_action_memory("receipt", request_id=packet["request_id"],
                    candidate_id=params["candidate_id"],
                    exec_id=ctx.exec_id, source=source, receipt=result,
                    mode=params["mode"], acknowledged_rows=record[:result["executed_steps"]])
            state.record(params, record, result["executed_steps"], source, packet)
            if runtime.takeover is not None and source == "teacher" and params["mode"] != "hold":
                # A full chunk: every row of this candidate OpenWAM may run in one decision.
                full = min(len(state.candidate or ()), runtime.method.limits["student_max_steps"])
                why = runtime.takeover.teacher_executed(runtime.gate.step, state.previous, full)
                if why is not None:
                    runtime.emit("teacher_handback", {"request_id": packet["request_id"], "why": why,
                                                      "native_step": runtime.gate.step,
                                                      "teacher_decisions": runtime.takeover.decisions})
            runtime.previous_receipt = result
            return result  # only executed count, never native outcome or score
        except BaseException:
            if offered:
                runtime.gate.stop("review_execution_failed")
                memory = getattr(runtime, "memory", None)
                if memory is not None:
                    runtime._record_action_memory("interrupted", request_id=packet["request_id"],
                        exec_id=ctx.exec_id,
                        reason="review_execution_failed", actual_receipt_known=receipt_known)
            raise
        finally:
            runtime.executing = None
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)


def _report_refusal(reason, provider_error):
    """The evaluator's policy-fatal report with the provider's own answer (status, type, code; never its message):
    the evaluator, not this runtime, decides whether that answer is a provider refusal (infrastructure)."""
    try:
        from oeh_eval.runtime_config import report_policy_fatal
        report_policy_fatal(reason[:800], provider_error=provider_error)
    except Exception:  # noqa: BLE001 - the runtime error the caller raises carries the reason as well
        pass


class ReviewState:
    """One review episode's decision bookkeeping. Touched only on the runtime's event loop."""

    COUNTERS = ("student", "edit", "eef", "home", "hold", "fallback")

    def __init__(self, auto=False, arms=ARMS, describe=None):
        self.arms = arms  # the review method's, for the previous-result records
        # How an executed decision reads in the next packet: the review method's ``describe_executed``, by default
        # review.executed_record for these arms.
        self.describe = describe
        self.decision = 0  # index of the next packet
        self.packet = self.images = None
        self.candidate = self.candidate_id = self.observation_id = None
        self.started = None
        self.window = asyncio.Event()  # set while a call of the official loop waits for a teacher decision
        self.lock = asyncio.Lock()
        self.ready = None  # rows for the waiting call
        self.finished = {}  # request_id -> executed | fallback | abandoned
        self.failed = {}  # request_id -> why the teacher gave up on it
        self.assessments = {}
        self.previous = None  # what the last decision executed, for the next packet
        self.holds = 0  # hold rows since the current packet
        self.counters = {f"{key}_steps": 0 for key in self.COUNTERS}
        self.counters["decisions"] = 0
        # OEH hybrid v4 (on_stall): OpenWAM's chunks that ran without the teacher, and those since its last packet.
        self.auto = {"chunks": 0, "steps": 0} if auto else None
        if auto:
            self.counters["auto_steps"] = 0
        self.waiting = set()  # request ids whose validated teacher decision waits for the window
        self.fatal = None  # the provider refused the key, model or quota: the attempt stops
        self.fatal_error = None  # that refusal as the provider answered it (status, type, code)
        self.shutdown = False
        # Shared OpenWAM transport failures (plan B, 2026-11-03): recovery cycles started, and the one running.
        self.transport_retries = 0
        self.recovery = None
        # Hold rows while the teacher decides, by phase (2026-11-03): during a call's first attempt (a slow call, not
        # damage) and during its retry phase (an attempt failed: a 429, a timeout, a model at capacity).
        self.holds_first_attempt = 0
        self.holds_retry_phase = 0
        self.holds_shared_recovery = 0

    def closed(self, request_id) -> bool:
        return (self.shutdown or request_id is None or request_id in self.finished or self.packet is None
                or self.packet["request_id"] != request_id)

    def give_up(self, request_id, reason):
        if request_id is not None and request_id not in self.finished:
            self.failed[request_id] = reason

    async def wait_window(self, request_id):
        while not self.closed(request_id) and not self.window.is_set():
            try:
                await asyncio.wait_for(self.window.wait(), 1.0)
            except asyncio.TimeoutError:
                continue

    def record(self, params, rows, executed, source, packet):
        mode = params["mode"]
        if mode == "hold" and source != 'teacher':
            self.holds += 1
            self.counters["hold_steps"] += executed
            return
        if source == "auto":
            # OpenWAM alone (on_stall): not a decision of the teacher's, and nothing for it to assess.
            self.counters["auto_steps"] += executed
            self.auto["chunks"] += 1
            self.auto["steps"] += executed
            self.previous = self._described(None, params, rows, executed, source, None, None)
            self.previous["holds_before_execution"] = self.holds
            self.holds = 0
            return
        counter = "fallback_steps" if source == "harness" else f"{mode}_steps"
        self.counters[counter] = self.counters.get(counter, 0) + executed
        self.counters["decisions"] += 1
        # Only an executed teacher decision carries the teacher's assessment; a fallback carries none.
        info = self.assessments.pop(packet["request_id"], {})
        if source != "teacher":
            info = {}
        self.previous = self._described(packet["decision"], params, rows, executed, source, info.get("trigger"),
                                        info.get("assessment"))
        self.previous["holds_before_execution"] = self.holds
        self.holds = 0

    def _described(self, decision_index, params, rows, executed, source, trigger, assessment):
        if self.describe is not None:
            return self.describe(decision_index, params, rows, executed, source, trigger, assessment)
        return executed_record(decision_index, params, rows, executed, source, trigger, assessment, self.arms)


class FastBrain(Brain):
    """Deterministic harness dispatcher. No model, planner, or changed VLA instruction."""
    def __init__(self, runtime):
        super().__init__("fast")
        self.runtime = runtime

    async def on_turn(self, ctx):
        r = self.runtime
        if r.cfg["mode"] in {"review", "review-stmem", "planner"}:
            # The harness's own review-mode actions: one hold row while the teacher decides, or the teacher-less
            # fallback (the student's chunk), exactly as the runtime requested them.
            try:
                params = copy.deepcopy(r.fast_request)
                if params is not None:
                    outcome = await ctx.propose(CAPABILITY, params, timeout=r.decision_budget)
                    if outcome.get("outcome") != "executed" and r.ready and not r.ready.done():
                        r.ready.set_exception(RuntimeError("OEH refused or failed the harness action"))
                await ctx.done()
            except Exception:
                if r.ready and not r.ready.done():
                    r.ready.set_exception(RuntimeError("harness dispatch failed"))
                raise
            return
        try:
            # Phase and target are carried unchanged: the fast path never advances them.
            outcome = await ctx.propose(CAPABILITY, {
                "observation_id": r.observation_id, "mode": "vla", "phase": r.method.phase,
                "target": r.method.target if r.cfg["mode"] == "hybrid" else "full task",
                "execute_steps": r.cfg["max_chunk_steps"],
                "subgoal": r.observation.get("instruction", r.observation.get("task_instruction")),
            }, timeout=r.decision_budget)
            if outcome.get("outcome") != "executed" and r.ready and not r.ready.done():
                r.ready.set_exception(FastRefused("OEH refused or failed the fast action")
                                      if r.cfg["mode"] == "hybrid" else
                                      RuntimeError("OEH refused or failed the fast action"))
            await ctx.done()
        except Exception:
            if r.ready and not r.ready.done():
                r.ready.set_exception(RuntimeError("fast dispatch failed"))
            raise


class Runtime:
    def __init__(self, config, backend, *, attempt_id=None, contract=None, teacher_model=None, teacher_start=None):
        self.teacher_model_client = teacher_model  # review mode: a stand-in model client (tests); None = the API
        self.teacher_start = teacher_start  # review mode: a Codex app-server started with the policy server
        self.contract = contract if contract is not None else RoboDojoContract()
        self.cfg = self.contract.validate_config(config)
        from .configuration import StmemConfiguration
        self.stmem_configuration = StmemConfiguration(self.cfg.get("stmem", {}))
        self.backend = backend
        self.planner_observation_sequence = 0
        self.output = Path(self.cfg["output"]).resolve()
        if attempt_id:
            self.output = self.output / attempt_id / self.cfg["mode"]
        self.output.mkdir(parents=True, exist_ok=False)
        self.episode_id = uuid.uuid4().hex
        self.llm_budget=None
        if self.cfg.get("review",{}).get("llm_token_budget"):
            from .llm_budget import EpisodeLLMBudget
            self.llm_budget=EpisodeLLMBudget(self.output/"llm-token-budget.json",self.cfg["review"]["llm_token_budget"])
        self.spatial_observation_sequence=0
        self.latest_spatial_context=None
        self.events = []
        self.kernel_events = []
        self.drain_cursor = 0
        self.started = time.monotonic()
        self.gate = ExecutionGate(self.emit, native_step_limit=self.cfg["native_step_limit"],
                                  deadline=None if self.cfg["wall_seconds"] is None else self.started + self.cfg["wall_seconds"])
        self.method = self.contract.make_method(self.cfg, backend)
        self.memory = None
        if self.cfg["mode"] in {"review-stmem", "planner"}:
            from .memory.episode_memory import EpisodeMemory
            self.memory = EpisodeMemory(self.output / "memory")
        self.stmem = None
        if self.cfg["mode"] in {"review-stmem", "planner"}:
            from .stmem_runtime import SpatialWorkerClient
            self.stmem = SpatialWorkerClient(self)
        self.context_recovery_pending = False
        self.task_tree = None  # Initialized with the first public instruction/TaskSpec packet.
        self.memory_api = None
        if self.memory is not None:
            from .memory.facade import MemoryFacade
            self.memory_api = MemoryFacade(episode=self.memory, spatial=self.stmem)
        self.observation = None
        self.resets_repeated = 0
        self.observed_step = None
        self.observation_id = None
        self.backend_input_sha256 = None
        self.previous_receipt = None
        self.ready = None
        self.turn_ended = None
        self.executing = None
        self.consumed = True
        self.kernel = self.client = self.watcher = self.brain_client = self.plugin = self.fast = None
        self.kernel_log = self.short_socket = None
        self.closed = False
        self._close_task = None
        self.sealed = False
        self.sim_ready_sent = False
        self.backend_connected = False
        self.cleanup_errors = []
        self.calls = 0
        self.slow_calls = 0
        self.active = "slow" if self.cfg["mode"] == "slow" else "fast"
        self.escalation = Escalation(self.cfg["escalation"]) if self.cfg["mode"] == "hybrid" else None
        self.slow_outcome = None  # executed | failed | no_action, for the return_to_fast record
        self.slow_error = self.slow_refusal = None  # why the current slow decision's model call or intent failed
        self.denied = None  # the escalation reason whose denial was already recorded (m6)
        self.current_request = None
        self.request_started = {}
        self.decision_deadline = self.started
        self.decision_budget = self.cfg["decision_seconds"]
        on_stall = self.cfg["mode"] in {"review", "review-stmem", "planner"} and self.cfg["review"].get("schedule") == "on_stall"
        self.review = (ReviewState(auto=on_stall, arms=self.method.arms,
                                   describe=getattr(self.method, "describe_executed", None))
                       if self.cfg["mode"] in {"review", "review-stmem", "planner"} else None)
        # OEH hybrid v4: the teacher is consulted only when OpenWAM stalls (oeh_policy.takeover).
        self.takeover = Takeover(self.cfg["review"]["on_stall"], self.cfg["review"]["control_hz"]) if on_stall else None
        # G7 (review.notes_store): the read-only store, loaded at its sealed sha256 before anything runs.
        self.notes = (self._load_notes() if self.review is not None and "notes_store" in self.cfg["review"]
                      else None)
        # The review guard (oeh_policy.review_guard): only when review.guard is set, under either schedule.
        guard = self.cfg["review"].get("guard") if self.review is not None else None
        # review.profile general (oeh_policy.general): None for every other configuration, which then runs as before.
        from .general import profile as general_profile
        self.general = general_profile if general_profile.enabled(self.cfg) else None
        self.guard = (ReviewGuard(guard, self.method.limits["student_max_steps"],
                                  {arm: self.cfg["action_limits"][arm + "_xyz_bounds"] for arm in ("left", "right")},
                                  baseline_text=self.cfg["mode"] == "review",
                                  **({"base": general_profile.BASE} if self.general else {}))
                      if guard is not None else None)
        # review.guard.final_home_steps: the last native steps in which home passes the takeover gate untriggered.
        self.final_home_steps = self.guard.cfg["final_home_steps"] if self.guard is not None else 0
        # review.replay_prefix (oeh_policy.review_replay): the recorded prefix the harness replays before the first
        # live packet. None without the key: every branch on it below is skipped.
        self.replay = None
        if self.review is not None and "replay_prefix" in self.cfg["review"]:
            if self.stmem is not None:
                raise ValueError("review.replay_prefix is implemented for review mode, not review-stmem")
            from .review_replay import ReplayPrefix
            self.replay = ReplayPrefix.load(self.cfg["review"]["replay_prefix"])
        # review.sim_truth (oeh_policy.sim_truth): the simulator's truth arrives with each native acknowledgement and
        # is recorded per packet. None without the key: no event, nothing handed to the triggers.
        self.sim_truth = self.cfg["review"].get("sim_truth") if self.review is not None else None
        self.sim_truth_latest = None
        # review.rescue_auto (oeh_policy.rescue_auto): truth-triggered program rescue cells. None without the key.
        self.rescue_auto = None
        if self.review is not None and "rescue_auto" in self.cfg["review"]:
            from .rescue_auto import RescueAuto
            self.rescue_auto = RescueAuto(self)
        # review.takeover_program (oeh_policy.takeover_program). None without the key.
        self.takeover_program = None
        if self.general is not None:
            from .general.takeover import GeneralTakeover
            self.takeover_program = GeneralTakeover(self)
        elif self.review is not None and "takeover_program" in self.cfg["review"]:
            from .takeover_program import TakeoverProgram
            self.takeover_program = TakeoverProgram(self)
        self.fast_request = None  # review mode: the harness action the fast brain is asked to propose
        self.teacher = self.teacher_client = None
        # review.teacher.channel: where the teacher's model loop runs (python: TeacherBrain in this process; brain:
        # oeh-brain's `brain-teacher` lane in the kernel, answered by a TeacherBridge here).
        self.teacher_channel = (self.cfg["review"]["teacher"].get("channel", "python")
                                if self.cfg["mode"] in {"review", "review-stmem", "planner"} else None)
        self.teacher_bridge = self.teacher_prestart = None
        self.teacher_relayed = self.teacher_relay_dir = self.teacher_adopt = None  # brain channel: the prestart
        self.teacher_accounts = None
        self.identity = {"schema": "oeh.policy.identity.v1", "configuration_sha256": digest(self.cfg),
                         "kernel_sha256": file_digest(Path(self.cfg["kernel"])),
                         "method_sha256": file_digest(self.contract.persona_path)
                         if self.contract.persona_path is not None else None,
                         "source_sha256": {p.name: file_digest(p) for p in Path(__file__).parent.glob("*.py")},
                         "checkpoint_sha256": self.cfg["checkpoint_sha256"],
                         "normalization_sha256": self.cfg["normalization_sha256"],
                         "mode": self.cfg["mode"], "model_id": self.cfg["model_id"],
                         "identity_files": self.cfg["identity_files"],
                         "action_contract": self.contract.action_contract,
                         "brain": self.cfg.get("brain"), "data_kind": self.cfg.get("data_kind", "simulation")}
        if 'plugins' in self.cfg:
            # Decoupling charter §9.3.1: the composition and the plugin sources, as a key of its own; source_sha256 is unchanged.
            from . import plugins
            self.identity['plugins_sha256'] = plugins.identity(self.cfg)
        from .planner_wait import enabled as wait_enabled, identity as wait_identity
        if wait_enabled(self.cfg):
            self.identity['planner_wait'] = wait_identity(self)
        if self.review is not None:
            from .teacher import prompt_identity
            self.identity["review"] = {"teacher_prompt": prompt_identity(self.cfg["review"].get("schedule"),
                                                                         self.contract.benchmark, self.method.arms,
                                                                         getattr(self.method, "gripper", True),
                                                                         review=self.cfg["mode"] == "review"),
                                       "teacher_model": self.cfg["review"]["teacher"]["model"],
                                       "reasoning_effort": self.cfg["review"]["teacher"]["reasoning_effort"],
                                       "limits": self.method.limits}
            if self.takeover is not None:
                self.identity["review"]["schedule"] = "on_stall"
            if self.guard is not None:
                self.identity["review"]["guard"] = dict(self.guard.cfg)
            if self.sim_truth is not None:
                self.identity["review"]["sim_truth"] = dict(self.sim_truth)
            if self.rescue_auto is not None:
                self.identity["review"]["rescue_auto"] = self.rescue_auto.identity()
            if self.takeover_program is not None:
                self.identity["review"]["takeover_program"] = self.takeover_program.identity()
            if self.general is not None:
                # One prompt, one skill list and one configuration hash for every task (docs/general-trunk).
                from .general import prompt as general_prompt
                self.identity["review"]["teacher_prompt"] = general_prompt.identity(self._general_tool())
                self.identity["review"]["rescue_skills"] = dict(self.cfg["review"]["rescue_skills"])
                self.identity["review"]["profile"] = {"name": self.general.NAME, "version": self.general.VERSION,
                                                      "config_sha256": self.general.config_sha256(self.cfg)}
            elif self.cfg["review"].get("rescue_skills", {}).get("enabled"):
                from .rescue_skills import TEMPLATES_SHA256, load_templates
                load_templates()  # a changed template file refuses the run here, not at the first cell
                self.identity["review"]["rescue_skills"] = {**self.cfg["review"]["rescue_skills"],
                                                            "templates_sha256": TEMPLATES_SHA256}
            if self.cfg.get('mode') == 'planner':
                from .teacher import runtime_prompt, runtime_tool
                self.identity['review']['teacher_prompt'] = {
                    'prompt_sha256': digest(runtime_prompt(self)), 'tool_sha256': digest(runtime_tool(self)),
                    'source': 'planner section + shared canonical Memory/Context contract'}
            if self.notes is not None:
                # G7: the store read, and the prompt actually sent (q2-experience appended under v2 experience).
                self.identity["review"]["notes_store"] = {"path": self.notes["path"], "sha256": self.notes["sha256"],
                                                          "count": self.notes["count"]}
                from .llm_contract import has_v2_experience
                if has_v2_experience(self):
                    from .teacher import runtime_prompt
                    prompt = self.identity["review"]["teacher_prompt"] = copy.deepcopy(
                        self.identity["review"]["teacher_prompt"])
                    prompt["prompt_sha256"] = digest(runtime_prompt(self))
                    prompt["reference_contract_sha256"] = file_digest(
                        Path(__file__).with_name("llm_interaction_contract.md"))
        (self.output / "identity.json").write_bytes(encoded(self.identity))
        (self.output / "configuration.json").write_bytes(encoded(self.cfg))

    def _load_notes(self):
        """G7's read path: the notes store at the sha256 the lock sealed (oeh_policy.notes_store); a changed, missing
        or malformed store refuses the start."""
        from . import notes_store
        cfg = self.cfg["review"]["notes_store"]
        if cfg["scope"] == "layout":
            raise ValueError("review.notes_store scope layout needs the case's layout, which the runtime never reads "
                             "(it is an oracle key of the packet boundary); use global or task")
        return notes_store.load_store(cfg["path"], cfg["sha256"])

    def _task_notes(self):
        from . import notes_store
        cfg = self.cfg["review"]["notes_store"]
        task = self.cfg["review"].get("task")
        if cfg["scope"] == "task" and not task:
            raise ValueError("review.notes_store scope task needs review.task")
        from .flywheel_refs import enabled as refs_enabled, packet_notes
        if refs_enabled(self.cfg):
            # (d) review.decision_refs: the same notes, each with its stable note_id, remembered for the record.
            self.flywheel_delivered_notes = packet_notes(self.notes, task, cfg["scope"])
            return copy.deepcopy(self.flywheel_delivered_notes)
        return notes_store.notes_for(self.notes, task, cfg["scope"])

    def emit(self, kind, payload):
        if self.sealed:
            return  # nothing is recorded after the seal
        row = {"kind": kind, "payload": plain(payload), "mono_ns": time.monotonic_ns()}
        self.events.append(row)
        with (self.output / "events.jsonl").open("ab") as stream:
            stream.write(encoded(row))

    def _event(self, event):
        self.kernel_events.append(event)
        with (self.output / "kernel-events.jsonl").open("ab") as stream:
            stream.write(encoded(event))
        kind, payload = event.get("kind"), event.get("payload", {})
        trace = event.get("trace_id")
        if kind == "act/refused" and payload.get("brain_id") == "slow" and payload.get("stage") == "vocabulary":
            # The slow brain's intent failed the capability schema: a brain protocol failure, not a safety event.
            self.slow_refusal = payload.get("reason")
            self.emit("slow_intent_refused", {"source": "kernel_admission", "reason": payload.get("reason"),
                                              "trace_id": trace})
        elif kind and (kind in {"safety/estop", "act/refused", "act/revoked", "act/preempted"}
                       or kind.startswith("health/")):
            self.emit("safety_event", {"kernel_kind": kind, "trace_id": trace, "evidence": payload})
        if (kind == "brain/request-error" and self.active == "slow" and self.cfg.get("brain")
                and not (self.ready and self.ready.done())):
            # After the intent is accepted, the brain's step timer still spans the rows' execution; a
            # "step timeout: tools" then is not a model failure (the rows run to the episode deadline).
            self.slow_error = payload.get("reason")
            self.emit("model_failure", {"model_id": self.cfg["brain"]["model"], "request_id": self.current_request,
                                        "reason": payload.get("reason")})
        if kind == FROM_LANE and self.teacher_bridge is not None:
            # The brain-channel teacher's lane asking for state or validation, or a record TeacherBrain would make.
            self.teacher_bridge.on_event(payload)
        if kind == "brain/policy_request":
            request_id = f"{trace}:{payload['step']}"
            self.current_request = request_id
            self.request_started[request_id] = time.monotonic_ns()
            path = self.output / f"brain-request-{len(self.request_started):06d}.json"
            path.write_bytes(encoded(payload))
            self.emit("model_call", {"model_id": self.cfg["brain"]["model"], "request_id": request_id,
                      "input_sha256": digest(payload), "input_artifact": path.name,
                      "method": "internal_native_brain"})
        if kind == "brain/model_warning":
            # A provider notice attached to one call (Codex warning items: fallback model metadata, a model
            # reroute, config notices): recorded, not a failure (supervisor decision).
            self.emit("codex_warning", {"model_id": self.cfg["brain"]["model"],
                                        "request_id": f"{trace}:{payload['step']}", "message": payload["message"]})
        if kind == "brain/usage":
            request_id = f"{trace}:{payload['step']}"
            self.emit("usage", {"model_id": self.cfg["brain"]["model"], "request_id": request_id,
                      "input_tokens": payload["input_tokens"], "output_tokens": payload["output_tokens"],
                      "cached_input_tokens": payload["cached_input_tokens"],
                      "reasoning_output_tokens": payload.get("reasoning_output_tokens"),
                      "call_complete": payload.get("complete"),
                      "total_tokens": payload["input_tokens"] + payload["output_tokens"],
                      "cost_usd": None, "source": "provider_reported"})
            # codex exec 0.155.1 cannot cap output tokens: max_tokens is a measured budget (decision log).
            limit = self.cfg["brain"].get("max_tokens", 2048)
            if payload["output_tokens"] > limit:
                self.emit("budget_exceeded", {"kind": "max_tokens", "request_id": request_id,
                          "output_tokens": payload["output_tokens"],
                          "reasoning_tokens": payload.get("reasoning_output_tokens"),
                          "limit": limit, "enforced": False})
        if kind == "brain/model_output" and self.current_request:
            self.emit("model_timing", {"request_id": self.current_request,
                      "duration_ms": (time.monotonic_ns() - self.request_started[self.current_request]) / 1e6})
        if (kind == "brain/turn_end" and self.turn_ended and not self.turn_ended.done()
                and payload.get("brain_id") in (None, self.active)):  # hybrid: the deciding brain's own turn
            self.turn_ended.set_result(event)
            if self.ready and not self.ready.done():
                self.ready.set_exception(self._slow_turn_failure(payload.get("reason"))
                                         if self.cfg["mode"] == "hybrid" and self.active == "slow" else
                                         RuntimeError("brain turn ended without an admitted action"))

    def _slow_turn_failure(self, reason):
        """Why a hybrid slow turn ended before an intent reached the gate."""
        if reason == "end_turn":  # the documented no-intervention answer ({"tool": null} on the Codex wire)
            return SlowFailed("the slow brain answered with no intervention", no_action=True)
        if self.slow_refusal:
            return SlowFailed(f"intent refused by kernel admission: {self.slow_refusal}", turn_end=reason)
        if self.slow_error:
            return SlowFailed(f"model call failed: {self.slow_error}", turn_end=reason)
        return SlowFailed(f"brain turn ended without an admitted intent: {reason}", turn_end=reason)

    async def start(self):
        if self.stmem is not None:
            await self.stmem.start()
        if self.review is not None:
            # The key must read the frozen model before the episode starts: a refused key, a wrong model or an
            # unreachable API is a failed start, never a silent student-only run.
            from .teacher import TeacherUnavailable, make_client
            if self.teacher_channel == "brain":
                await self._brain_teacher_prestart()
            else:
                if self.teacher_model_client is None and self.teacher_start is None:
                    self.teacher_model_client = make_client(self.cfg["review"]["teacher"], self)
                if hasattr(self.teacher_model_client, "logs_dir"):
                    self.teacher_model_client.logs_dir = self.codex_logs
                try:
                    if self.teacher_start is not None:
                        # Started with the policy server (Model waits for it before reporting ready).
                        self.teacher_model_client, checked = await self._take_prestart(self.teacher_start)
                        self.teacher_model_client.workdir = self.output / "teacher"
                        self.teacher_model_client.workdir.mkdir(parents=True, exist_ok=True)
                    else:
                        checked = await asyncio.to_thread(self.teacher_model_client.preflight)
                except (TeacherUnavailable, OSError, ValueError) as exc:
                    raise self._teacher_preflight_failed(exc) from None
                self.emit("teacher_preflight", checked)
        if self.cfg["mode"] in {"slow", "hybrid"}:
            # Fail before the episode, not at the first escalation (reviewer m5).
            try:
                checked = await asyncio.to_thread(brain_preflight.check, self.cfg["brain"])
            except RuntimeError as exc:
                self.emit("brain_preflight_failed", {"reason": str(exc)})
                raise
            self.emit("brain_preflight", checked)
        self.short_socket = tempfile.TemporaryDirectory(prefix="oeh-policy-")
        socket = Path(self.short_socket.name) / "rpc.sock"
        turn_seconds = max(self.cfg["decision_seconds"], self.cfg.get("first_decision_seconds", 0))
        if self.review is not None:
            # A teacher turn spans its model calls, any hold rows and the execution of its own rows.
            turn_seconds = max(turn_seconds, self.cfg["review"]["turn_seconds"])
        teacher_unbounded = self.review is not None and _unbounded_teacher_turn(self.cfg)
        rows = [{"id": "clock"}, {"id": "world-log", "config": {"dir": "./kernel-world", "retain": 32768}},
                {"id": "frame-store", "config": {"window_s": 2}}, {"id": "state-registry"},
                {"id": "robot-fsm"},
                {"id": "distill-estop", "config": {"flag_path": "./estop"}},
                {"id": "brains", "config": {"turn_timeout_ms": 0 if teacher_unbounded else int(turn_seconds * 1000)}},
                {"id": "admission", "config": {"estop_flag": "./estop", "required_rules":
                    ["rule-whitelist", "rule-fsm", "rule-run-mode", "rule-estop"]}},
                {"id": "rule-whitelist", "config": {"allowed": [CAPABILITY]}}, {"id": "rule-fsm"},
                {"id": "rule-run-mode", "config": {"mode": "active"}}, {"id": "rule-estop"},
                {"id": "approval-auto", "config": {"allow": False}},
                # The camera event carries three PNG views of up to 320x240 (~1 MiB of base64 for textured
                # frames); the kernel's 64 KiB default refused it at the first decision. 8 MiB is over 3x the
                # 2 MiB per-image cap the native brain enforces (oeh-brain model.rs ImageInput::validate).
                # execute_accept_ms bounds only the plugin's acknowledgement of an admitted intent, like the heartbeat
                # and lease above it tolerates a 30 s stall of this process's loop: at 5 s, a review attempt on the pod
                # (dev2 build_tower l5, 2026-09-29) lost an admitted OpenWAM chunk to "capability/execute: request
                # timed out" and the episode ended on "kernel is not ready for motion".
                {"id": "rpc-server", "config": {"uds": str(socket), "ws": None,
                    "peer_uids": [os.geteuid()], "cancel_grace_ms": 5000, "execute_accept_ms": EXECUTE_ACCEPT_MS,
                    "max_event_bytes": MAX_EVENT_BYTES}}]
        if self.contract.benchmark == "robodojo":
            rows.append({"id": "distill-arx-ledger"})
        else:
            rows.append({"id": "distill-sim-ready", "config": {"benchmark": self.contract.benchmark}})
        wake = {"default": "ignore", "rules": {"obs/robot_rgb": "wake", "safety/estop": "interrupt"},
                "budget": {"max_consecutive_wakes": 10000, "min_interval_ms": 0}}
        fast_wake = wake
        if self.cfg["mode"] in {"hybrid", "review", "review-stmem", "planner"}:
            # Fast decisions wake only the fast dispatcher; camera frames (hybrid) or teacher packets (review) wake
            # only the model brain.
            fast_wake = {**wake, "rules": {FAST_TICK: "wake", "safety/estop": "interrupt"}}
        if self.cfg["mode"] in {"slow", "hybrid"}:
            brain = self.cfg["brain"]
            wake_path = self.output / "wake.json"
            wake_path.write_bytes(encoded(wake))
            rows.append({"id": "brain-native", "config": {
                "brain_id": "slow", "wake": str(wake_path),
                "persona": self.contract.persona_path.read_text(encoding="utf-8"),
                "isolated_camera_turns": True, "allowed_tools": ["robot_" + CAPABILITY],
                "model": {"provider": brain["provider"], "model": brain["model"]},
                "providers": brain["providers"], "max_steps": 1, "max_tokens": brain.get("max_tokens", 2048),
                "step_timeout_ms": int(self.cfg["decision_seconds"] * 1000),
                "oeh_home": str(self.output / "empty-knowledge"), "robot_id": self.contract.robot_id,
                "protected_paths": [str(self.output), self.cfg["repository"]],
                "review": {"every_turns": 0, "on_session_end": False, "max_steps": 1, "timeout_ms": 1000},
                "retry": {"max_attempts": 1, "base_ms": 100, "cap_ms": 100}}})
        if self.teacher_bridge is not None:
            # The brain-channel teacher: its lane's row is the bundle's last, after the services it injects.
            rows.append(self.teacher_bridge.row(self.teacher_accounts))
        bundle = self.output / "bundles"
        bundle.mkdir()
        (bundle / "policy.yaml").write_bytes(encoded(rows))
        profile = self.output / "profile.yaml"
        profile.write_bytes(encoded({"bundles": ["policy"], "patch": []}))
        self.kernel_log = (self.output / "kernel.log").open("w", encoding="utf-8")
        # The brain-channel teacher starts its app-server from the kernel: the kernel gets this process's
        # os.environ, which is what CodexClient gives the app-server (the C-level environment can hold more).
        environment = dict(os.environ) if self.teacher_bridge is not None else None
        self.kernel = await asyncio.create_subprocess_exec(self.cfg["kernel"], "run", "--profile", str(profile),
                         "--bundles-dir", str(bundle), cwd=self.output, env=environment,
                         stdout=self.kernel_log, stderr=self.kernel_log)
        for _ in range(200):
            if socket.exists():
                break
            if self.kernel.returncode is not None:
                raise RuntimeError("kernel startup failed; see kernel.log")
            await asyncio.sleep(.025)
        else:
            raise RuntimeError("kernel socket did not appear")
        self.watcher = await Client.connect_uds(socket, default_timeout=10)
        self.watcher.on_notification("event", self._event)
        await self.watcher.call("log/tail", {"prefixes": ["brain", "act", "safety", "health"]})
        self.client = await Client.connect_uds(socket, default_timeout=self.cfg["decision_seconds"])
        if self.teacher_bridge is not None:
            await self._brain_teacher_preflight()
        self.plugin = MotionPlugin(self)
        await self.plugin.register(self.client)
        if self.cfg["mode"] in {"fast", "hybrid", "review", "review-stmem", "planner"}:
            self.brain_client = await Client.connect_uds(socket, default_timeout=self.cfg["decision_seconds"])
            self.fast = FastBrain(self)
            self.fast.wake_policy = fast_wake
            await self.fast.attach(self.brain_client)
        if self.teacher_bridge is not None:
            self.teacher = self.teacher_bridge  # the lane attached itself as brain `teacher` with the kernel
        elif self.review is not None:
            from .teacher import TeacherBrain
            self.teacher_client = await Client.connect_uds(socket,
                default_timeout=None if teacher_unbounded else self.cfg["review"]["turn_seconds"])
            self.teacher = TeacherBrain(self, client=self.teacher_model_client)
            await self.teacher.attach(self.teacher_client)
        await asyncio.to_thread(self.backend.reset)
        self.backend_connected = True
        self.emit("policy_identity", self.identity)
        return self.identity

    def _teacher_preflight_failed(self, exc):
        """Record and report a teacher preflight that failed; the RuntimeError the start raises."""
        from .teacher import PREFLIGHT_UNREACHABLE, TeacherFatal, TeacherUnavailable
        self.emit("teacher_preflight_failed", {"reason": str(exc)[:800]})
        if isinstance(exc, TeacherFatal) and exc.errors:
            # Reported before anything raises: the first policy-fatal report is the one the evaluator keeps.
            _report_refusal(f"teacher preflight refused: {exc}", exc.errors[-1])
        elif isinstance(exc, TeacherUnavailable) and not isinstance(exc, TeacherFatal):
            # Unreachable before the episode's first step: the operator's infrastructure, not this arm's
            # failure (an outage during the episode stays the policy's to hold or fall back through).
            _report_refusal(f"teacher unreachable at preflight: {exc}",
                            {"status": None, "type": "teacher_unavailable", "code": PREFLIGHT_UNREACHABLE})
        return RuntimeError(f"teacher preflight failed: {exc}")

    @property
    def codex_logs(self):
        """Where a Codex client keeps its app-server's stderr at close (diagnosis only; codex_teacher.keep_logs)."""
        return self.output / "codex-app-server"

    async def _take_prestart(self, start):
        """The prestart's (client, preflight result); a failed one keeps its app-server's stderr in the attempt."""
        try:
            client, checked = await asyncio.wrap_future(start)
        except BaseException as exc:
            failed = getattr(exc, "codex_client", None)
            if failed is not None:
                failed.logs_dir = self.codex_logs
                failed.close()
            raise
        client.logs_dir = self.codex_logs
        return client, checked

    async def _brain_teacher_prestart(self):
        """The brain channel before the kernel starts: the prestarted app-server's result, then the lane's inputs.

        TIME-1: the policy server starts the app-server and runs its preflight while OpenWAM loads (model.py), and
        this first reset takes that result, reporting a refusal or an unreachable teacher exactly as the python
        channel does, before the kernel starts. The lane then adopts that same process instead of starting its own
        inside this reset's call bound: the prestarted client hands it over on a Unix socket (``Rpc.hand_over``),
        and the lane's first "app-server" is a relay onto it, with the prestart's preflight result, account, rate
        limits and next request id, so it carries on where the python channel's client would (thread/start at the
        first packet). Only a later start (the app-server died, or a login switch) is the lane's own."""
        from .codex_teacher import read_accounts
        from .teacher import TeacherUnavailable
        from .teacher_bridge import TeacherBridge
        if self.teacher_start is not None:
            start, self.teacher_start = self.teacher_start, None
            try:
                prestarted, self.teacher_prestart = await self._take_prestart(start)
            except (TeacherUnavailable, OSError, ValueError) as exc:
                raise self._teacher_preflight_failed(exc) from None
            self.teacher_relayed = prestarted
            # A short path: a Unix socket's is limited to ~100 bytes, the attempt directory's can be longer.
            self.teacher_relay_dir = tempfile.TemporaryDirectory(prefix="oeh-relay-")
            preflight = {k: v for k, v in self.teacher_prestart.items() if k not in ("prestarted", "start_seconds")}
            self.teacher_adopt = {**prestarted.hand_over(str(Path(self.teacher_relay_dir.name) / "codex.sock")),
                                  "preflight": preflight}
        # Read where make_client reads them for the python channel: a bad list fails the start the same way.
        self.teacher_accounts = read_accounts(self.cfg["review"]["teacher"]["codex_accounts_file"])
        self.teacher_bridge = TeacherBridge(self)

    async def _brain_teacher_preflight(self):
        """The lane's preflight, reported as the python channel reports its client's."""
        from .teacher import TeacherUnavailable
        try:
            checked = await self.teacher_bridge.preflight()
        except (TeacherUnavailable, OSError, ValueError) as exc:
            raise self._teacher_preflight_failed(exc) from None
        if self.teacher_prestart is not None:
            checked = {**checked, "prestarted": True, "start_seconds": self.teacher_prestart.get("start_seconds")}
        self.emit("teacher_preflight", checked)

    async def repeat_reset(self):
        """The official loop's second reset before the episode's first observation (see Model.reset): repeat the
        backend reset, as the direct condition's OpenWAM Model receives it, and keep this episode."""
        if self.observation is not None or self.calls or self.gate.stopped:
            raise RuntimeError("one episode per policy server; start a fresh server for the next attempt")
        await asyncio.to_thread(self.backend.reset)
        self.resets_repeated += 1
        self.emit("policy_reset_repeated", {"count": self.resets_repeated, "native_step": self.gate.step})
        return self.identity

    def check_llm_budget(self):
        budget=getattr(self,"llm_budget",None)
        if budget is None:return
        from .llm_budget import LLMTokenBudgetExceeded
        try:budget.check()
        except LLMTokenBudgetExceeded:
            if not self.gate.stopped:
                self.emit("llm_token_budget_stop",budget.status())
                self.gate.stop("llm_token_budget_exceeded")
                _report_refusal("episode stopped at LLM token budget",{"code":"llm_token_budget_exceeded"})
            raise RuntimeError("episode terminated: LLM token budget exceeded")

    async def update_obs(self, obs):
        if self.cfg.get('mode') != 'planner':
            return await Runtime._update_obs(self, obs)
        ready = getattr(self, 'planner_observation_ready', None)
        if ready is None:
            ready = self.planner_observation_ready = asyncio.Event()
        ready.clear()
        try:
            result = await Runtime._update_obs(self, obs)
            self.planner_observation_error = False
            return result
        except BaseException:
            self.planner_observation_error = True
            raise
        finally:
            ready.set()

    async def _update_obs(self, obs):
        Runtime.check_llm_budget(self)
        if self.gate.stopped:
            raise RuntimeError("episode stopped")
        if self.stmem is not None:
            await self.update_simulation_clock(obs.get("simulation_clock"))
        projected = self.contract.project_observation(obs)
        if getattr(self, "general", None) is not None:
            # The two extras the profile reads from the official observation: the detailed description and the
            # cameras' parameters (oeh_policy.general.observation). Nothing else passes, and they are kept apart from
            # the pinned observation: the base policy's input stays the environment's own, short instruction included.
            from .general.observation import extras
            self.general_extras = extras(obs)
        if self.stmem is not None:
            # Explicit optional calibration boundary. Never forward native depth,
            # segmentation, object state or reward diagnostics to either model.
            from oeh_policy.perception.stmem_calibration import project_calibration
            camera = self.cfg["stmem"]["camera"]
            self.stmem_camera_metadata = {}  # never reuse geometry from a previous frame
            fresh_metadata={}
            for view_name in ('cam_head','cam_left_wrist','cam_right_wrist'):
                view=obs.get('vision',{}).get(view_name,{})
                if view.get('stmem_calibration') is not None:
                    fresh_metadata[view_name]=project_calibration(view)
            if camera not in fresh_metadata and (self.stmem.calibration[camera].get('source')=='observation' or camera!='cam_head'):
                raise ValueError(f'review-stmem update_obs: missing same-observation calibration for {camera}')
            self.stmem_camera_metadata=fresh_metadata
        self.observation = projected
        if self.cfg.get('mode') == 'planner':
            self.planner_observation_sequence += 1
        if self.stmem is not None:
            # Every native observation, including frames within an admitted WAM
            # chunk, reaches perception/memory independently of the decision owner.
            self.latest_spatial_context=await self.stmem.observe(self._packet_sim_time())
            Runtime.check_llm_budget(self)
            if self.latest_spatial_context.get("status")=="stale_worker_unavailable":
                self.gate.stop("per_frame_perception_unavailable")
                raise RuntimeError("per-frame spatial perception unavailable")
            self.spatial_observation_sequence=getattr(self,"spatial_observation_sequence",0)+1
            self.emit("spatial_frame_committed",{"sequence":self.spatial_observation_sequence,
                "native_step":self.gate.step,"time":self._packet_sim_time(),"trigger":"native_update_obs",
                "geometry_status":self.latest_spatial_context.get("perception",{}).get("status","ok"),
                "entity_count":len(self.latest_spatial_context.get("entities",[]))})
        self.observed_step = self.gate.step
        self.method.seed(projected["state"])
        # Preserve the official adapter's update cadence, including mid-chunk calls.
        model_input = self.contract.model_observation(self, projected)
        model_input, self.student_instruction = self._student_subgoal_input(model_input)
        # A backend with per-step memory (WallX: record_frame) keeps the episode's first image from update_obs at step 0
        # and asks for it on its first call, so a replay prefix still hands it that one observation (sort WallX round 2
        # precheck, 11-04: without it the first call after the handover had no frame 0). OpenWAM is asked nothing.
        # Planner mode is asked nothing either and has no replay prefix (the test doubles of that mode carry no such attribute).
        if self.cfg.get('mode') != 'planner':
            replaying = self.replay is not None and self.gate.step < self.replay.native_steps
            if not replaying or (self.gate.step == 0 and hasattr(self.backend, "record_frame")):
                await asyncio.to_thread(self.backend.update_obs, copy.deepcopy(model_input))
        if self.cfg.get('mode') != 'planner':
            self.backend_input_sha256 = observation_digest(model_input)
        self.emit("policy_input", {"sha256": observation_digest(projected), "native_step": self.gate.step})
        ledger = self.contract.ledger_payload(self, projected)
        if ledger is not None:
            await self.client.call("event/emit", {"kind": self.contract.ledger_kind, "payload": ledger})
        if self.contract.benchmark != "robodojo" and not self.sim_ready_sent:
            await self.client.call("event/emit", {"kind": "obs/sim_policy_ready", "payload": {
                "benchmark": self.contract.benchmark, "episode_id": self.episode_id,
                "observation_sha256": self.backend_input_sha256,
                "native_reset_observed": True, "policy_connected": self.backend_connected}})
            self.sim_ready_sent = True

    def camera_payload(self):
        return self.contract.camera_payload(self)

    def _robodojo_camera_payload(self):
        images = []
        for name in CAMERAS:
            image = Image.fromarray(self.observation["vision"][name]["color"])
            image.thumbnail((320, 240), Image.Resampling.BOX)
            stream = io.BytesIO()
            image.save(stream, format="PNG")
            images.append({"camera": name, "data_url": "data:image/png;base64," +
                           base64.b64encode(stream.getvalue()).decode()})
        return {"observation_id": self.observation_id, "observation_seq": self.gate.step, "epoch": 0,
                "task_instruction": self.observation.get("instruction", self.observation.get("task_instruction")),
                "robot_state": {**plain(self.observation["state"]),
                    **{arm + "_gripper_command": [value] for arm, value in self.method.gripper_commands.items()}},
                "phase": self.method.phase, "target": self.method.target, "images": images,
                "previous_receipt": self.previous_receipt}

    async def get_action(self):
        if getattr(self, 'closed', False):
            raise RuntimeError('episode is closing; no new decision is available')
        Runtime.check_llm_budget(self)
        if self.observation is None or self.gate.pending is not None or self.gate.stopped:
            raise RuntimeError("observation or execution lifecycle is not ready")
        if self.turn_ended is not None:
            await asyncio.wait_for(asyncio.shield(self.turn_ended), self.cfg["decision_seconds"])
        if getattr(self, 'closed', False):
            raise RuntimeError('episode closed while waiting for the previous turn')
        if ((self.gate.deadline is not None and time.monotonic() >= self.gate.deadline)
                or self.gate.step >= self.cfg["native_step_limit"]):
            self.gate.stop("budget_exhausted")
            raise RuntimeError("episode budget exhausted")
        if self.review is not None:
            return await self._review_get_action()
        if self.cfg["mode"] == "slow" and self.calls >= self.cfg["brain"]["max_calls"]:
            self.gate.stop("model_call_budget")
            raise RuntimeError("model call budget exhausted")
        if self.cfg["mode"] != "hybrid":
            return await self._decide(self.active, None)
        reason, suppressed = self.escalation.decide(self.gate.step)
        if suppressed:
            self.emit("escalation_suppressed", {"reason": suppressed, "native_step": self.gate.step})
        denied = reason if reason and self.slow_calls >= self.cfg["brain"]["max_calls"] else None
        if denied and denied != self.denied:
            # Once per denial episode: a stall that persists across decisions is one denial (m6).
            self.emit("escalation_denied", {"reason": reason, "cause": "model_call_budget",
                                            "native_step": self.gate.step})
        self.denied = denied
        if denied:
            if reason == "gate_rejection":
                self.gate.stop("fast_rejected_without_escalation_budget")
                raise RuntimeError("fast chunk refused and escalation budget exhausted")
            reason = None
        if reason is None:
            try:
                return await self._decide("fast", None)
            except FastRefused:
                self.escalation.rejected()
                if self.turn_ended is not None:
                    await asyncio.wait_for(asyncio.shield(self.turn_ended), self.cfg["decision_seconds"])
                return await self.get_action()
        try:
            return await self._decide("slow", reason)
        except SlowFailed as failure:
            return await self._fall_back(failure)

    # -- review mode ------------------------------------------------------------------------------------------------

    async def _review_get_action(self):
        # An advisory action-response target, not a model deadline.
        call_started = time.monotonic()
        review = self.cfg["review"]
        from .planner_wait import enabled as wait_enabled
        self.review_response_target = (None if wait_enabled(self.cfg) else
            call_started + review["call_seconds"] - review["hold_reserve_s"])
        try:
            return await Runtime._review_get_action_window(self, call_started)
        finally:
            self.review_response_target = None

    async def _review_get_action_window(self, call_started):
        """One call of the official loop in review mode: rows of the teacher's admitted decision for the current
        packet, or one admitted hold row when the decision is not ready within the call budget, or the student's
        chunk as the teacher-less fallback. Every branch goes through kernel admission and the gate."""
        state, review = self.review, self.cfg["review"]
        if self.replay is not None and not self.replay.done:
            if self.replay.pending(self.gate.step):
                return await self._review_replay_step()
        if state.packet is None:
            limit = review.get("max_decisions", 0)
            if limit and state.decision >= limit:
                self.gate.stop("decision_budget")
                raise RuntimeError("review decision budget exhausted")
            try:
                if self.takeover is None:
                    await self._review_packet()
                else:
                    rows = await self._on_stall_boundary()
                    if rows is not None:
                        return rows  # OpenWAM's own chunk, or a hold for an empty one
            except SharedInferencePending as pending:
                return await self._shared_recovery_hold(str(pending))
        request_id = state.packet["request_id"]
        self._review_fatal_check()
        if request_id in state.failed:
            return await self._review_harness("fallback", f"teacher failed: {state.failed[request_id]}")
        unbounded = _unbounded_teacher_turn(self.cfg)
        if self.cfg.get('mode') != 'planner' and not unbounded and time.monotonic() - state.started >= review["teacher_max_wait_s"] and request_id not in state.waiting:
            state.give_up(request_id, "teacher_max_wait_s")
            return await self._review_harness("fallback", "teacher exceeded teacher_max_wait_s")
        if self.cfg.get('mode') != 'planner' and not unbounded and not state.candidate and state.holds >= review["empty_candidate_holds"]:
            # No admissible student rows and still no decision: drop this packet for a fresh proposal.
            state.finished[request_id] = "abandoned"
            self.emit("review_packet_abandoned", {"request_id": request_id, "reason": "empty candidate"})
            state.packet = None
            return await self.get_action()
        loop = asyncio.get_running_loop()
        if self.executing is not None and not self.executing.done():
            # The previous action's plugin call is still finishing (its lease): never let the teacher preempt it.
            await asyncio.wait({self.executing}, timeout=5)
        async with state.lock:
            state.ready = loop.create_future()
            state.window.set()
        from .planner_wait import enabled as wait_enabled
        idle_wait = wait_enabled(self.cfg)
        deadline = None if idle_wait else call_started + review["call_seconds"] - review["hold_reserve_s"]
        rows = None
        try:
            while True:
                if idle_wait:
                    self._review_fatal_check()
                    if getattr(self, 'closed', False) or self.gate.stopped:
                        raise RuntimeError('planner wait episode has closed')
                    if ((self.gate.deadline is not None and time.monotonic() >= self.gate.deadline)
                            or self.gate.step >= self.cfg['native_step_limit']):
                        self.gate.stop('budget_exhausted')
                        raise RuntimeError('episode budget exhausted while waiting')
                remaining = .5 if deadline is None else deadline - time.monotonic()
                if remaining <= 0 or request_id in state.failed:
                    break
                try:
                    rows = await asyncio.wait_for(asyncio.shield(state.ready), min(remaining, .5))
                    break
                except asyncio.TimeoutError:
                    continue
        finally:
            async with state.lock:
                if rows is None and state.ready.done() and not state.ready.cancelled() and state.ready.exception() is None:
                    rows = state.ready.result()
                state.window.clear()
                state.ready = None
        if rows is not None:
            self.calls += 1
            return rows
        self._review_fatal_check()
        if request_id in state.failed:
            return await self._review_harness("fallback", f"teacher failed: {state.failed[request_id]}")
        return await self._review_harness("hold", "teacher decision not ready within the call budget")

    def _review_fatal_check(self):
        Runtime.check_llm_budget(self)
        packet = self.review.packet
        # A failed memory decision cannot fall back to unbound student motion,
        # nor may it consume the rest of an episode in repeated holds.
        if (self.review.fatal is None and self.cfg.get('stmem') and packet
                and packet['request_id'] in self.review.failed):
            reason = self.review.failed[packet['request_id']]
            self.review.fatal = f'memory decision failed: {reason}'
            self.review.fatal_error = {'code': 'memory_decision_failed', 'source': 'framework', 'fatal': True}
            self.emit('teacher_framework_failed', {'request_id': packet['request_id'], 'reason': reason})
        if self.review.fatal is None:
            return
        self.gate.stop("teacher_fatal")
        _report_refusal(f"review teacher refused: {self.review.fatal}", self.review.fatal_error)
        raise RuntimeError(f"review teacher refused: {self.review.fatal}")

    async def _review_packet(self):
        """Inference/decision uses memory already updated by native update_obs.

        Chunk boundaries never initiate perception or duplicate a frame sample.
        """
        Runtime.check_llm_budget(self)
        if self.cfg.get('mode') == 'planner':
            from .planner import begin_observation
            begin_observation(self)
            request_id, truncated = uuid.uuid4().hex, None
        else:
            request_id,truncated=await self._review_candidate()
        await self._review_wake(request_id,truncated)

    async def invalidate_simulation_clock(self):
        if hasattr(self, "memory_clock"):
            self.memory_clock.invalidate()

    async def update_simulation_clock(self, clock):
        if self.stmem is None:
            return None
        from .memory.memory_time import EpisodeClock
        if not hasattr(self, "memory_clock"):
            self.memory_clock = EpisodeClock(self.output, self.episode_id)
        return self.memory_clock.accept(clock)

    def _packet_sim_time(self):
        if self.stmem is not None:
            if not hasattr(self, "memory_clock"):
                raise ValueError("memory has no authoritative episode clock")
            return self.memory_clock.now
        # Non-memory execution review retains its existing operational estimate.
        return round(self.gate.step * (1.0 / self.cfg["review"]["control_hz"]), 2)

    async def _on_stall_boundary(self):
        """A chunk boundary under OEH hybrid v4's on_stall schedule (oeh_policy.takeover). OpenWAM infers a fresh
        chunk; while it runs alone that chunk executes unchanged (rows returned), unless the teacher takes over now,
        in which case the same chunk becomes the teacher's candidate and its packet is out (None returned). While the
        teacher has control every boundary is a teacher packet, as in the review mode."""
        state, takeover = self.review, self.takeover
        if self.executing is not None and not self.executing.done():
            # The previous action's acknowledgements (and a teacher's hand-back) settle before the boundary.
            await asyncio.wait({self.executing}, timeout=5)
        if takeover.engaged and takeover.spent:
            why = takeover.hand_back(self.gate.step, "teacher_decisions_spent")
            self.emit("teacher_handback", {"request_id": None, "why": why, "native_step": self.gate.step,
                                           "teacher_decisions": takeover.decisions})
        request_id, truncated = await self._review_candidate()
        if not takeover.engaged:
            reason = takeover.decide(self.gate.step, rejected=truncated is not None)
            if reason is None:
                state.packet = {"request_id": request_id, "decision": None, "observation_id": state.observation_id,
                                "candidate_id": state.candidate_id, "native_step": self.gate.step, "auto": True}
                state.images, state.started = None, time.monotonic()
                return await self._review_harness("auto", "OpenWAM runs alone while it progresses")
            note = takeover.engage(self.gate.step, reason)
            self.emit("teacher_takeover", note)
        await self._review_wake(request_id, truncated)
        return None

    def _record_action_memory(self, stage, **evidence):
        """Archive evidence without changing gate ownership if the archive fails.

        The existing execution ledger remains authoritative. A failed supplemental
        archive is explicitly reported, not mistaken for successful persistence.
        """
        memory = getattr(self, "memory", None)
        if memory is None:
            return
        try:
            try:
                time_s = self._packet_sim_time()
            except ValueError:
                time_s = None  # invalidated/unknown simulation clock, never wall time
            memory.action_history.record(stage, time_s=time_s, **plain(evidence))
        except Exception as exc:
            error = {"module": "action_history", "stage": stage,
                     "request_id": evidence.get("request_id"), "error": type(exc).__name__}
            if not hasattr(self, "memory_record_errors"):
                self.memory_record_errors = []
            self.memory_record_errors.append(error)
            try:
                self.emit("memory_record_error", error)
            except Exception:
                # A full filesystem can also reject the event log. Keep the error
                # in memory without disrupting an already offered gate action.
                pass

    def _student_subgoal_input(self, model_input):
        """Opt-in instruction composition from a primary claim on the last executed decision."""
        enabled = (self.cfg.get("review") or {}).get("student_subgoal", False)
        previous = getattr(getattr(self, "review", None), "previous", None) or {}
        claim = (previous.get("assessment") or {}).get("current_subgoal")
        info = {"enabled": enabled, "current_subgoal": None, "source_decision": None,
                "scope": "primary model claim from previous executed decision; not verified task state"}
        if (not enabled or previous.get("source") != "teacher" or
                not previous.get("executed_steps", 0) or not isinstance(claim, str) or not claim.strip()):
            return model_input, info
        result = copy.deepcopy(model_input)
        original = self.observation.get("instruction", self.observation.get("task_instruction", ""))
        result["instruction"] = str(original) + "\ncurrent subgoal: " + claim.strip()
        if "prompt" in result:  # LIBERO's official model boundary consumes prompt.
            result["prompt"] = result["instruction"]
        result.pop("task_instruction", None)
        info.update(current_subgoal=claim.strip(), source_decision=previous.get("decision"))
        return result, info

    async def _review_candidate(self):
        """OpenWAM's fresh chunk on the current observation, validated row by row and bound to it as the candidate.
        Returns the decision's request id and the truncation (None when every row passed)."""
        from .openwam_protocol import SharedTransportError
        state = self.review
        request_id = uuid.uuid4().hex
        vla_request = "vla:" + request_id
        start = time.monotonic_ns()
        # The former shared client waited up to 600 s, past Model's 105 s
        # caller bound. Reserve the hold time within this call; review-stmem's
        # perception runs alongside this inference (_review_packet), not after it.
        review = self.cfg["review"]
        inference_seconds = max(.001, review["call_seconds"] - review["hold_reserve_s"])
        shared = getattr(self.backend, "set_request_timeout", None)
        if shared is not None:
            shared(inference_seconds)
        recovery = getattr(state, "recovery", None)
        if recovery is not None:
            if not recovery.done():
                raise SharedInferencePending(f"recovery {state.transport_retries} in progress")
            state.recovery = None
            if not recovery.result():  # a failed recovery is one more transport failure
                if Runtime._shared_retry_start(self, vla_request, "recovery_failed", inference_seconds):
                    raise SharedInferencePending(f"recovery {state.transport_retries} scheduled")
                Runtime._shared_failed(self, vla_request, "recovery_failed", inference_seconds)
                self.emit("model_failure", {"request_id": vla_request, "error": "recovery_failed"})
                self.gate.stop("vla_failed")
                raise SharedTransportError("shared OpenWAM session could not be recovered")
        async def infer():
            # The last teacher receipt can settle after update_obs. Rebind only if the
            # current primary claim changed; never mutate the public task observation.
            if self.cfg["review"].get("student_subgoal", False):
                model_input, instruction = self._student_subgoal_input(
                    self.contract.model_observation(self, self.observation))
                if instruction != getattr(self, "student_instruction", None):
                    await asyncio.to_thread(self.backend.update_obs, copy.deepcopy(model_input))
                    self.backend_input_sha256 = observation_digest(model_input)
                    self.student_instruction = instruction
                    self.emit("student_subgoal_input", {**instruction, "native_step": self.gate.step,
                              "input_sha256": self.backend_input_sha256})
            self.emit("model_call", {"model_id": self.cfg["model_id"], "method": "vla_inference",
                      "request_id": vla_request, "input_sha256": self.backend_input_sha256})
            return await asyncio.to_thread(self.contract.review_chunk, self.backend)
        try:
            rows = await asyncio.wait_for(infer(), inference_seconds)
        except BaseException as exc:
            from .openwam_protocol import SharedTransportError
            if shared is not None and isinstance(exc, (TimeoutError, asyncio.CancelledError)):
                abort = getattr(self.backend, "abort_inference", None)
                if abort is not None:
                    # A blocked send can hold the client's timing lock. Release
                    # the socket before the finally block drains that timing.
                    try:
                        abort()
                    except Exception as abort_error:
                        self.emit("shared_openwam_abort_error", {"error": type(abort_error).__name__})
            if isinstance(exc, SharedTransportError) or (shared is not None and isinstance(exc, TimeoutError)):
                if Runtime._shared_retry_start(self, vla_request, type(exc).__name__, inference_seconds):
                    self.emit("model_timing", {"request_id": vla_request,
                                               "duration_ms": (time.monotonic_ns() - start) / 1e6,
                                               **serving_timing(self.backend)})
                    raise SharedInferencePending(f"recovery {state.transport_retries} scheduled "
                                                 f"after {type(exc).__name__}") from exc
                Runtime._shared_failed(self, vla_request, type(exc).__name__, inference_seconds)
            self.emit("model_failure", {"request_id": vla_request, "error": type(exc).__name__})
            self.gate.stop("vla_failed")
            raise
        finally:
            self.emit("model_timing", {"request_id": vla_request, "duration_ms": (time.monotonic_ns() - start) / 1e6,
                                       **serving_timing(self.backend)})
        if not isinstance(rows, list) or not rows or len(rows) > self.cfg["max_chunk_steps"]:
            self._record_action_memory("candidate", request_id=request_id,
                expert_request_id=vla_request, raw_actions=rows,
                validation_status="rejected_shape_or_horizon")
            self.gate.stop("vla_chunk_invalid")
            raise ValueError("model chunk violates frozen horizon")
        self.emit("vla_full_proposal", {"actions": rows, "sha256": digest(rows), "request_id": vla_request})
        valid, truncated = [], None
        for index, row in enumerate(rows):
            try:
                valid.append(self.contract.validate_action(row, self.cfg["action_limits"]))
            except ValueError as exc:
                truncated = {"valid_rows": index, "of": len(rows), "reason": str(exc)}
                self.emit("candidate_truncated", {"request_id": request_id, **truncated})
                break
        state.candidate = valid
        state.candidate_id = uuid.uuid4().hex
        state.observation_id = self.observation_id = uuid.uuid4().hex
        state.holds = 0
        memory = getattr(self, "memory", None)
        if memory is not None:
            self._record_action_memory("candidate", request_id=request_id,
                candidate_id=state.candidate_id,
                observation_id=state.observation_id, expert_request_id=vla_request,
                raw_actions=rows, valid_actions=valid, truncation=truncated,
                validation_status="valid" if truncated is None else "truncated")
        return request_id, truncated

    # -- shared OpenWAM recovery (plan B, 2026-11-03) ---------------------------------------------------------------
    # A transport failure of the shared inference (the H100 tunnel cut, the session released with it) no longer ends
    # the episode at once: this call answers with a hold row, a background task re-leases after 10 / 30 / 60 s (the
    # same address first, then the instance held before, then the pool), the next decision resends the same
    # observation on the new session; after `shared_retry_limit` cycles the attempt ends as before (infrastructure).
    # Resending is safe for the XPolicyLab flavor (one engine per session, the seed from the conditions) and these
    # hold rows are the harness's own, not the teacher's "decision not ready" holds (campaign: shared_openwam_retry).

    def _shared_retry_start(self, request_id, error, timeout_s) -> bool:
        state, review = self.review, self.cfg["review"]
        recover = getattr(self.backend, "recover_session", None)
        limit = int(review.get("shared_retry_limit", 3))
        if recover is None or state.transport_retries >= limit:
            return False
        delays = review.get("shared_retry_delays_s") or [10, 30, 60]
        state.transport_retries += 1
        delay = float(delays[min(state.transport_retries - 1, len(delays) - 1)])
        self.emit("shared_openwam_retry", {"request_id": request_id, "attempt": state.transport_retries,
                                           "of": limit, "error": error, "delay_s": delay, "timeout_s": timeout_s,
                                           "native_step": self.gate.step})
        state.recovery = asyncio.ensure_future(Runtime._shared_recover(self, state.transport_retries, delay))
        return True

    async def _shared_recover(self, attempt, delay) -> bool:
        await asyncio.sleep(delay)
        try:
            result = await asyncio.to_thread(self.backend.recover_session)
        except Exception as exc:  # noqa: BLE001 - reported, the next decision counts it
            self.emit("shared_openwam_recovery_failed", {"attempt": attempt, "error": type(exc).__name__,
                                                        "message": str(exc)[:400], "native_step": self.gate.step})
            return False
        self.emit("shared_openwam_recovered", {"attempt": attempt, **(result or {}), "native_step": self.gate.step})
        return True

    def _shared_failed(self, request_id, error, timeout_s) -> None:
        self.emit("shared_openwam_failure", {"request_id": request_id, "error": error, "timeout_s": timeout_s,
                                             "replayed": False,
                                             "retries": getattr(self.review, "transport_retries", 0)})

    async def _shared_recovery_hold(self, why):
        """One hold row while the shared session is recovered: a harness packet of its own (no candidate), closed as
        soon as its row is admitted so the next call infers afresh."""
        state = self.review
        request_id = uuid.uuid4().hex
        state.candidate, state.candidate_id, state.observation_id = [], uuid.uuid4().hex, uuid.uuid4().hex
        self.observation_id = state.observation_id
        state.packet = {"request_id": request_id, "decision": None, "observation_id": state.observation_id,
                        "candidate_id": state.candidate_id, "native_step": self.gate.step, "recovery": True}
        state.images, state.started = None, time.monotonic()
        state.finished[request_id] = "abandoned"
        return await self._review_harness("hold", f"shared OpenWAM session recovering: {why}")

    def _general_tool(self):
        from .teacher import runtime_tool
        return runtime_tool(self)

    def _general_description(self):
        """review.profile general: this episode's official detailed description, resolved once and recorded."""
        if getattr(self, "general_description", None) is None:
            from .general import task_text
            self.general_description = task_text.resolve(self.cfg, getattr(self, "general_extras", None))
            # the text itself is recorded: what this episode's model was given, word for word
            self.emit("general_task_text", {**self.general_description,
                                            "characters": len(self.general_description["text"])})
        return self.general_description

    async def _review_wake(self, request_id, truncated, spatial=None, *, refresh_packet=None):
        """Show the current candidate and last committed memory; never trigger perception here."""
        state = self.review
        decision = state.decision if refresh_packet is None else refresh_packet['decision']
        valid = state.candidate
        observed = self.observation["state"]
        scene_snapshot = None
        if self.stmem is not None:
            from .context.memory_routes import memory_access
            from .context.scene_images import materialize_scene_frame
            manifest = await memory_access(self).read_scene_frame(now=self._packet_sim_time())
            scene_snapshot = manifest.get('snapshot') if manifest else None
            scene = materialize_scene_frame(manifest,
                output_directory=self.output / 'teacher' / 'scene-images',
                k=self.cfg['review']['teacher'].get('image_downsample_k', 4), limit=3) if manifest else {'images': []}
            images, meta = scene.pop('_image_items', []), scene['images']
        else:
            images, meta = self._review_images(decision)
        packet = {"request_id": request_id, "decision": decision, "observation_id": state.observation_id,
                  "candidate_id": state.candidate_id, "native_step": self.gate.step,
                  "max_episode_steps": self.cfg["native_step_limit"],
                  "remaining_steps": self.cfg["native_step_limit"] - self.gate.step,
                  "sim_time_s": self._packet_sim_time(),
                  "instruction": self.observation.get("instruction", self.observation.get("task_instruction")),
                  **self.method.packet_state(valid, observed, truncated),
                  "previous_result": state.previous, "counters": dict(state.counters),
                  "task_started": any(v > 0 for k,v in state.counters.items() if k.endswith("_steps") and k != "hold_steps"),
                  "images": meta}
        # The gen72 Review's packet carries neither, unless review opts into the setting behind it.
        plain_review = self.cfg["mode"] == "review"
        if not plain_review or "finish_reserve" in self.cfg["review"]:
            packet["finish_budget"] = self.method.finish_budget(observed, packet["remaining_steps"])
        if not plain_review or self.cfg["review"].get("student_subgoal", False):
            packet["student_instruction"] = copy.deepcopy(getattr(self, "student_instruction", None))
        if self.cfg.get('mode') == 'planner':
            packet['planner'] = {'owner': 'primary_llm', 'wam_status': 'not_queried',
                                 'query_executes_motion': False}
            packet['student_instruction'] = None
            if self.cfg.get('active_view') is not None:
                from .active_view import observation_result
                packet['active_view'] = {'execution':'bounded_eef_not_collision_certified',
                    'remaining_motion_steps':self.cfg['active_view']['episode_motion_steps']-getattr(self,'view_motion_reserved',0)}
                result = observation_result(self)
                if result is not None:
                    packet['active_view']['last_result'] = result
        if scene_snapshot:
            packet['scene_frame']={'frame_id':scene_snapshot['frame_id'],
                'sim_time':scene_snapshot['sim_time'],'images':meta,
                **({'missing_images':scene['missing_images']} if scene.get('missing_images') else {})}
        first_live = self.replay is not None and not self.replay.handed_over
        if first_live:
            # The teacher's conversation starts here: the first-packet context goes with this packet, the original's
            # original packets left unexecuted (abandoned
            # ones at the boundary) reach the guard first.
            self.replay.handed_over = True
            for entry in self.replay.remaining_packets():
                if self.guard is not None:
                    self.guard.at_packet(entry["packet"])
                state.decision = entry["decision"] + 1
            packet["decision"] = state.decision
            self.emit("review_replay_handover", {"request_id": request_id, "native_step": self.gate.step,
                                                 "decision": state.decision, **self.replay.summary()})
        if getattr(self, "general", None) is not None:
            # The only task text: the official detailed description, on the first packet. The base policy's short
            # instruction is not shown; no task context, notes or protocol exists under the profile.
            del packet["instruction"]
            # No step limit under the profile: the packet keeps the harness's own count (native_step) and loses the two
            # fields that would tell the model how many steps the environment allows.
            del packet["max_episode_steps"], packet["remaining_steps"]
            if state.decision == 0:
                packet["task_description"] = self._general_description()["text"]
        elif state.decision == 0 or first_live:
            from .teacher import task_context
            context = task_context(self.cfg["review"].get("task"), self.contract.benchmark, review=plain_review)
            if context is not None:
                packet["task_context"] = context
            if self.notes is not None:
                # G7: the store's notes for this task (scope review.notes_store.scope), on the first packet only.
                packet["task_notes"] = self._task_notes()
        if self.takeover is not None:
            # on_stall: why the teacher has control, and what OpenWAM did alone since the teacher's last packet.
            handover = self.takeover.handovers[-1]
            packet["takeover"] = {"reason": handover["reason"], "since_native_step": handover["native_step"],
                                  "teacher_decisions_left": self.takeover.cfg["max_teacher_decisions"]
                                  - self.takeover.decisions - 1,
                                  "openwam_alone_since_last_packet": dict(state.auto)}
            if "evidence" in handover:
                packet["takeover"]["evidence"] = handover["evidence"]
            state.auto.update(chunks=0, steps=0)
            self.takeover.packet()
        packet = plain(packet)
        if (self.cfg["review"].get("task_protocol") or self.cfg.get("stmem", {}).get("task_protocol")) == "press_by_number-public-v1":
            from .task_specs import PRESS_TASK_SPEC
            packet["task_spec"] = copy.deepcopy(PRESS_TASK_SPEC)
        if self.stmem is not None:
            spatial = copy.deepcopy(self.latest_spatial_context or self.stmem.last_context)
            from .context.config import stmem_settings
            projection = stmem_settings(self)
            if projection.get("context_max_entities"):
                from .context.memory_context import spatial_context
                spatial = spatial_context(spatial, max_entities=projection["context_max_entities"],
                    max_chars=projection["context_max_chars"])
            # Dictionary insertion order makes the spatial snapshot precede the
            # decision context in every model-visible packet.
            packet = {"spatial_context": spatial, **packet}
        if self.cfg.get("semmem"):
            from .memory.task_tree_runtime import ensure_tree
            ensure_tree(self, packet)
        if self.guard is not None:
            # What the guard holds the teacher to at this packet; shown to it only when the guard is enforced.
            if self.cfg.get('mode') == 'planner':
                if refresh_packet is None:
                    self.planner_guard_base = copy.deepcopy(self.guard)
                else:
                    self.guard = copy.deepcopy(self.planner_guard_base)
            status = self.guard.at_packet(packet)
            if self.guard.enforce:
                packet["review_guard"] = status
        if self.sim_truth is not None:
            # The simulator's truth at this packet's state (the last acknowledged step's post-step read): recorded and
            # handed to the truth triggers, never put into the packet itself.
            self.emit("sim_truth", {"request_id": request_id, "decision": state.decision, "native_step": self.gate.step,
                                    "truth": self.sim_truth_latest})
            if self.rescue_auto is not None:
                self.rescue_auto.at_packet(packet, self.sim_truth_latest)
            if self.takeover_program is not None:
                self.takeover_program.at_packet(packet, self.sim_truth_latest)
            from .rescue_locate import prime_once
            prime_once(self)  # L3G-r1: the perception locate's first look on the first observation (nothing for other providers)
        elif getattr(self, "general", None) is None and (self.cfg.get("review") or {}).get("rescue_skills"):
            # no truth read here (observed_only without review.sim_truth): a locate block that names its first look still gets it
            from .rescue_locate import prime_once
            prime_once(self, named_only=True)
        memory = getattr(self, "memory", None)
        if memory is not None:
            memory.observe(packet, self.observation)
        if self.cfg.get('stmem'):
            from .context.data_fetcher import bind_decision
            await bind_decision(self, packet)
        directory = self.output / "teacher" / "packets"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / (f"{decision:04d}.json" if refresh_packet is None else
                            f"{decision:04d}-observation-{self.planner_observation_sequence}.json")
        path.write_bytes(encoded(packet))
        if refresh_packet is not None:
            refresh_packet.clear()
            refresh_packet.update(packet)
            state.images = images
            self.emit('planner_observation_refreshed', {'request_id': request_id,
                      'native_step': self.gate.step, 'artifact': str(path.relative_to(self.output))})
            return
        state.packet, state.images, state.started = packet, images, time.monotonic()
        state.decision += 1
        self.emit("teacher_packet", {"request_id": request_id, "decision": packet["decision"],
                                     "native_step": self.gate.step, "sha256": digest(packet),
                                     "artifact": str(path.relative_to(self.output)),
                                     "candidate_rows": len(valid), "candidate_sha256": digest(valid)})
        from .teacher import TEACHER_WAKE
        await self.client.call("event/emit", {"kind": TEACHER_WAKE, "payload": {
            "request_id": request_id, "observation_id": state.observation_id, "packet_sha256": digest(packet)},
            "collapse_key": "teacher_packet"})

    def review_guard_refusal(self, packet, decision, assessment, exempt=()):
        """The review guard's refusal of a validated teacher decision for this packet (oeh_policy.review_guard), or
        None. A refusal is recorded either way; in shadow mode (enforce false) the decision goes on unchanged.
        ``exempt``: guard rules this decision is not held to (a program rescue cell's rows, oeh_policy.rescue_auto)."""
        if self.guard is None:
            return None
        guard_decision = decision
        if decision["mode"] == "observe":
            # Expose the approved endpoint to the same cumulative wrist/bounds
            # checks as EEF corrections, without changing the observation intent.
            target = self.view_plans[decision["plan_id"]]["target"]
            guard_decision = {**decision, "target": {
                arm: {"position": pose[:3], "quaternion_wxyz": pose[3:]}
                for arm, pose in target.items()}}
        if decision['mode'] == 'code':
            from .planner_code import guard_decisions
            found = None
            for waypoint in guard_decisions(decision, packet):
                found = self.guard.check(packet['request_id'], waypoint, assessment)
                if found is not None:
                    break
        else:
            found = self.guard.check(packet["request_id"], guard_decision, assessment, exempt)
        if found is None:
            return None
        rule, reason = found
        self.emit("review_guard", {"request_id": packet["request_id"], "rule": rule, "mode": decision["mode"],
                                   "steps": decision["steps"], "enforced": self.guard.enforce, "reason": reason,
                                   "native_step": self.gate.step})
        return reason if self.guard.enforce else None

    def _review_images(self, decision):
        """The contract's views as the teacher sees them (downscaled PNG, like the paper's 480 px previews), saved
        beside the packet so the model-visible input can be reconstructed from the attempt."""
        from .teacher import image_items
        directory = self.output / "teacher" / "packets"
        directory.mkdir(parents=True, exist_ok=True)
        views = self.contract.review_views(self.observation)
        if tuple(views) != tuple(self.contract.review_cameras):  # the teacher's first text names this many views
            raise RuntimeError(f"review views {list(views)} differ from the contract's "
                               f"{list(self.contract.review_cameras)}")
        teacher = self.cfg["review"]["teacher"]
        return image_items(views, teacher["image_max_edge"], directory, f"{decision:04d}",
                           downsample_k=teacher.get("image_downsample_k", 1))

    async def _review_replay_step(self):
        """One recorded decision of the replay prefix (oeh_policy.review_replay), executed as a harness action: the
        original packets up to its own are accounted for (the guard, the decision index), then its rows go through
        the fast brain, kernel admission and the gate as a hold or fallback would."""
        state, replay = self.review, self.replay
        entry, segment = replay.next_unit()
        for fed in replay.packets_to_feed(entry):
            if self.guard is not None:
                self.guard.at_packet(fed["packet"])
            state.decision = fed["decision"] + 1
            self.emit("review_replay_packet", {"request_id": fed["request_id"], "decision": fed["decision"],
                                               "native_step": fed["native_step"]})
        request_id = entry["request_id"]
        state.candidate = copy.deepcopy(segment["rows"])
        state.candidate_id = uuid.uuid4().hex
        state.observation_id = self.observation_id = uuid.uuid4().hex
        state.packet = {"request_id": request_id, "decision": entry["decision"], "observation_id": state.observation_id,
                        "candidate_id": state.candidate_id, "native_step": self.gate.step, "replay": True}
        state.images, state.started = None, time.monotonic()
        mode = "hold" if segment["kind"] == "hold" else "student"
        self.emit("review_replay", {"request_id": request_id, "decision": entry["decision"], "kind": segment["kind"],
                                    "source": segment["source"], "mode": segment["intent"]["mode"],
                                    "steps": len(segment["rows"]), "native_step": self.gate.step})
        replay.current = (request_id, segment)
        rows = await self._review_harness_propose(
            {"observation_id": state.observation_id, "candidate_id": state.candidate_id, "mode": mode,
             "steps": len(segment["rows"]), "reason": f"replay prefix: original decision {entry['decision']} "
                                                       f"({segment['source']} {segment['intent']['mode']})"},
            "replay", f"recorded rows of decision {entry['decision']}")
        state.packet = None  # a replayed hold leaves no packet behind
        return rows

    async def _review_harness(self, kind, reason):
        """A harness action proposed by the deterministic fast brain: one hold row, or the fallback student chunk."""
        state = self.review
        if self.cfg.get('mode') == 'planner' and kind in ('fallback', 'auto'):
            # Never turn a missing LLM decision into autonomous WAM execution.
            self.gate.stop('planner_teacher_failed')
            raise RuntimeError('planner teacher failed; no automatic WAM fallback: ' + reason)
        if self.turn_ended is not None and not self.turn_ended.done():
            await asyncio.wait_for(asyncio.shield(self.turn_ended), self.cfg["decision_seconds"])
        if kind in ("fallback", "auto") and (getattr(self, "task_tree", None) is not None or
                getattr(self, "context_recovery_pending", False)):
            kind = "hold"  # Automatic motion cannot bypass a leaf binding or pending memory recovery.
        if (kind in ("fallback", "auto") and getattr(self, "rescue_unknown_request", None) is not None
                and state.packet is not None and state.packet["request_id"] == self.rescue_unknown_request):
            # A rescue primitive's delivery is unknown: this packet's chunk is not executed. Hold; the next call infers
            # a fresh one on the latest observation (oeh_policy.review_rescue_cell).
            kind = "hold"
            state.finished[state.packet["request_id"]] = "abandoned"
            self.emit("review_packet_abandoned", {"request_id": state.packet["request_id"], "reason": reason,
                                                  "cause": "rescue_delivery_unknown"})
        if kind in ("fallback", "auto") and not state.candidate:
            kind = "hold"  # no admissible student rows: hold, and the next call takes a fresh proposal
            state.finished[state.packet["request_id"]] = "abandoned"
            self.emit("review_packet_abandoned", {"request_id": state.packet["request_id"], "reason": reason})
        student_cap = self.method.limits["student_max_steps"]
        params = {"observation_id": state.observation_id, "candidate_id": state.candidate_id,
                  "mode": "hold" if kind == "hold" else "student",
                  "steps": 1 if kind == "hold" else min(len(state.candidate), student_cap),
                  "reason": f"harness {kind}: {reason}"}
        return await self._review_harness_propose(params, kind, reason)

    def _hold_accounting(self, reason) -> dict:
        """What a hold row is waiting for, for the Codex damage rule (2026-11-03): a teacher decision during the
        call's first attempt, the same during its retry phase (the client's retry_state is set while an attempt
        failed and the next backs off or runs), the shared OpenWAM session being recovered, or something else."""
        state = self.review
        if reason.startswith("shared OpenWAM session recovering"):
            state.holds_shared_recovery += 1
            return {"cause": "shared_openwam_recovery", "retry_phase": False}
        if "teacher decision not ready" not in reason:
            return {"cause": "other", "retry_phase": False}
        client = getattr(getattr(self, "teacher", None), "client", None)
        retry = getattr(client, "retry_state", None)
        if retry:
            state.holds_retry_phase += 1
            return {"cause": "teacher_wait", "retry_phase": True, "retry_attempt": retry.get("attempt"),
                    "retry_why": retry.get("why"), "retry_s": round(time.monotonic() - retry["since"], 3)}
        state.holds_first_attempt += 1
        return {"cause": "teacher_wait", "retry_phase": False}

    async def _review_harness_propose(self, params, kind, reason):
        """The fast brain proposes ``params`` as this call's harness action; the rows it executes come back."""
        state = self.review
        self.emit("review_harness_action", {"kind": kind, "request_id": state.packet["request_id"] if state.packet
                                            else None, "reason": reason, "native_step": self.gate.step,
                                            **(Runtime._hold_accounting(self, reason) if kind == "hold" else {})})
        loop = asyncio.get_running_loop()
        self.fast_request = params
        self.active = "fast"
        self.observation_id = state.observation_id
        self.ready = loop.create_future()
        self.turn_ended = loop.create_future()
        self.decision_budget = self.cfg["decision_seconds"]
        self.decision_deadline = self.gate.bound_deadline(time.monotonic() + self.decision_budget)
        await self.client.call("event/emit", {"kind": FAST_TICK, "payload": {
            "observation_id": state.observation_id, "native_step": self.gate.step}, "collapse_key": "policy_tick"})
        try:
            rows = await asyncio.wait_for(asyncio.shield(self.ready), max(0, self.decision_deadline - time.monotonic()))
        except BaseException:
            self.gate.stop("harness_action_failed")
            raise
        finally:
            self.fast_request = None
        if state.packet is not None and state.packet["request_id"] in state.finished:
            state.packet = None  # an abandoned packet: the next call infers a fresh proposal
        self.calls += 1
        return rows

    async def _fall_back(self, failure):
        """A slow decision ended before anything reached the gate (reviewer M1): record why, then decide fast on
        the same observation. It counted against max_calls; the gate keeps running."""
        self.slow_outcome = "no_action" if failure.kind == "slow_decision_no_action" else "failed"
        self.emit(failure.kind, {**failure.evidence, "native_step": self.gate.step, "slow_calls": self.slow_calls})
        decision = self.cfg["decision_seconds"]
        # The slow turn, and any intent it already made, must be over before the fast path decides.
        try:
            await asyncio.wait_for(asyncio.shield(self.turn_ended), decision)
        except asyncio.TimeoutError:
            self.gate.stop("slow_turn_did_not_end")
            raise RuntimeError("slow brain turn did not end after a failed decision") from None
        if self.executing is not None and (await asyncio.wait({self.executing}, timeout=decision))[1]:
            self.gate.stop("slow_intent_did_not_end")
            raise RuntimeError("slow intent still executing after a failed decision")
        if self.gate.stopped or self.gate.pending is not None:
            raise RuntimeError("observation or execution lifecycle is not ready")
        if self.gate.deadline is not None and time.monotonic() >= self.gate.deadline:
            self.gate.stop("budget_exhausted")
            raise RuntimeError("episode budget exhausted")
        # The failed decision leaves nothing behind: a subgoal its `vla` intent set is void, exactly as right
        # after the escalation began (the contract's `escalated` hook; LIBERO keeps subgoals across decisions),
        # and the backend decides on the observation the fast path would have used.
        self.contract.escalated(self)
        model_input = self.contract.model_observation(self, self.observation)
        if self.backend_input_sha256 != observation_digest(model_input):
            await asyncio.to_thread(self.backend.update_obs, copy.deepcopy(model_input))
            self.backend_input_sha256 = observation_digest(model_input)
        try:
            return await self._decide("fast", None)
        except FastRefused:
            # One escalation per native decision keeps the call bounded: a refused chunk after a failed
            # escalation ends the episode, as a refused chunk without budget does.
            self.gate.stop("fast_rejected_after_failed_escalation")
            raise RuntimeError("fast chunk refused after a failed escalation") from None

    async def _decide(self, active, reason):
        if self.cfg["mode"] == "hybrid" and active == "fast" and self.active == "slow":
            self.emit("return_to_fast", {"native_step": self.gate.step, "after": self.slow_outcome})
        self.active = active
        self.calls += 1
        if active == "slow" and self.cfg["mode"] == "hybrid":
            self.slow_calls += 1
            self.slow_outcome = self.slow_error = self.slow_refusal = None
            self.escalation.escalated(self.gate.step)
            self.emit("escalation", {"reason": reason, "native_step": self.gate.step,
                                     "sim_time_s": self.escalation.sim_time(self.gate.step),
                                     "slow_calls": self.slow_calls})
        self.observation_id = uuid.uuid4().hex
        self.emit("decision_observation", {"observation_id": self.observation_id,
                  "sha256": observation_digest(self.observation), "native_step": self.gate.step,
                  "brain": active})
        self.consumed = False
        self.ready = asyncio.get_running_loop().create_future()
        self.turn_ended = asyncio.get_running_loop().create_future()
        # The episode's first decision pays the model's warm-up (optional frozen first_decision_seconds).
        self.decision_budget = (self.cfg.get("first_decision_seconds", self.cfg["decision_seconds"])
                                if self.calls == 1 else self.cfg["decision_seconds"])
        self.decision_deadline = self.gate.bound_deadline(time.monotonic() + self.decision_budget)
        if self.cfg["mode"] == "hybrid" and active == "fast":
            await self.client.call("event/emit", {"kind": FAST_TICK, "payload": {
                "observation_id": self.observation_id, "native_step": self.gate.step},
                "collapse_key": "policy_tick"})
        else:
            payload = self.camera_payload()
            if reason is not None:
                payload["escalation"] = {"reason": reason,
                                         "sim_time_s": self.escalation.sim_time(self.gate.step)}
                self.contract.escalated(self)
            await self.client.call("event/emit", {"kind": "obs/robot_rgb", "payload": payload,
                                                 "collapse_key": "policy_camera"})
        slow_hybrid = self.cfg["mode"] == "hybrid" and active == "slow"
        try:
            rows = await asyncio.wait_for(asyncio.shield(self.ready),
                                          max(0, self.decision_deadline - time.monotonic()))
        except (FastRefused, SlowFailed):
            raise
        except asyncio.TimeoutError:
            if not slow_hybrid or self.gate.stopped:
                self.gate.stop("decision_failed")
                raise
            if not (self.ready.done() and not self.ready.cancelled() and self.ready.exception() is None):
                if self.gate.pending is not None:
                    self.gate.stop("decision_failed")
                    raise
                raise SlowFailed("no admitted intent before the decision deadline",
                                 model_error=self.slow_error) from None
            rows = self.ready.result()  # accepted at the deadline itself
        except BaseException:
            self.gate.stop("decision_failed")
            raise
        if slow_hybrid:
            self.slow_outcome = "executed"
        return rows

    async def next_action(self):
        """The next native action for loops that submit one action per official call.

        LIBERO's predict and RoboTwin's eval callback ask for exactly one action per
        observation. Rows of a chunk admitted by one decision are served in order across
        later calls; a following row is computed from the newest observation and
        admitted just before its submission. A new decision starts only when the
        chunk is exhausted.
        """
        pending = self.gate.pending
        if pending is None:
            return (await self.get_action())[0]
        if self.gate.stopped or self.gate.inflight is not None or self.observation is None:
            raise RuntimeError("observation or execution lifecycle is not ready")
        if pending["position"] == len(pending["actions"]):
            if pending["follow"] is None or self.observed_step != self.gate.step:
                raise RuntimeError("a following row needs the post-step observation")
            row = pending["follow"](self.observation["state"])
            self.gate.admit(self.contract.validate_action(row, self.cfg["action_limits"]))
        return copy.deepcopy(pending["actions"][pending["position"]])

    async def before_action(self, action):
        if getattr(self, 'closed', False):
            raise RuntimeError('episode is closing; native submission refused')
        Runtime.check_llm_budget(self)
        if self.plugin.disposed.is_set() or self.kernel.returncode is not None:
            self.gate.stop("kernel_or_plugin_disconnected")
            raise RuntimeError("OEH execution authority unavailable")
        # Ask the live kernel on every command, not only when the chunk was made.
        status = await self.client.call("robot/state")
        if getattr(self, 'closed', False):
            raise RuntimeError('episode closed during admission; native submission refused')
        if status.get("fsm") != "ACTING":
            self.gate.stop("kernel_not_ready")
            raise RuntimeError("kernel is not ready for motion")
        return self.gate.before(action)

    async def after_action(self, ticket, action, state, terminal, simulation_clock=None, sim_truth=None):
        if self.stmem is not None:
            await self.update_simulation_clock(simulation_clock)
        safe_state = self.contract.project_state(state)
        self.gate.after(ticket, action, terminal=terminal, observed_state_sha256=digest(safe_state))
        if sim_truth is not None and self.sim_truth is not None:
            # review.sim_truth: the post-step read of the step just acknowledged (oeh_policy.sim_truth).
            self.sim_truth_latest = {"native_step": self.gate.step, **sim_truth}
        from .endpoint_feedback import record_native_receipt
        record_native_receipt(self, action, safe_state)
        self.method.acknowledged(action)
        if self.escalation is not None:
            self.escalation.observe(self.gate.step, *self.contract.motion_features(safe_state, action))
        if self.takeover is not None:
            # Measured arm positions and the raw commanded openings (turn-backs need the raw values).
            self.takeover.observe(self.gate.step, [safe_state[arm + "_ee_pose"][:3] for arm in ("left", "right")],
                                  [float(action[arm + "_ee_joint_state"][0]) for arm in ("left", "right")])

    def _retry_accounting(self) -> dict:
        """Per-episode Codex damage accounting (overseer rule 2026-11-03, corrected 18:5x): damaged when a decision
        was given up (no decision reached the robot) or the teacher was waited for with >= 3 hold rows during retry
        phases. A call that failed once and succeeded on another login in time is not damage; first-attempt holds
        and shared OpenWAM recovery holds never count."""
        state, teacher = self.review, getattr(self, "teacher", None)
        client = getattr(teacher, "client", None)
        failed_calls = int(getattr(teacher, "failed_calls", 0) or 0)
        failed_decisions = len(getattr(state, "failed", {}) or {})
        holds_retry = int(getattr(state, "holds_retry_phase", 0))
        return {"failed_calls": failed_calls, "failed_decisions": failed_decisions,
                "holds_first_attempt": int(getattr(state, "holds_first_attempt", 0)),
                "holds_retry_phase": holds_retry,
                "holds_shared_recovery": int(getattr(state, "holds_shared_recovery", 0)),
                "teacher_timeouts": int(getattr(client, "timeouts", 0) or 0),
                "max_attempt_seconds": round(float(getattr(client, "max_attempt_seconds", 0.0) or 0.0), 3),
                "damage_rule": "failed_decisions >= 1 or holds_retry_phase >= 3",
                "codex_damaged": failed_decisions >= 1 or holds_retry >= RETRY_HOLDS_DAMAGE}

    async def drain_events(self):
        values = copy.deepcopy(self.events[self.drain_cursor:])
        self.drain_cursor = len(self.events)
        return values

    async def close(self, reason="episode_closed"):
        task = getattr(self, "_close_task", None)
        if task is None:
            if self.closed:
                return
            # Admission closes immediately, but all callers must await the same
            # finalization before an endpoint may stop this event loop.
            self.closed = True
            task = self._close_task = asyncio.create_task(Runtime._finish_close(self, reason))
        # A timed-out/cancelled RPC must not cancel another caller's cleanup.
        await asyncio.shield(task)

    async def _finish_close(self, reason):
        if self.review is not None:
            self.review.shutdown = True  # the teacher proposes nothing more
            if self.teacher is not None:
                self.teacher.close()  # a call in flight neither retries nor records after this
                summary = {**self.teacher.summary(), "counters": dict(self.review.counters), "fatal": self.review.fatal,
                           "retry_accounting": Runtime._retry_accounting(self)}
                if self.takeover is not None:
                    summary["takeover"] = self.takeover.summary()
                if self.guard is not None:
                    summary["guard"] = self.guard.summary()
                if self.replay is not None:
                    summary["replay_prefix"] = self.replay.summary()
                if self.rescue_auto is not None:
                    summary["rescue_auto"] = self.rescue_auto.summary()
                self.emit("teacher_summary", summary)
            elif getattr(self.teacher_model_client, "close", None) is not None:
                self.teacher_model_client.close()  # a Codex app-server started by the preflight alone
            elif self.teacher_start is not None:
                from .codex_teacher import discard
                discard(self.teacher_start)  # a start this runtime stopped waiting for (its call timed out)
        # Stop accepting actions first; closure never waits for another model judgment.
        try:
            if self.cfg.get("semmem"):
                from .memory.semmem_lifecycle import close_episode
                close_episode(self, reason)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            self.cleanup_errors.append({"stage": "semmem_closeout", "error": type(exc).__name__})
            self.emit("cleanup_failure", self.cleanup_errors[-1])
        if self.gate.pending is None and self.turn_ended and not self.turn_ended.done():
            try:
                await asyncio.wait_for(asyncio.shield(self.turn_ended), 2)
            except asyncio.TimeoutError:
                pass
        self.gate.stop(reason)
        if self.executing is not None:
            self.executing.cancel()
            await asyncio.gather(self.executing, return_exceptions=True)
        async def cleanup(label, operation):
            try:
                await asyncio.wait_for(operation, 2)
            except Exception as exc:
                self.cleanup_errors.append({"stage": label, "error": type(exc).__name__})
                self.emit("cleanup_failure", self.cleanup_errors[-1])
        if self.stmem is not None:
            await cleanup("stmem_close", self.stmem.close())
        if self.fast:
            await cleanup("brain_detach", self.fast.detach())
        if self.teacher:
            await cleanup("teacher_detach", self.teacher.detach())
        if self.plugin:
            await cleanup("plugin_unregister", self.plugin.unregister())
        for client in (self.brain_client, self.teacher_client, self.client, self.watcher):
            if client:
                await cleanup("client_close", client.close())
        if self.kernel and self.kernel.returncode is None:
            try:
                self.kernel.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass
            try:
                await asyncio.wait_for(self.kernel.wait(), 5)
            except asyncio.TimeoutError:
                self.kernel.kill()
                await self.kernel.wait()
        if self.kernel_log:
            self.kernel_log.close()
        if self.short_socket:
            self.short_socket.cleanup()
        if self.teacher_relayed is not None:
            # The prestarted app-server the lane adopted: the lane's close (above) already ended its relay, which
            # stops it; this is for a kernel that never took it. Not before the kernel stops, so that a call still
            # in flight sees the client closed first, as on the python channel, not the app-server gone.
            self.teacher_relayed.close()
            self.teacher_relay_dir.cleanup()
        if getattr(self,"llm_budget",None) is not None:
            self.emit("llm_token_budget_summary",self.llm_budget.status())
        self.emit("attempt_closed", {"reason": reason, "native_steps": self.gate.step,
                                    "wall_seconds": time.monotonic() - self.started,
                                    "native_outcome": "owned_by_evaluator"})
        self.sealed = True
        inventory = {str(p.relative_to(self.output)): file_digest(p)
                     for p in sorted(self.output.rglob("*")) if p.is_file() and p.name != "seal.json"}
        (self.output / "seal.json").write_bytes(encoded({"files": inventory, "sha256": digest(inventory)}))
