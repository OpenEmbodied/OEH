"""Native-brain-selected VLA intents; Python never submits a brain proposal.

The Rust brain chooses the subgoal and execution prefix. This motion capability
converts that intent into a checkpoint-backed joint chunk and executes only after
kernel admission. It cannot choose the next intent or declare native success.
"""
from __future__ import annotations

import asyncio
import time
import uuid
from dataclasses import dataclass

import numpy as np

from .contracts import ActionChunk
from .plugin import VLAPlugin, VLAExecutionError
from .trajectory import CAMERAS

NATIVE_CAPABILITY = "arx_x5_vla_act"
NATIVE_EVENT = "obs/robot_rgb"
INTENT_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "observation_id": {"type": "string", "description": "Exact current camera observation ID"},
        "subgoal": {"type": "string", "minLength": 1, "maxLength": 512,
                    "description": "Robot task or short next subgoal for the VLA policy"},
        "execute_steps": {"type": "integer", "minimum": 1, "maximum": 50,
                          "description": "Prefix of the 50-step VLA prediction to execute before observing again"},
    },
    "required": ["observation_id", "subgoal", "execute_steps"],
}


@dataclass(frozen=True)
class DecisionObservation:
    observation_id: str
    step_id: int
    epoch: int
    deadline: float
    policy_input: dict


class NativeActionPlugin(VLAPlugin):
    def __init__(self, executor, policy, writer, *, on_proposal, on_result,
                 decision_timeout_s=300, clock=time.monotonic):
        super().__init__(executor, name="oeh-native-vla-arx-x5")
        if not 0 < decision_timeout_s < float("inf"):
            raise ValueError("finite positive decision timeout required")
        self.policy = policy
        self.writer = writer
        self.on_proposal = on_proposal
        self.on_result = on_result
        self.timeout = decision_timeout_s
        self.clock = clock
        self.current = None
        self.active = False
        self._intent_task = None
        self.chunk_seq = 0
        self.consumed = set()
        self.capability(NATIVE_CAPABILITY, "motion", "high", INTENT_SCHEMA)(self.act)

    async def quiesce(self):
        """Settle the intent's archive writes before the supervisor seals an episode.

        Cancelling to_thread cannot interrupt the policy's synchronous request.
        It does detach its reply from this intent, which can no longer execute.
        """
        self.last_stop_ack = await self.executor.cancel()
        task = self._intent_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        return self.last_stop_ack

    async def unregister(self):
        await self.quiesce()
        await super().unregister()

    def observe(self, observation):
        if self.active:
            raise RuntimeError("cannot replace an observation during an admitted decision")
        if observation.get("episode_id") != self.executor.episode_id:
            raise ValueError("camera observation belongs to another episode")
        step = observation["step_id"]
        self.executor.observe(step)
        # Copy allowlisted model inputs; evaluator/object fields never enter this snapshot.
        value = {key: np.asarray(observation[key]).copy() for key in CAMERAS}
        value.update(states=np.asarray(observation["states"]).copy(), instruction=observation["instruction"])
        self.current = DecisionObservation(uuid.uuid4().hex, step, self.executor.epoch,
                                           self.clock() + self.timeout, value)
        return self.current

    async def act(self, params, ctx):
        if self.active:
            raise RuntimeError("native VLA decision already active")
        if not isinstance(params, dict) or set(params) != set(INTENT_SCHEMA["required"]):
            raise ValueError("exact intent fields required")
        obs = self.current
        if obs is None or params["observation_id"] != obs.observation_id or obs.observation_id in self.consumed:
            raise ValueError("unknown, stale or consumed observation")
        if obs.epoch != self.executor.epoch or self.clock() >= obs.deadline:
            raise ValueError("observation expired or reset")
        subgoal, prefix = params["subgoal"], params["execute_steps"]
        if not isinstance(subgoal, str) or not subgoal.strip() or len(subgoal) > 512:
            raise ValueError("bounded nonempty subgoal required")
        if type(prefix) is not int or not 1 <= prefix <= 50:
            raise ValueError("execute_steps must be an integer in [1,50]")
        if self.disposed.is_set() or ctx.cancelled.is_set():
            raise RuntimeError("native decision unavailable or cancelled")
        self.active = True
        self._intent_task = asyncio.current_task()
        self.consumed.add(obs.observation_id)
        lease = asyncio.create_task(self._hold_lease(ctx))
        try:
            self.writer.append_event(event_type="native_brain_intent",
                payload={"capability": NATIVE_CAPABILITY, "params": params,
                         "trace_id": ctx.trace_id, "exec_id": ctx.exec_id,
                         "observation_seq": obs.step_id, "epoch": obs.epoch}, timestamp_ns=time.time_ns())
            inputs = dict(obs.policy_input, instruction=subgoal)
            raw, inference_s = await asyncio.to_thread(self.policy.infer, inputs)
            if ctx.cancelled.is_set() or self.disposed.is_set() or self.clock() >= obs.deadline:
                raise RuntimeError("decision cancelled or expired during inference")
            if self.current is not obs or self.executor.epoch != obs.epoch:
                raise RuntimeError("observation changed during inference")
            raw = np.asarray(raw)
            if raw.shape != (50, 14) or not np.isfinite(raw).all():
                raise ValueError("invalid VLA response")
            governed = raw.copy()
            governed[:, [6, 13]] = np.clip(governed[:, [6, 13]], 0, 1)
            governed = governed.astype(np.float32)
            chunk = ActionChunk(self.executor.episode_id, obs.epoch, obs.step_id, self.chunk_seq,
                self.executor.action_space.action_space_id, self.executor.model_id, obs.deadline,
                tuple(map(tuple, governed.tolist())), prefix)
            archive = chunk.to_dict()
            archive.update(actions=raw, native_intent=params, native_trace_id=ctx.trace_id,
                           transform="gripper clip then float32 transport", inference_s=inference_s)
            proposal_id = self.writer.append_proposal(archive)
            self.on_proposal(raw, proposal_id)
            self.chunk_seq += 1
            result = await self.executor.execute(chunk, cancelled=ctx.cancelled)
            if result.stop_ack is not None:
                self.last_stop_ack = result.stop_ack
            evidence = {"intent": params, "trace_id": ctx.trace_id, "exec_id": ctx.exec_id,
                        "archive_proposal_id": proposal_id, "inference_s": inference_s,
                        "result": result.to_dict()}
            self.on_result(evidence)
            if result.status not in ("completed", "terminal"):
                raise VLAExecutionError(result)
            return result.to_dict()
        except BaseException as exc:
            self.last_stop_ack = await self.executor.cancel()
            self.writer.append_event(event_type="native_intent_error",
                payload={"error": repr(exc), "observation_id": obs.observation_id,
                         "stop_ack": self.last_stop_ack.to_dict()}, timestamp_ns=time.time_ns())
            raise
        finally:
            lease.cancel()
            await asyncio.gather(lease, return_exceptions=True)
            self.active = False
            self._intent_task = None
