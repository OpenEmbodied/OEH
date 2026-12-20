"""Keep XPolicyLab's official loop; guard its sole native submission boundary.

This requires the companion Model methods before_action/after_action. The generic
OEH Eval external wrapper alone cannot hold and acknowledge OEH execution leases.
"""
from __future__ import annotations

import os
from pathlib import Path
import threading

from .contracts import CAMERAS, plain, project_state


class NativeTerminal(Exception):
    """Kept for callers that catch it; the gateway never ends an episode itself (the official loop does)."""


# Runtime events cross to the sidecar once per OpenWAM chunk. A single drain at the end of a 564- and a 1056-step
# RoboDojo episode (2026-09-25, finding L13) reset the policy server connection while the reply was sent; the
# exception then took the native result with it and the attempts sealed aborted.
DRAIN_EVERY_STEPS = 32
# The cleanup calls after the official episode (the last step's acknowledgement, close_episode, the final drain) are
# OEH's alone; direct makes none. A policy server that crashed there left XPolicyLab's client reconnecting for about
# 900 s, past the evaluator's 600 s watch, so RoboDojo never wrote the episode's native result (harness audit
# 2026-10-02, ATTR-1). Each call now gets this long; a call that does not return is abandoned on its daemon thread, the
# rest are skipped (the client is still busy with it), and the sidecar says so.
CLEANUP_SECONDS = 60.0
# Written by this gateway alone when the official loop has ended its episode; the runtime's drained events may not use
# it, so the evaluator can tell "the episode ended, then cleanup lost the result" from a run that never finished.
EPISODE_ENDED = "official_episode_ended"
RESERVED_KINDS = frozenset({EPISODE_ENDED})


class _Cleanup:
    """Runs each cleanup call with a time limit and records every failure in the sidecar; never raises."""

    def __init__(self, log, seconds=None):
        self.log, self.seconds, self.hung = log, CLEANUP_SECONDS if seconds is None else seconds, None

    def gated(self, log):
        """The log a cleanup call writes through: once a call is abandoned, its thread's late rows are dropped, so they
        cannot interleave with the rows written after it."""
        cleanup = self

        class Gated:
            def __getattr__(self, key):
                return getattr(log, key)

            def append(self, kind, payload):
                if cleanup.hung is None:
                    log.append(kind, payload)

        return Gated()

    def run(self, stage, call):
        if self.hung is not None:
            self.log.append("cleanup_failure", {"stage": stage, "error": "skipped",
                                                "detail": f"{self.hung} did not return"})
            return
        failure = []
        done = threading.Event()

        def target():
            try:
                call()
            except BaseException as exc:  # noqa: BLE001 - recorded, never raised: the native result comes first
                failure.append(type(exc).__name__)
            finally:
                done.set()

        threading.Thread(target=target, daemon=True, name=f"oeh-cleanup-{stage}").start()
        if not done.wait(self.seconds):
            self.hung = stage
            self.log.append("cleanup_failure", {"stage": stage, "error": "timeout", "seconds": self.seconds})
        elif failure:
            self.log.append("cleanup_failure", {"stage": stage, "error": failure[0]})


class NativeGateway:
    """RoboDojo's task environment as the official episode sees it; every native submission goes through OEH.

    The official loop (XPolicyLab deploy.py) drives the environment in its own order: take_action for every row of a
    chunk, get_obs between rows and before the next chunk, is_episode_end only between chunks. RoboDojo's
    is_episode_end is not a query (ee67a14 eval_env.py: it scores the reward, sets the end and success flags and
    renders a last frame when they change), so calling it at every step would judge a mid-chunk success the direct
    condition never sees. This gateway adds no environment call: it never calls is_episode_end, the receipt of a
    native step is sent when the official loop reads the next observation (that step's post-step state), and the
    episode's last step is acknowledged by `finish()` once the loop has ended.
    """

    def __init__(self, env, client, log, *, drain_every=DRAIN_EVERY_STEPS, stmem_calibration=False, truth=None,
                 general_observation=frozenset()):
        self.env, self.client, self.log = env, client, log
        # review.profile general: which of "extra_info" / "camera_parameters" / "joint_state" the spec permits
        # (general.observation)
        self.general_observation = frozenset(general_observation)
        self.truth = truth  # review.sim_truth's probe (oeh_policy.sim_truth.SimTruthProbe), None without the key
        self.submitted = None  # (ticket, action) of the last native step until its post-step observation
        self.drain_every = drain_every
        self.acknowledged = 0
        self.submissions = 0
        self.stmem_calibration = stmem_calibration
        # OEH_ACK_HEAD_FRAME=1 (the WallX level's launch environment), else the selected backend row's capability
        # per_step_head_frame. The rule is oeh_policy.backends.per_step_head_frame; this gateway only asks it.
        self.head_frame = backend_head_frame()
        from .robodojo_clock import RoboDojoClock
        self.memory_clock = RoboDojoClock(env) if stmem_calibration else None

    def __getattr__(self, key):
        if self.__dict__.get("general_observation"):
            # review.profile general: the official loop is given the official interface's calls and nothing else of the
            # environment object (no step limit, executed count, task configuration, layout or seed).
            from .general.profile import OFFICIAL_ENV_CALLS
            if key not in OFFICIAL_ENV_CALLS:
                raise AttributeError(f"the general profile asks the environment only for {list(OFFICIAL_ENV_CALLS)}, not {key}")
        return getattr(self.env, key)

    def _acknowledge(self, obs):
        ticket, action = self.submitted
        self.submitted = None
        acknowledgement = {"ticket": ticket, "action": action, "state": project_state(obs["state"]), "terminal": False,
                           **({"simulation_clock": obs["simulation_clock"]} if self.memory_clock else {})}
        if self.head_frame:
            # Per-step head image for a backend that keeps its own frame memory (OEH_ACK_HEAD_FRAME=1, WallX; or the
            # capability per_step_head_frame).
            acknowledgement["head_frame"] = obs["vision"]["cam_head"]["color"]
        if self.truth is not None:
            # The simulator's truth after this step, for the runtime's record and triggers only (never an observation).
            acknowledgement["sim_truth"] = self.truth.safe_read()
        self.client.call(func_name="after_action", obs=acknowledgement)
        self.acknowledged += 1
        if self.drain_every and self.acknowledged % self.drain_every == 0:
            # Evidence transfer, not control: a failed periodic drain must not end the episode (review 2026-09-28,
            # e9). The row makes the evaluator flag the attempt's evidence; the runtime's own events keep the rest.
            try:
                self.drain()
            except Exception as exc:
                self.log.append("cleanup_failure", {"stage": "periodic_drain", "error": type(exc).__name__})

    def drain(self):
        """Append the runtime's events since the last drain to the sidecar, in the runtime's order."""
        for event in self.client.call(func_name="drain_events"):
            if event["kind"] in RESERVED_KINDS:
                raise ValueError(f"the policy runtime sent an event of reserved kind {event['kind']!r}")
            self.log.append(event["kind"], event["payload"])

    def get_obs(self):
        obs = self.stamp(self.env.get_obs())
        if self.submitted is not None:
            self._acknowledge(obs)
        # Native wire image arrays are decoded by XPolicyLab on the server. Keep
        # that representation and cadence, but project all nested keys here too.
        projected = {"state": project_state(obs["state"]), "vision": {
            camera: {"color": obs["vision"][camera]["color"]} for camera in CAMERAS}}
        if self.memory_clock:
            projected["simulation_clock"] = obs["simulation_clock"]
        if self.stmem_calibration:
            from oeh_policy.perception.stmem_calibration import project_calibration
            for camera in CAMERAS:
                if camera=='cam_head' or obs['vision'][camera].get('stmem_calibration') is not None:
                    projected['vision'][camera]['stmem_calibration']=project_calibration(obs['vision'][camera])
        for key in ("instruction", "task_instruction", "env_idx"):
            if key in obs:
                projected[key] = obs[key]
        if self.general_observation:
            from .general.observation import PERMITTED_CAMERAS, PERMITTED_DESCRIPTION, PERMITTED_JOINTS, copy_into
            copy_into(projected, obs, description=PERMITTED_DESCRIPTION in self.general_observation,
                      cameras=PERMITTED_CAMERAS in self.general_observation,
                      joints=PERMITTED_JOINTS in self.general_observation)
        # ModelClientProxy records exactly what crosses the policy boundary.
        # Logging here as well would create a second observation for one call.
        return projected

    def stamp(self, obs):
        """Called on the simulator thread, including the final observation."""
        return {**obs, "simulation_clock": self.memory_clock.sample()} if self.memory_clock else obs

    def take_action(self, action):
        if self.submitted is not None:
            raise RuntimeError("a native step was submitted before the previous one was acknowledged")
        ticket = self.client.call(func_name="before_action", obs=action)
        self.log.append("native_action_submitted", {"action": plain(action),
                         "sha256": ticket["action_sha256"], "trace_id": ticket["trace_id"]})
        # Exactly one call, with no retry if the result is ambiguous.
        if self.memory_clock and self.memory_clock.origin is None:
            raise ValueError("first observation must establish memory clock before actions")
        try:
            result = self.env.take_action(action)
        except BaseException:
            # RoboDojo increments its counter before sim.step. On an exception
            # the last tick may be unexecuted; invalidate instead of guessing.
            if self.memory_clock:
                try:
                    self.client.call(func_name="invalidate_simulation_clock", obs={})
                except Exception as exc:
                    self.log.append("cleanup_failure", {"stage": "partial_execution_clock", "error": type(exc).__name__})
            raise
        self.submitted = (ticket, action)
        self.submissions += 1
        return result

    def finish(self):
        """After the official loop has ended: acknowledge its last native step with the final observation."""
        if self.submitted is not None:
            self.acknowledge(self.stamp(self.env.get_obs()))

    def acknowledge(self, obs):
        """Acknowledge the last native step with an observation already read from the environment."""
        if self.submitted is not None:
            self._acknowledge(obs)


def frozen_policy_config(environ=None):
    """The attempt's frozen policy configuration (the path OEH_EVAL_INTERNAL_CONFIG names, as the policy server reads it),
    or None when no configuration is named."""
    import json
    environ = os.environ if environ is None else environ
    evaluation = json.loads(environ.get("OEH_EVAL_INTERNAL_CONFIG", "{}") or "{}")
    path = evaluation.get("policy_config") or environ.get("OEH_POLICY_CONFIG")
    if not path:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def backend_head_frame(environ=None) -> bool:
    """Whether the gateway forwards every native step's head image to the backend: OEH_ACK_HEAD_FRAME=1, else the
    capability per_step_head_frame of the row the attempt's frozen configuration selects (oeh_policy.backends
    .per_step_head_frame has the rule). `environ` defaults to this process's environment."""
    environ = os.environ if environ is None else environ
    from .backends import per_step_head_frame
    return per_step_head_frame(lambda: frozen_policy_config(environ), environ)


def sim_truth_spec(environ=None):
    """``review.sim_truth`` of the attempt's frozen policy configuration (the path OEH_EVAL_INTERNAL_CONFIG names,
    as the policy server reads it), or None when the key is absent or no configuration is named."""
    import json
    environ = os.environ if environ is None else environ
    evaluation = json.loads(environ.get("OEH_EVAL_INTERNAL_CONFIG", "{}") or "{}")
    path = evaluation.get("policy_config") or environ.get("OEH_POLICY_CONFIG")
    if not path:
        return None
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return truth_spec(cfg)


def truth_row(cfg):
    """The active provider of scene.poses when it is a truth row (oeh_policy.plugins.registry), else None. The frozen file is
    read as it is: a row's `enabled` reads the keys compose() lowered before the freeze."""
    from . import plugins
    for row in plugins.HOST._active(cfg):
        if plugins.registry.SCENE in row.provide:
            return row if row.kind == "truth" else None
    return None


def truth_spec(cfg):
    row = truth_row(cfg)
    if row is None:
        return None
    from . import plugins
    return plugins.HOST.attr(row, "validate_sim_truth")(cfg["review"]["sim_truth"])


def sim_truth_probe(task_env, log, environ=None):
    """The simulator-truth probe for this episode when review.sim_truth is configured, else None. A probe that cannot
    be built is recorded (sidecar ``sim_truth_probe``) and the episode runs without one: the native result comes
    first; the runtime's ``sim_truth`` events then carry null, which the analysis treats as missing truth."""
    cfg = frozen_policy_config(environ)
    spec = truth_spec(cfg) if cfg else None
    if spec is None:
        return None
    from . import plugins
    build_sim_truth_probe = plugins.HOST.attr(truth_row(cfg), "probe")
    try:
        probe = build_sim_truth_probe(task_env, spec)
    except Exception as exc:  # noqa: BLE001 - recorded, never raised
        log.append("sim_truth_probe", {"spec": spec, "error": f"{type(exc).__name__}: {exc}"[:300]})
        return None
    log.append("sim_truth_probe", {"spec": spec, **probe.describe()})
    return probe


def eval_one_episode(task_env, model_client):
    from XPolicyLab.policy.OpenWAM.deploy import eval_one_episode as official_episode
    from oeh_eval.direct_bridge import BridgeLog, ModelClientProxy
    from oeh_eval.runtime_config import apply_step_limit_override, report_env

    event_path = os.environ.get("OEH_EVAL_EVENTS")
    if not event_path:
        raise RuntimeError("OEH_EVAL_EVENTS must name the attempt's fresh evidence sidecar")
    permitted = os.environ.get("OEH_EVAL_PERMITTED_OBSERVATIONS")
    stmem_calibration = os.environ.get("OEH_STMEM_CALIBRATION") == "1"
    log = BridgeLog(Path(event_path), set(permitted.split(",")) if permitted else None,
                    stmem_calibration=stmem_calibration)
    override = apply_step_limit_override(task_env)
    if override is not None:
        log.append("step_limit_override", override)
    report_env(task_env)
    truth = sim_truth_probe(task_env, log)
    gateway = NativeGateway(task_env, model_client, log, stmem_calibration=stmem_calibration, truth=truth,
                            general_observation={"extra_info", "camera_parameters", "joint_state"}
                            & set((permitted or "").split(",")))
    reason = "native_terminal"
    cleanup = _Cleanup(log)
    gateway.log = cleanup.gated(log)
    from .planner_wait import WaitAwareClient
    episode_client = WaitAwareClient(ModelClientProxy(model_client, log), control=model_client, log=log)
    try:
        try:
            official_episode(gateway, episode_client)
        except NativeTerminal:
            pass
        log.append(EPISODE_ENDED, {"native_submissions": gateway.submissions})
        # The last step's acknowledgement is cleanup too: a failure here used to re-raise and take the native result
        # with it (ATTR-1); the missing receipt is recorded instead. The final observation is read here, on the
        # official loop's thread: the simulator is never touched from a cleanup thread that may be abandoned, and
        # only the RPC to the OEH runtime is bounded.
        if gateway.submitted is not None:
            try:
                final = gateway.stamp(task_env.get_obs())
            except Exception as exc:  # noqa: BLE001 - recorded, never raised: the native result comes first
                log.append("cleanup_failure", {"stage": "final_observation", "error": type(exc).__name__})
            else:
                cleanup.run("final_acknowledgement", lambda: gateway.acknowledge(final))
    except BaseException:
        reason = "runner_failed"
        raise
    finally:
        # The official loop has ended: its native result is the evaluator's, and a failure to close or drain the
        # policy side must not take it with it. Such a failure is recorded in the sidecar, where the campaign's
        # evidence validation sees it; missing receipts are never synthesized.
        cleanup.run("close_episode", lambda: model_client.call(func_name="close_episode", obs={"reason": reason}))
        # Preserve events even when inference/admission/native stepping failed.
        cleanup.run("drain_events", gateway.drain)
        # The observation the model still holds is the episode's last: BridgeLog stores it whole, then closes. Local
        # file writes only (no policy-side call), so not bounded like the calls above; a failure is recorded.
        try:
            log.close()
        except Exception as exc:  # noqa: BLE001 - recorded, never raised: the native result comes first
            log.append("cleanup_failure", {"stage": "close_evidence", "error": type(exc).__name__})


def eval_one_episode_batch(task_env, model_client):
    raise ValueError("OEH first experiment requires eval_batch=false")
