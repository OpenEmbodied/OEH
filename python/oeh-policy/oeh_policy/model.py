"""The same XPolicyLab Model endpoint serves fast and slow frozen configurations."""
from __future__ import annotations

import asyncio
import concurrent.futures
import copy
import importlib
import json
import os
from pathlib import Path
import re
import threading

from .backends import capabilities as backend_capabilities, select as select_backend, selected_id as backend_row_id
from .contracts import validate_config
from .runtime import Runtime
from . import plugins

# The official-argument mapping and its keys live with the OpenWAM backend row; kept here by name for callers.
from .backends.openwam import IDENTITY_KEYS, OEH_ONLY_KEYS, PATH_KEYS, _flag, launcher_arguments as official_arguments  # noqa: E402,F401


BACKEND_GROUP = "oeh_policy.backends"


def load_backend(name):
    """The backend class a `backend.plugin` name selects: an installed entry point, module:attr, or oeh_backend_<name>.BACKEND."""
    from importlib.metadata import entry_points
    found = [ep for ep in entry_points(group=BACKEND_GROUP) if ep.name == name]
    if found:
        return found[0].load()
    if ":" in name:
        module, attr = name.split(":", 1)
        return getattr(importlib.import_module(module), attr)
    try:  # a plugin on PYTHONPATH without an installed distribution (the node's launch environment): oeh_backend_<name>.BACKEND
        return importlib.import_module(f"oeh_backend_{name}").BACKEND
    except (ImportError, AttributeError):
        pass
    raise ValueError(f"no model backend plugin named {name!r} in {BACKEND_GROUP}")


class Model:
    def __init__(self, model_cfg):
        evaluation = json.loads(os.environ.get("OEH_EVAL_INTERNAL_CONFIG", "{}"))
        config_path = evaluation.get("policy_config") or model_cfg.get("oeh_policy_config") or os.environ.get("OEH_POLICY_CONFIG")
        if not config_path:
            raise ValueError("OEH_POLICY_CONFIG must select a frozen policy configuration")
        self.cfg = validate_config(json.loads(Path(config_path).read_text(encoding="utf-8")))
        self.attempt_id = os.environ.get("ROBODOJO_RUN_ID")
        if self.attempt_id and not re.fullmatch(r"[A-Za-z0-9_.-]+", self.attempt_id):
            raise ValueError("invalid native run identity")
        if self.attempt_id in {".", ".."}:
            raise ValueError("invalid native run identity")
        if model_cfg.get("action_type", "ee") != "ee":
            raise ValueError("this policy implements the official OpenWAM EE action contract")
        # The policy backend row (oeh_policy.backends): backend.openwam without a `backend` block, which keeps every step
        # below byte for byte; another backend is the row backend.plugin selects.
        self.backend_module = select_backend(self.cfg)
        # A module row's capabilities(cfg) or a class row's manifest capabilities (A5); None for a class row whose manifest
        # declares none, and then the endpoint does what it did before the seam.
        self.capabilities = backend_capabilities(self.cfg)
        official = None
        if getattr(self.backend_module, "CLASS_CONTRACT", False):
            # A model backend plugin class (entry-point group oeh_policy.backends, load_backend) replaces OpenWAM; it
            # checks its own checkpoint and source identity.
            self.backend = load_backend(self.backend_module.name_of(backend_row_id(self.cfg)))(self.cfg, model_cfg)
            reported = self.backend.official_arguments()
        else:
            # A backend module (backend.openwam: the official adapter, its checkpoint and source identity checks).
            official = reported = self.backend_module.official_arguments(self.cfg, model_cfg)
        from oeh_eval.runtime_config import report_policy
        # Under the entry the row declares, one rule for both forms (oeh_policy.backends REPORT_ENTRY): backend.openwam's
        # "openwam_model", a class row's "model_backend_plugin" (backends.classes), "openwam_model" for a module row that
        # declares none.
        report_policy(reported, entry=getattr(self.backend_module, "REPORT_ENTRY", "openwam_model"))
        self.teacher_start = None
        teacher = (self.cfg.get("review") or {}).get("teacher") or {}
        if self.cfg["mode"] == "review" and teacher.get("api") == "codex_app_server":
            from .codex_teacher import prestart
            from .teacher import prompt_text
            # Overlaps the OpenWAM load; the first reset takes it. The prompt is the one make_client would give.
            self.teacher_start = prestart(teacher, prompt_text(self.cfg["review"].get("schedule"),
                                                               review=self.cfg["mode"] == "review"))
        if official is not None:
            self.backend = self.backend_module.build(self.cfg, official, model_cfg)
        if self.teacher_start is not None:
            # The rest of the start finishes here, before the server reports ready: what is left of it at the first
            # reset counts against that call's bound (call_seconds + 15 s), which a slow app-server start exceeds
            # (comparison lock c93d419: three review/hybrid attempts timed out at their first reset). Every step of
            # the start is bounded (LAUNCH_ATTEMPTS of LAUNCH_TIMEOUT_S, then two 60 s requests); a failure stays
            # in the future for the runtime's start to report.
            concurrent.futures.wait([self.teacher_start])
        self._start_runtime_thread()

    def _start_runtime_thread(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, name="oeh-policy-runtime", daemon=True)
        self.thread.start()
        self.runtime = None
        self.used = False
        self.reset_response = None
        from .planner_wait import initialize as initialize_wait
        initialize_wait(self)
        if self.cfg["mode"] in {"review-stmem", "planner"}:
            # Load perception and authenticate before advertising the policy server as
            # ready. Official reset/action calls retain their <120-second deadline.
            self.runtime = Runtime(self.cfg, self.backend, attempt_id=self.attempt_id)
            future = asyncio.run_coroutine_threadsafe(self.runtime.start(), self.loop)
            try:
                self.reset_response = future.result(timeout=self.cfg["stmem"]["startup_seconds"] + 180)
                self.used = True  # official resets use repeat_reset before any observation
            except BaseException:
                future.cancel()
                asyncio.run_coroutine_threadsafe(self.runtime.close("prewarm_failed"), self.loop).result(timeout=15)
                raise

    def _timeout(self):
        """Bound on one call. A hybrid get_action may hold a refused fast chunk, a slow decision and the fast
        decision that follows a failed one, each bounded by decision_seconds, plus the wait for the slow turn
        to end; before the first decision, add what first_decision_seconds allows beyond decision_seconds.
        A review get_action ends within review.call_seconds (the OpenWAM inference, the wait for the teacher and
        the hold that replaces a late decision all fit in it); the first call may add first_call_extra_seconds.
        Opt-in planner get_action polls its persistent future separately; this
        bound still covers reset/update/receipt/cleanup RPCs and remains the
        compiler's conservative per-RPC bound. It never bounds an LLM turn.
        Mirrored in oeh_eval.matrix_emit.model_call_seconds."""
        if self.cfg["mode"] in {"review", "review-stmem", "planner"}:
            review = self.cfg["review"]
            first = self.runtime is None or self.runtime.calls == 0
            bound = review["call_seconds"] + (review["first_call_extra_seconds"] if first else 0) + 15
            from .planner_wait import enabled
            if enabled(self.cfg):
                bound = max(bound, review['idle_wait']['poll_seconds'] + 15)
            return bound
        seconds = self.cfg["decision_seconds"]
        decisions = 4 if self.cfg["mode"] == "hybrid" else 1
        warmup = 0
        if self.runtime is None or self.runtime.calls == 0:
            warmup = max(0, self.cfg.get("first_decision_seconds", seconds) - seconds)
        return seconds * decisions + warmup + 15

    def _call(self, coro):
        if self.loop.is_closed():
            coro.close()
            raise RuntimeError("policy server episode has closed")
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        try:
            return future.result(timeout=self._timeout())
        except concurrent.futures.TimeoutError:
            future.cancel()
            if self.runtime:
                asyncio.run_coroutine_threadsafe(self.runtime.close("caller_timeout"), self.loop)
            raise RuntimeError("OEH policy call timed out; discard this server process") from None

    def reset(self):
        # The pilot has eval_num=1. Never reuse potentially detached model work or
        # carry episode memory across trials. A new trial starts a new server.
        # One episode, two official resets: RoboDojo's eval client resets the policy at the end of every
        # environment reset (src/eval_client/eval_env.py:245 at ee67a14), then XPolicyLab's official OpenWAM
        # episode resets it again before its first observation (policy/OpenWAM/deploy.py:2 at fa431ec). OpenWAM's
        # own reset only clears its batch buffers, so the direct condition gets two resets with the effect of
        # one. A reset before this episode's first observation therefore repeats the backend reset, as the direct
        # condition does, and keeps the episode; a reset after it, or after the episode stopped, is refused.
        # When this server can serve no further episode (its runtime failed to start, or the official loop asks for a
        # second episode), it says so in policy-fatal.json: RoboDojo's client would otherwise move on seed after seed
        # (src/eval_client/main.py at ee67a14) until the attempt's wall, and the evaluator stops the attempt instead.
        if self.used:
            runtime = self.runtime
            if (runtime is None or self.loop.is_closed() or runtime.observation is not None or runtime.calls
                    or runtime.gate.stopped):
                self._fatal("reset after this policy server's one episode")
                raise RuntimeError("one episode per policy server; start a fresh server for the next attempt")
            self._call(runtime.repeat_reset())
            return self.reset_response
        self.used = True
        self.runtime = Runtime(self.cfg, self.backend, attempt_id=self.attempt_id, teacher_start=self.teacher_start)
        self.teacher_start = None
        try:
            self.reset_response = self._call(self.runtime.start())
        except BaseException as exc:
            self.close_episode({"reason": "preflight_failed"})
            self._fatal(f"policy runtime failed to start: {type(exc).__name__}: {exc}")
            raise
        return self.reset_response

    @staticmethod
    def _fatal(reason):
        from oeh_eval.runtime_config import report_policy_fatal
        report_policy_fatal(reason)

    def update_obs(self, obs):
        if getattr(self, '_planner_wait_future', None) is not None:
            raise RuntimeError('a pending planner decision cannot accept a new native observation')
        return self._call(self.runtime.update_obs(obs))

    def get_action(self):
        from .planner_wait import enabled, poll
        if enabled(self.cfg):
            return poll(self)
        return self._call(self.runtime.get_action())

    def planner_wait_ready(self, obs):
        from .planner_wait import ready
        return ready(self, obs)

    def before_action(self, action):
        return self._call(self.runtime.before_action(action))

    def after_action(self, obs):
        # sim_truth: the gateway's optional simulator-truth read (review.sim_truth, oeh_policy.sim_truth).
        if set(obs) - {"simulation_clock", "sim_truth", "head_frame"} != {"ticket", "action", "state", "terminal"}:
            raise ValueError("native acknowledgment requires ticket, action, state and terminal")
        if "head_frame" in obs:
            # OEH_ACK_HEAD_FRAME=1, or a backend row declaring per_step_head_frame (a backend with per-step memory, e.g.
            # WallX): the post-step head image goes to the backend only, never to the runtime.
            obs = dict(obs)
            frame = obs.pop("head_frame")
            record = getattr(self.backend, "record_frame", None)
            if record is not None:
                record(frame, state=obs["state"])
            plugins.emit(self.cfg, "backend/after_action", self.backend, frame, obs["state"])
        return self._call(self.runtime.after_action(**obs))

    def invalidate_simulation_clock(self, obs):
        return self._call(self.runtime.invalidate_simulation_clock())

    def update_simulation_clock(self, obs):
        return self._call(self.runtime.update_simulation_clock(obs))

    def drain_events(self):
        if self.loop.is_closed():
            values = copy.deepcopy(self.runtime.events[self.runtime.drain_cursor:])
            self.runtime.drain_cursor = len(self.runtime.events)
            return values
        return self._call(self.runtime.drain_events())

    def close_episode(self, obs=None):
        if getattr(self, "teacher_start", None) is not None:
            from .codex_teacher import discard
            discard(self.teacher_start)
            self.teacher_start = None
        if self.runtime and not self.loop.is_closed():
            self._call(self.runtime.close((obs or {}).get("reason", "episode_closed")))
        from .planner_wait import cancel as cancel_wait
        cancel_wait(self)
        if not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError("policy runtime did not stop")
            self.loop.close()
        return {"closed": True}

    def update_obs_batch(self, obs):
        raise ValueError("first experiment requires eval_batch=false and one environment")

    def get_action_batch(self, env_idx_list=None):
        raise ValueError("first experiment requires eval_batch=false and one environment")
