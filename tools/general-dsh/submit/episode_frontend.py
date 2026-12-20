"""Submission front end: one XPolicyLab policy server, many episodes, each on a fresh OEH runtime.

``oeh_policy.model.Model`` serves exactly one episode: a reset after that episode's first observation is refused
("one episode per policy server"). Our panels started one policy server per episode (``oeh-eval run`` →
``robodojo.sh eval --eval-num 1``). An official remote evaluation connects one environment client that runs episode
after episode on the same server. This front end sits between XPolicyLab's server and the frozen ``Model``. It holds
one ``Model`` at a time, and when a reset arrives after an episode has begun it retires that ``Model`` and builds a new
one. The new runtime gets a new kernel, a new DSH process with an emptied home, and the login its configuration names,
exactly as a new panel attempt did. Nothing is carried from one episode to the next.

It changes no decision. It lives outside ``oeh_policy`` (``oeh-policy freeze`` hashes ``oeh_policy/*.py``, so a
module there would change every frozen identity). The frozen configuration, the prompt, the tool, the guard and the
backend are the ones the per-episode ``Model`` loads, byte for byte.

The two official resets of one episode (RoboDojo's client after the environment reset, then the official episode loop
before its first observation) still reach the same ``Model``. Its own ``reset`` repeats the backend reset before the
first observation, as it always did.

A retired ``Model`` that did not shut down cleanly is never reused, and no new one is started beside it. The front end
refuses every later reset with a clear error, so the evaluator stops instead of running episodes on a half-closed
runtime.

Closing an episode (packaging check 2026-11-22). The frozen DSH client's close (``oeh_policy/dsh_teacher.py`` line 516
at ``979a0e88a``) answers the model's last tool call with the end text and then waits up to 60 s for DSH to exit. DSH
does not exit by itself (pi-ai keeps its WebSocket session cached), so every close ran into the evaluator-side 60 s
bound on ``close_episode`` (``oeh_policy/deploy.py`` line 334). One server per episode hid that; one server for many
episodes does not. So before calling the frozen ``close_episode`` the front end does what the v0.2 base commit
``03364a1a9`` does inside the client: it sends the same end text, gives DSH at most 10 s after its ``final`` event (the
credentials go first), then terminates DSH and its descendants, confirms they are gone and that the episode's teacher
directory is no longer written, and only then calls the frozen close, which finds DSH exited. If that cannot be
confirmed, the front end refuses every later reset with a clear error. The decision has ended when this runs.

Concurrency: one front end serves one lane, meaning one port and one environment client at a time. Its frozen
configuration names one accounts file, whose first line is the lane's login (``oeh_policy.dsh_teacher``), and the DSH
home slot is taken under an flock per episode. N lanes are N front-end processes on N ports, each with its own frozen
configuration, which is how the panel ran its lanes.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

RUN_ID_ENV = "ROBODOJO_RUN_ID"
# oeh_eval.runtime_config writes one runtime-config-policy.json per attempt beside $OEH_EVAL_EVENTS, opened "x" (a
# second writer means a reused process). When the policy server has it set, each episode after the first gets its
# own directory under the first one's, so the second Model's report does not collide (packaging check 2026-11-22).
EVENTS_ENV = "OEH_EVAL_EVENTS"
_RUN_ID = re.compile(r"[A-Za-z0-9_.-]+")


def _default_factory(model_cfg):
    from oeh_policy.model import Model
    return Model(model_cfg)


def _alive(pid):
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except (OSError, IndexError):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    return state not in ("Z", "X")


def _descendants(pid):
    """Every live descendant of ``pid`` (Linux /proc; empty elsewhere)."""
    children = {}
    for entry in Path("/proc").glob("[0-9]*/stat") if Path("/proc").is_dir() else ():
        try:
            fields = entry.read_text().rsplit(")", 1)[1].split()
            children.setdefault(int(fields[1]), []).append(int(entry.parent.name))
        except (OSError, IndexError, ValueError):
            continue
    found, todo = [], [pid]
    while todo:
        for child in children.get(todo.pop(), ()):
            found.append(child)
            todo.append(child)
    return found


def _newest_write(directory):
    newest = 0.0
    for path in Path(directory).rglob("*"):
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    return newest


class EpisodeFrontend:
    """The XPolicyLab ``Model`` interface over a sequence of single-episode OEH ``Model`` objects."""

    # Calls forwarded unchanged to the current episode's Model (oeh_policy.deploy issues the OEH-only ones).
    FORWARDED = ("update_obs", "get_action", "planner_wait_ready", "before_action", "after_action",
                 "invalidate_simulation_clock", "update_simulation_clock", "drain_events")

    FINAL_WAIT_S = 25.0   # no "final" event by then: terminate (inside the evaluator's 60 s close bound)
    FINAL_GRACE_S = 10.0  # after "final": DSH may exit by itself for this long (03364a1a9's number)
    TERM_WAIT_S = 5.0
    QUIET_S = 1.0         # the teacher directory must not be written for this long after DSH is gone

    def __init__(self, model_cfg, factory=None, environ=None):
        self.model_cfg = model_cfg
        self.factory = factory or _default_factory
        self.environ = os.environ if environ is None else environ
        base = self.environ.get(RUN_ID_ENV) or "submit"
        if not _RUN_ID.fullmatch(base) or base in {".", ".."}:
            raise ValueError("invalid native run identity")
        self.base_run_id = base
        self.base_events = self.environ.get(EVENTS_ENV) or None
        self.episodes = 0          # episodes started (Models built)
        self.current = None
        self.begun = False         # the current Model has received an observation: its episode has begun
        self.closed = False        # close_episode reached the current Model and it returned
        self.broken = None         # why no further episode may start
        self._digest_cache = {}    # (resolved_path, size, mtime_ns) -> sha256; populated on episode 1, reused on 2+
        self._build()

    @contextmanager
    def _stat_cached_digests(self, *, use_cache: bool):
        """Avoid re-hashing multi-GB checkpoint files from disk on episode 2+ (which takes ~2 min and trips the
        120 s official client timeout). Episode 1 always hashes every byte from disk; episode 2+ reuses the digest
        only when (resolved path, size, mtime_ns) is unchanged, and restores the original functions on exit."""
        patched = []
        cache = self._digest_cache
        for mod_name in ("oeh_policy.contracts", "oeh_policy.backends.openwam"):
            mod = sys.modules.get(mod_name)
            if mod is None and mod_name == "oeh_policy.contracts":
                try:
                    import oeh_policy.contracts as mod  # noqa: PLC0415
                except ImportError:
                    continue
            orig = getattr(mod, "file_digest", None) if mod is not None else None
            if orig is None:
                continue

            def _wrapped(path, _orig=orig):
                resolved = Path(path).expanduser().resolve()
                try:
                    st = resolved.stat()
                    key = (str(resolved), st.st_size, st.st_mtime_ns)
                except OSError:
                    return _orig(path)
                if use_cache and key in cache:
                    return cache[key]
                digest = _orig(path)
                cache[key] = digest
                return digest

            setattr(mod, "file_digest", _wrapped)
            patched.append((mod, orig))
        try:
            yield
        finally:
            for mod, orig in patched:
                setattr(mod, "file_digest", orig)

    # ---------------------------------------------------------------- lifecycle
    def _build(self):
        self.episodes += 1
        # A fresh run identity per episode: the Model's runtime directory and evidence are per run id.
        self.environ[RUN_ID_ENV] = f"{self.base_run_id}-e{self.episodes:04d}"
        if self.base_events and self.episodes > 1:
            base = Path(self.base_events)
            here = base.parent / f"episode-{self.episodes:04d}"
            here.mkdir(parents=True, exist_ok=False)
            self.environ[EVENTS_ENV] = str(here / base.name)
        with self._stat_cached_digests(use_cache=self.episodes > 1):
            self.current = self.factory(self.model_cfg)
        self.begun = False
        self.closed = False

    def _stop_dsh(self, model):
        """End the finished episode's DSH process before the frozen close (see the module text). Returns a record;
        raises if DSH or a descendant survives, or the teacher directory is still being written."""
        client = getattr(getattr(model, "runtime", None), "teacher_model_client", None)
        proc = getattr(client, "proc", None)
        if proc is None or proc.poll() is not None:
            return None
        from oeh_policy.dsh_teacher import END_TEXT
        record = {"pid": proc.pid, "end_text_sent": False, "final_seen_s": None, "exited_by_itself": False}
        started = time.monotonic()
        if getattr(client, "reply", None) is not None:
            try:
                client.reply([{"type": "text", "text": END_TEXT}])
                record["end_text_sent"] = True
            except OSError:
                pass
            client.reply = None
        events, home = getattr(client, "events", None), getattr(client, "home", None)
        give_up, final_at = started + self.FINAL_WAIT_S, None
        while proc.poll() is None and time.monotonic() < give_up:
            if final_at is None and events is not None:
                try:
                    if re.search(r'"type":\s*"final"', Path(events).read_text(encoding="utf-8", errors="replace")):
                        final_at = time.monotonic()
                        record["final_seen_s"] = round(final_at - started, 3)
                        if home is not None:
                            (Path(home) / "credentials.yaml").unlink(missing_ok=True)
                        give_up = min(give_up, final_at + self.FINAL_GRACE_S)
                except OSError:
                    pass
            time.sleep(0.1)
        record["exited_by_itself"] = proc.poll() is not None
        family = _descendants(proc.pid)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=self.TERM_WAIT_S)
            except Exception:  # noqa: BLE001 - subprocess.TimeoutExpired
                proc.kill()
                proc.wait(timeout=self.TERM_WAIT_S)
        for pid in family:
            if _alive(pid):
                try:
                    os.kill(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + self.TERM_WAIT_S
        while any(_alive(pid) for pid in family) and time.monotonic() < deadline:
            time.sleep(0.1)
        for pid in family:
            if _alive(pid):
                try:
                    os.kill(pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        time.sleep(0.2)
        survivors = [pid for pid in [proc.pid, *family] if _alive(pid)]
        if proc.poll() is None or survivors:
            raise RuntimeError(f"the episode's DSH processes did not stop: {survivors}")
        workdir = getattr(client, "workdir", None)
        if workdir is not None:
            before = _newest_write(workdir)
            time.sleep(self.QUIET_S)
            if _newest_write(workdir) > before:
                raise RuntimeError("the episode's teacher directory is still being written after DSH stopped")
        record["seconds"] = round(time.monotonic() - started, 3)
        if workdir is not None:
            (Path(workdir) / "frontend-dsh-stop.json").write_text(json.dumps(record), encoding="utf-8")
        return record

    def _close_current(self, obs):
        model = self.current
        try:
            self._stop_dsh(model)
        except BaseException as exc:
            self.broken = f"previous episode did not shut down cleanly: {type(exc).__name__}: {exc}"
            raise RuntimeError(self.broken) from exc
        result = model.close_episode(obs)
        self.closed = True
        return result

    def _retire(self):
        """Close the finished episode's Model, or refuse every later episode if it does not close."""
        model = self.current
        try:
            if not self.closed:
                self._close_current({"reason": "next_episode"})
            thread = getattr(model, "thread", None)
            loop = getattr(model, "loop", None)
            if thread is not None and thread.is_alive():
                raise RuntimeError("the previous episode's runtime thread is still alive")
            if loop is not None and not loop.is_closed():
                raise RuntimeError("the previous episode's event loop is still open")
        except BaseException as exc:
            self.broken = f"previous episode did not shut down cleanly: {type(exc).__name__}: {exc}"
            raise RuntimeError(self.broken) from exc
        self.current = None

    def reset(self):
        if self.broken:
            raise RuntimeError(self.broken)
        if self.begun or self.closed:
            self._retire()
            self._build()
        return self.current.reset()

    def update_obs(self, obs):
        self.begun = True
        return self.current.update_obs(obs)

    def close_episode(self, obs=None):
        if self.broken:
            raise RuntimeError(self.broken)
        if self.closed:
            return {"closed": True}
        try:
            return self._close_current(obs)
        except BaseException as exc:
            if not self.broken:
                self.broken = f"episode did not shut down cleanly: {type(exc).__name__}: {exc}"
            raise

    def __getattr__(self, name):
        if name in EpisodeFrontend.FORWARDED:
            return getattr(self.current, name)
        raise AttributeError(name)

    def update_obs_batch(self, obs):
        raise ValueError("one environment per policy server (eval_batch: false)")

    def get_action_batch(self, env_idx_list=None):
        raise ValueError("one environment per policy server (eval_batch: false)")


class Model(EpisodeFrontend):
    """What ``policy/<POLICY>/model.py`` exports: ``from <this module> import Model``."""

    def __init__(self, model_cfg):
        super().__init__(model_cfg)
