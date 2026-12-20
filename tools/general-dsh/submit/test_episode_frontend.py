"""Stand-in tests for the submission front end: no simulator, no model, no login. A fake single-episode Model with the
real one's refusal rule records what the front end does across episodes."""
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from episode_frontend import EpisodeFrontend  # noqa: E402


class Loop:
    def __init__(self):
        self.closed = False

    def is_closed(self):
        return self.closed


class FakeModel:
    """oeh_policy.model.Model's episode rule: resets before the first observation repeat; after it, refused."""
    built = []

    def __init__(self, model_cfg, environ, close_fails=False, thread_survives=False):
        self.cfg, self.run_id = model_cfg, environ["ROBODOJO_RUN_ID"]
        self.calls, self.seen, self.resets = [], False, 0
        self.loop, self.thread = Loop(), threading.Thread(target=lambda: None)
        self.close_fails, self.thread_survives = close_fails, thread_survives
        FakeModel.built.append(self)

    def reset(self):
        if self.seen or self.loop.closed:
            raise RuntimeError("one episode per policy server; start a fresh server for the next attempt")
        self.resets += 1
        return {"reset": self.run_id}

    def update_obs(self, obs):
        self.seen = True
        self.calls.append(("update_obs", obs))

    def get_action(self):
        self.calls.append(("get_action",))
        return [{"a": 1}]

    def before_action(self, action):
        self.calls.append(("before_action", action))
        return {"ticket": 1}

    def drain_events(self):
        return []

    def close_episode(self, obs=None):
        if self.close_fails:
            raise RuntimeError("policy runtime did not stop")
        self.loop.closed = True
        if self.thread_survives:
            self.thread = type("Alive", (), {"is_alive": lambda s: True})()
        return {"closed": True}


def frontend(**kw):
    FakeModel.built = []
    environ = {"ROBODOJO_RUN_ID": "lane3"}
    return EpisodeFrontend({"policy_name": "X"}, factory=lambda cfg: FakeModel(cfg, environ, **kw), environ=environ), environ


def episode(fe, n, close=True):
    fe.reset()
    fe.reset()  # the second official reset of one episode, before its first observation
    fe.update_obs({"n": n})
    fe.get_action()
    fe.before_action({"n": n})
    if close:
        fe.close_episode({"reason": "native_terminal"})


def test_two_episodes_on_one_server_each_get_a_fresh_model_and_run_id():
    fe, environ = frontend()
    episode(fe, 1)
    episode(fe, 2)
    episode(fe, 3)
    first, second, third = FakeModel.built
    assert [m.run_id for m in FakeModel.built] == ["lane3-e0001", "lane3-e0002", "lane3-e0003"]
    assert first is not second is not third
    # nothing carried: each Model saw only its own episode's calls
    assert [c for c in second.calls if c[0] == "update_obs"] == [("update_obs", {"n": 2})]
    assert first.resets == second.resets == 2 and first.loop.closed and second.loop.closed


def test_the_two_resets_of_one_episode_reach_the_same_model():
    fe, _ = frontend()
    fe.reset()
    fe.reset()
    assert len(FakeModel.built) == 1 and FakeModel.built[0].resets == 2


def test_an_episode_the_client_never_closed_is_closed_before_the_next_starts():
    fe, _ = frontend()
    episode(fe, 1, close=False)
    fe.reset()
    first, second = FakeModel.built
    assert first.loop.closed and second.resets == 1


def test_a_previous_episode_that_does_not_close_stops_every_later_episode():
    fe, _ = frontend(close_fails=True)
    episode(fe, 1, close=False)
    with pytest.raises(RuntimeError, match="did not shut down cleanly"):
        fe.reset()
    with pytest.raises(RuntimeError, match="did not shut down cleanly"):
        fe.reset()
    assert len(FakeModel.built) == 1  # no second runtime beside the half-closed one


def test_a_surviving_runtime_thread_stops_every_later_episode():
    fe, _ = frontend(thread_survives=True)
    episode(fe, 1)
    with pytest.raises(RuntimeError, match="thread is still alive"):
        fe.reset()
    assert len(FakeModel.built) == 1


def test_batch_calls_are_refused_and_unknown_calls_are_not_forwarded():
    fe, _ = frontend()
    with pytest.raises(ValueError):
        fe.get_action_batch()
    with pytest.raises(AttributeError):
        fe.some_private_call


def test_an_invalid_base_run_id_is_refused():
    with pytest.raises(ValueError):
        EpisodeFrontend({}, factory=lambda cfg: None, environ={"ROBODOJO_RUN_ID": "../x"})


# ---------------------------------------------------------------- closing an episode with a live DSH (2026-11-22)
import json  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python" / "oeh-policy"))


class FakeDsh:
    """The frozen DshClient's attributes the front end reads: a live process that ignores the end text, as DSH does."""

    def __init__(self, tmp, final=True, stubborn=False):
        self.workdir = tmp / "teacher"
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.home = tmp / "home"
        self.home.mkdir(exist_ok=True)
        (self.home / "credentials.yaml").write_text("x")
        self.events = self.workdir / "dsh-events.jsonl"
        self.events.write_text(json.dumps({"type": "final"}) + "\n" if final else "")
        trap = "trap '' TERM; " if stubborn else ""
        self.proc = subprocess.Popen(["sh", "-c", f"{trap}sleep 300"])
        self.answers = []
        self.reply = self.answers.append


class Runtime:
    def __init__(self, client):
        self.teacher_model_client = client


def dsh_frontend(tmp, monkeypatch, **dsh):
    FakeModel.built = []
    environ = {"ROBODOJO_RUN_ID": "lane3"}
    clients = []

    def factory(cfg):
        model = FakeModel(cfg, environ)
        client = FakeDsh(tmp / f"e{len(clients)}", **dsh)
        clients.append(client)
        model.runtime = Runtime(client)
        return model

    fe = EpisodeFrontend({"policy_name": "X"}, factory=factory, environ=environ)
    monkeypatch.setattr(EpisodeFrontend, "FINAL_GRACE_S", 0.5)
    monkeypatch.setattr(EpisodeFrontend, "QUIET_S", 0.2)
    return fe, clients


def test_an_episode_close_returns_within_seconds_with_dsh_stopped(tmp_path, monkeypatch):
    from oeh_policy.dsh_teacher import END_TEXT
    fe, clients = dsh_frontend(tmp_path, monkeypatch)
    started = time.monotonic()
    episode(fe, 1)
    assert time.monotonic() - started < 5
    client = clients[0]
    assert client.proc.poll() is not None
    assert client.answers == [[{"type": "text", "text": END_TEXT}]] and client.reply is None
    assert not (client.home / "credentials.yaml").exists()
    record = json.loads((client.workdir / "frontend-dsh-stop.json").read_text())
    assert record["end_text_sent"] and record["final_seen_s"] is not None
    assert FakeModel.built[0].loop.closed  # the frozen close ran after DSH was gone


def test_without_a_final_event_dsh_is_still_stopped_inside_the_close_bound(tmp_path, monkeypatch):
    fe, clients = dsh_frontend(tmp_path, monkeypatch, final=False)
    monkeypatch.setattr(EpisodeFrontend, "FINAL_WAIT_S", 0.5)
    episode(fe, 1)
    assert clients[0].proc.poll() is not None


def test_the_second_episode_starts_on_a_fresh_model_after_a_dsh_close(tmp_path, monkeypatch):
    fe, clients = dsh_frontend(tmp_path, monkeypatch)
    episode(fe, 1)
    episode(fe, 2)
    assert len(FakeModel.built) == 2 and FakeModel.built[1].run_id == "lane3-e0002"
    assert all(c.proc.poll() is not None for c in clients)


def test_an_episode_the_client_never_closed_has_its_dsh_stopped_at_the_next_reset(tmp_path, monkeypatch):
    fe, clients = dsh_frontend(tmp_path, monkeypatch)
    episode(fe, 1, close=False)
    fe.reset()
    assert clients[0].proc.poll() is not None and FakeModel.built[0].loop.closed


def test_a_dsh_stop_that_cannot_be_confirmed_refuses_every_later_reset_at_once(tmp_path, monkeypatch):
    fe, clients = dsh_frontend(tmp_path, monkeypatch)
    monkeypatch.setattr("episode_frontend._alive", lambda pid: True)
    with pytest.raises(RuntimeError, match="did not stop"):
        episode(fe, 1)
    assert not FakeModel.built[0].loop.closed  # the frozen close was not called on a runtime still running
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not shut down cleanly"):
        fe.reset()
    assert time.monotonic() - started < 1 and len(FakeModel.built) == 1
    clients[0].proc.kill()


def test_a_teacher_directory_still_written_after_dsh_stopped_refuses_later_resets(tmp_path, monkeypatch):
    fe, clients = dsh_frontend(tmp_path, monkeypatch)
    calls = iter([1.0, 2.0])
    monkeypatch.setattr("episode_frontend._newest_write", lambda d: next(calls))
    with pytest.raises(RuntimeError, match="still being written"):
        episode(fe, 1)
    with pytest.raises(RuntimeError, match="did not shut down cleanly"):
        fe.reset()


def test_the_frozen_dsh_close_accepts_a_process_that_already_exited(tmp_path):
    from oeh_policy.dsh_teacher import DshClient
    client = DshClient({}, workdir=tmp_path / "teacher", prompt="P", tool={"name": "robodojo_execute"})
    (tmp_path / "teacher").mkdir()
    client.proc = subprocess.Popen(["true"])
    client.proc.wait()
    client.home.mkdir(parents=True)
    (client.home / "credentials.yaml").write_text("x")
    client.close()  # no wait, no error
    assert not client.home.exists()


def test_each_later_episode_gets_its_own_runtime_config_directory(tmp_path):
    FakeModel.built = []
    events = tmp_path / "run" / "events.jsonl"
    environ = {"ROBODOJO_RUN_ID": "lane3", "OEH_EVAL_EVENTS": str(events)}
    seen = []

    def factory(cfg):
        seen.append(environ["OEH_EVAL_EVENTS"])
        return FakeModel(cfg, environ)

    fe = EpisodeFrontend({"policy_name": "X"}, factory=factory, environ=environ)
    episode(fe, 1)
    episode(fe, 2)
    episode(fe, 3)
    assert seen[0] == str(events)
    assert seen[1] == str(tmp_path / "run" / "episode-0002" / "events.jsonl")
    assert seen[2] == str(tmp_path / "run" / "episode-0003" / "events.jsonl")
    assert len(set(seen)) == 3


def test_second_episode_reuses_stat_cached_checkpoint_digests_and_invalidates_on_change(tmp_path, monkeypatch):
    import oeh_policy.contracts as contracts
    ckpt = tmp_path / "weights.bin"
    ckpt.write_bytes(b"initial-weights")
    orig_digest = contracts.file_digest
    real_calls = []

    def counting_digest(path):
        real_calls.append(Path(path).resolve())
        return orig_digest(path)

    monkeypatch.setattr(contracts, "file_digest", counting_digest)
    FakeModel.built = []
    environ = {"ROBODOJO_RUN_ID": "lane3"}
    digests = []

    def factory(cfg):
        digests.append(contracts.file_digest(ckpt))
        return FakeModel(cfg, environ)

    fe = EpisodeFrontend({"policy_name": "X"}, factory=factory, environ=environ)
    assert len(real_calls) == 1
    assert contracts.file_digest is counting_digest  # restored after _build()

    episode(fe, 1)
    episode(fe, 2)
    assert len(real_calls) == 1  # episode 2 reused verified stat-keyed digest
    assert digests[1] == digests[0]

    # Modify file on disk -> cache must invalidate and re-hash
    ckpt.write_bytes(b"modified-weights-bytes")
    episode(fe, 3)
    assert len(real_calls) == 2
    assert digests[2] != digests[0]
    assert contracts.file_digest is counting_digest
