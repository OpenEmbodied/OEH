import hashlib, json
import numpy as np
import pytest
from oeh_policy.contracts import digest, file_digest
from oeh_backend_wallx import WallXBackend


class FakeClient:
    def __init__(self): self.calls = []
    def call(self, func_name, obs=None, **kw):
        name = func_name
        self.calls.append((name, obs))
        if name == "reset":
            if obs is not None:  # XPolicyLab WsModelClient: "reset takes no obs payload"
                raise TypeError("reset takes no obs payload")
            return {"init": 1}
        row = {"left_ee_pose": [0]*7, "right_ee_pose": [0]*7, "left_ee_joint_state": [1], "right_ee_joint_state": [0]}
        return {"actions": [row]*32, "kfmem_state": {"n": len(self.calls)}}


class FakeMemory:
    def __init__(self): self.frames, self.accepted, self.prev_sim_frame = [], [], None
    def reset(self, s): self.state = s
    def record_frame(self, f, img): self.frames.append(f)
    def request_state(self, now): return {"now": now}
    def history(self, now): return []
    def accept_result(self, s): self.accepted.append(s)


def make(tmp_path, **spec):
    ck = tmp_path / "ck" / "checkpoint"; ck.mkdir(parents=True)
    (ck / "model.safetensors").write_bytes(b"w"); (ck / "normalizer_action.pth").write_bytes(b"n")
    root = tmp_path / "ck"
    files = {str(p.relative_to(root)): file_digest(p) for p in sorted(root.rglob("*")) if p.is_file()}
    cfg = {"checkpoint_sha256": digest(files), "normalization_sha256": file_digest(ck / "normalizer_action.pth"),
           "max_chunk_steps": 32, "backend": {"plugin": "wallx", "url": "ws://x:1", "ckpt_dir": str(root), **spec}}
    client, mem = FakeClient(), FakeMemory()
    b = WallXBackend(cfg, {"run_id": "a1", "task_name": "hang_mugs"}, client_factory=lambda u, a: client, memory_factory=lambda c, k: mem)
    return b, client, mem


def test_episode(tmp_path):
    b, client, mem = make(tmp_path)
    b.reset()
    b.update_obs({"vision": {"cam_head": {"color": np.zeros((2, 2, 3), np.uint8)}}, "state": {}})
    b.record_frame(np.zeros((2, 2, 3), np.uint8)); b.record_frame(np.zeros((2, 2, 3), np.uint8))
    rows = b.get_action()
    assert len(rows) == 16 and rows[0]["left_ee_pose"].shape == (7,)
    name, req = client.calls[-1]
    assert name == "infer" and req["sim_frame"] == 2 and req["task_id"] == "hang_mugs"
    assert mem.frames == [0, 1, 2] and mem.accepted


def test_identity_mismatch(tmp_path):
    b, *_ = make(tmp_path)
    with pytest.raises(ValueError):
        WallXBackend({**{"checkpoint_sha256": "0"*64, "normalization_sha256": "0"*64, "max_chunk_steps": 32},
                      "backend": b.spec}, {})


def test_bad_action(tmp_path):
    b, client, _ = make(tmp_path)
    b.reset(); b.update_obs({"vision": {"cam_head": {"color": np.zeros((2, 2, 3), np.uint8)}}})
    client.call = lambda n, o, **k: {"actions": [{"left_ee_pose": [0]*6}]*32, "kfmem_state": {}}
    with pytest.raises(ValueError):
        b.get_action()


def test_entry_point_by_path():
    from oeh_policy.model import load_backend
    assert load_backend("oeh_backend_wallx:WallXBackend") is WallXBackend


def test_real_memory_client(tmp_path):
    from oeh_backend_wallx.memory_client import KFMemClientState
    m = KFMemClientState("k")
    assert m.capacity == 22


def test_chunk_clips_opening_and_normalises_quaternion():
    import numpy as np
    b = WallXBackend.__new__(WallXBackend)
    b.spec = {"replan": 1}
    row = {"left_ee_pose": [0, 0, 0, 2, 0, 0, 0], "right_ee_pose": [0, 0, 0, 1, 0, 0, 0],
           "left_ee_joint_state": [1.02], "right_ee_joint_state": [-0.01]}
    out = b._chunk([row])[0]
    assert out["left_ee_joint_state"][0] == 1.0 and out["right_ee_joint_state"][0] == 0.0
    assert np.allclose(out["left_ee_pose"][3:], [1, 0, 0, 0])


class ProtocolServer:
    """The checks wall_x serving/robodojo/memory_protocol.parse_request makes on the frames a request carries."""
    STEP, SPAN = 16, 60

    def __init__(self):
        self.infers = []

    def call(self, func_name, obs=None, **kw):
        if func_name == "reset":
            return {"version": 1, "prev_sim_frame": None, "mem_frame_ids": [], "rng_state": None}
        now, raw, hist = obs["sim_frame"], obs["kfmem_client_state_v1"], obs["kfmem_history"]
        prev = raw["prev_sim_frame"]
        ring = [e["sim_frame"] for e in raw["ring"]]
        if prev is not None and now - prev > self.STEP:
            raise RuntimeError("sim_frame must advance by the executed chunk length; reset between episodes")
        if raw.get("ring_sparse"):
            assert prev is not None and not hist and ring[-1] == now
        else:
            assert [e["sim_frame"] for e in hist] == list(range((prev if prev is not None else 0) + 1, now + 1))
            assert ring == list(range(max(0, now - self.SPAN), now + 1))
        self.infers.append(now)
        row = {"left_ee_pose": [0, 0, 0, 1, 0, 0, 0], "right_ee_pose": [0, 0, 0, 1, 0, 0, 0],
               "left_ee_joint_state": [1], "right_ee_joint_state": [1]}
        plan = {"span": 48, "window": 48, "num_candidates": 16, "select_stride": 48, "short_term": [4, 4], "selection": True}
        return {"actions": [row] * 32, "kfmem_state": {"version": 1, "prev_sim_frame": now, "mem_frame_ids": [],
                "last_sel_frame": 0, "consec_skip": 0, "dump_count": 0, "rng_state": None, "ring_plan": plan}}


def run_episode(tmp_path, inserted):
    """Native steps: WallX rows except `inserted` = {native_step: rows} driven by someone else (hold, takeover)."""
    from oeh_backend_wallx.memory_client import KFMemClientState
    b, _, _ = make(tmp_path)
    server = ProtocolServer()
    b.client = server
    b.memory_factory = lambda c, k: KFMemClientState(k, capacity=c)
    img = lambda f: np.full((4, 4, 3), f % 251, np.uint8)
    b.reset()
    b.update_obs({"vision": {"cam_head": {"color": img(0)}}, "state": {}})
    step, queue = 0, []
    while step < 200:
        if step in inserted:
            queue = []  # the host's rows replace what was left of the WallX chunk
            for _ in range(inserted[step]):
                step += 1; b.record_frame(img(step)); b.update_obs({"vision": {"cam_head": {"color": img(step)}}, "state": {}})
        if not queue:
            queue = list(b.get_action())
        queue.pop(0)
        step += 1; b.record_frame(img(step)); b.update_obs({"vision": {"cam_head": {"color": img(step)}}, "state": {}})
    return b, server


def test_pure_wallx_episode_never_catches_up(tmp_path):
    b, server = run_episode(tmp_path, {})
    assert b.catch_up_calls == 0 and server.infers == list(range(0, 200, 16))


def test_hold_and_takeover_rows_then_back_to_wallx(tmp_path):
    # one hold row inside a chunk (sort standard g0: hold at 629, refused at 646), then a 37-row takeover
    b, server = run_episode(tmp_path, {37: 1, 100: 37})
    assert b.catch_up_calls >= 2
    assert all(b2 - a <= 16 for a, b2 in zip(server.infers, server.infers[1:]))


def test_long_host_hold_then_back_to_wallx(tmp_path):
    # sort standard g0/g2: the host held for many steps while a decision was pending, then WallX was asked again
    b, server = run_episode(tmp_path, {50: 40})
    assert b.catch_up_calls >= 2
    assert all(b2 - a <= 16 for a, b2 in zip(server.infers, server.infers[1:]))


def test_a_replay_prefix_hands_over_with_frame_0_from_the_first_update(tmp_path):
    """review.replay_prefix (sort WallX round 2 precheck): the runtime replays 318 recorded rows without asking WallX; the
    acks still bring every head frame, and update_obs comes only at step 0 and at the handover. The first call then
    catches up over the episode's real frames. Without the step-0 update frame 0 is missing and the call fails."""
    from oeh_backend_wallx.memory_client import KFMemClientState
    img = lambda f: np.full((4, 4, 3), f % 251, np.uint8)
    for first_update in (True, False):
        b, _, _ = make(tmp_path / str(first_update))
        server = ProtocolServer()
        b.client = server
        b.memory_factory = lambda c, k: KFMemClientState(k, capacity=c)
        b.reset()
        if first_update:
            b.update_obs({"vision": {"cam_head": {"color": img(0)}}, "state": {}})
        for step in range(1, 319):
            b.record_frame(img(step))
        b.update_obs({"vision": {"cam_head": {"color": img(318)}}, "state": {}})
        if not first_update:
            with pytest.raises(ValueError, match="frames are missing"):
                b.get_action()
            continue
        assert len(b.get_action()) > 0
        assert server.infers == list(range(16, 318, 16)) + [318] and b.catch_up_calls == 19
