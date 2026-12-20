"""The policy entry gives every episode after the first its own evidence sidecar path; the first is unchanged."""
import importlib
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def load(monkeypatch, events):
    seen = []
    fake = types.ModuleType("oeh_policy.deploy")
    fake.eval_one_episode = lambda env, client: seen.append(__import__("os").environ.get("OEH_EVAL_EVENTS"))
    monkeypatch.setitem(sys.modules, "oeh_policy", types.ModuleType("oeh_policy"))
    monkeypatch.setitem(sys.modules, "oeh_policy.deploy", fake)
    if events is None:
        monkeypatch.delenv("OEH_EVAL_EVENTS", raising=False)
    else:
        monkeypatch.setenv("OEH_EVAL_EVENTS", str(events))
    sys.modules.pop("deploy", None)
    return importlib.import_module("deploy"), seen


def test_two_calls_get_two_paths_and_the_first_is_unchanged(tmp_path, monkeypatch):
    events = tmp_path / "run" / "events.jsonl"
    mod, seen = load(monkeypatch, events)
    mod.eval_one_episode(None, None)
    mod.eval_one_episode(None, None)
    mod.eval_one_episode(None, None)
    assert seen == [str(events), str(tmp_path / "run" / "episode-0002" / "events.jsonl"),
                    str(tmp_path / "run" / "episode-0003" / "events.jsonl")]


def test_without_the_variable_nothing_changes(monkeypatch):
    mod, seen = load(monkeypatch, None)
    mod.eval_one_episode(None, None)
    mod.eval_one_episode(None, None)
    assert seen == [None, None]


def test_encoded_vision_images_are_decoded_and_raw_rgb_passes_through(monkeypatch):
    import io
    import numpy as np
    from PIL import Image

    raw_rgb = np.full((8, 10, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(raw_rgb).save(buf, format="PNG")
    png_bytes = buf.getvalue()
    uint8_1d = np.frombuffer(png_bytes, dtype=np.uint8)

    received = []
    fake = types.ModuleType("oeh_policy.deploy")
    fake.eval_one_episode = lambda env, client: received.append(env.get_obs())
    monkeypatch.setitem(sys.modules, "oeh_policy", types.ModuleType("oeh_policy"))
    monkeypatch.setitem(sys.modules, "oeh_policy.deploy", fake)
    sys.modules.pop("deploy", None)
    mod = importlib.import_module("deploy")

    class FakeEnv:
        def __init__(self, obs):
            self._obs = obs

        def get_obs(self):
            return self._obs

    # 1. Encoded 1-D uint8 array and raw PNG bytes are decoded to (H, W, 3) uint8 RGB
    enc_obs = {
        "vision": {
            "cam_head": {"color": uint8_1d},
            "cam_left_wrist": {"color": png_bytes},
        },
        "state": {},
    }
    mod.eval_one_episode(FakeEnv(enc_obs), None)
    out = received[-1]
    assert out["vision"]["cam_head"]["color"].shape == (8, 10, 3)
    assert out["vision"]["cam_head"]["color"].dtype == np.uint8
    assert np.array_equal(out["vision"]["cam_head"]["color"], raw_rgb)
    assert np.array_equal(out["vision"]["cam_left_wrist"]["color"], raw_rgb)

    # 2. Raw 3-D RGB ndarray passes through completely untouched
    plain_obs = {"vision": {"cam_head": {"color": raw_rgb}}, "state": {}}
    mod.eval_one_episode(FakeEnv(plain_obs), None)
    assert received[-1] is plain_obs
