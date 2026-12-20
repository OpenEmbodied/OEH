"""pour_locate adds the bottle and cup labels without touching the shared tables' existing entries. Since D3 the labels, the
locator class and the service entry are the Provider's (`locate_pour`); the old names in `pour_locate` forward to it."""
import contextlib
import json
import sys
import tempfile
import threading

import numpy as np
import pytest

pytest.importorskip("cv2")

from oeh_policy.contracts import CAMERAS, STATE  # noqa: E402
from oeh_policy.perception import locate_pour, locate_service, pose_locate, pour_locate, review_locate  # noqa: E402
from oeh_policy.perception import pose_geometry as geo  # noqa: E402
from oeh_policy.perception.pose_library import CLASS_OF, Library  # noqa: E402

REGISTERS = pytest.mark.parametrize("register", [pour_locate.register, locate_pour.register], ids=["old-name", "provider"])


@REGISTERS
def test_register_adds_the_two_labels_and_keeps_the_rest(register):
    before = dict(CLASS_OF), dict(locate_service.PROMPTS)
    register()
    register()  # twice is the same
    assert CLASS_OF["bottle"] == "bottle" and CLASS_OF["cup"] == "cup"
    assert locate_service.PROMPTS["cup"] == ("mug", "cup", "wine glass")
    assert {k: v for k, v in CLASS_OF.items() if k in before[0]} == before[0]
    assert {k: v for k, v in locate_service.PROMPTS.items() if k in before[1]} == before[1]


@REGISTERS
def test_a_label_taken_with_another_meaning_is_refused(register):
    CLASS_OF["cup"] = "bowl"
    try:
        with pytest.raises(ValueError, match="already taken"):
            register()
    finally:
        CLASS_OF["cup"] = "cup"


def test_the_cup_kind_comes_from_the_fitted_instance():
    assert pour_locate.cup_kind_of({"instance": "goblet_6"}) == "goblet"
    assert pour_locate.cup_kind_of({"instance": "mug_15"}) == "mug"
    assert pour_locate.cup_kind_of(None) is None


# ---- D3: the locator is the default Locator handed in by the Provider; the old entry names forward to it

def test_the_provider_hands_the_body_the_default_locator():
    cls = locate_pour.locator()
    assert cls is locate_pour.locator() and cls.__name__ == "PourLocator"
    assert cls.__bases__ == (pose_locate.Locator,)
    built = pour_locate.locator_class(pose_locate.Locator, pose_locate.confidence_of)  # the body on the base it is given
    assert built is not cls and built.__bases__ == cls.__bases__ and set(vars(built)) == set(vars(cls))


def test_main_serves_the_pour_locator_from_the_default_service(monkeypatch):
    seen = []
    monkeypatch.setattr(pose_locate, "Locator", pose_locate.Locator)  # main() replaces it for its process: restored after the test
    monkeypatch.setattr(locate_service, "main", lambda: seen.append((pose_locate.Locator, list(sys.argv))))
    monkeypatch.setattr(sys, "argv", ["pour_locate", "--socket", "/x"])
    pour_locate.main()  # the old entry (python -m oeh_policy.perception.pour_locate)
    assert seen == [(locate_pour.locator(), ["pour_locate", "--socket", "/x", "--labels", "bottle,cup"])]
    assert locate_service.PROMPTS["bottle"] == ("bottle", "wine bottle")
    monkeypatch.setattr(sys, "argv", ["pour_locate", "--labels", "cup"])
    locate_pour.main()
    assert seen[-1] == (locate_pour.locator(), ["pour_locate", "--labels", "cup"])


# G6 (D3): the real PourLocator in the real locate service, over a UNIX socket, on a synthetic pour library and frames (SAM3 replaced
# by masks by colour); the answer over the socket is the service's direct answer, and the readings land on the placed objects

def _prism(r, h, n=16):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.stack([r * np.cos(a), r * np.sin(a)], 1)
    v = np.concatenate([np.c_[ring, np.zeros(n)], np.c_[ring, np.full(n, h)], [[0, 0, 0], [0, 0, h]]])
    f = [t for i in range(n) for j in [(i + 1) % n] for t in ([i, j, n + i], [j, n + j, n + i], [2 * n, j, i], [2 * n + 1, n + i, n + j])]
    return v, np.array(f)


def _library(path):
    items = {"bottle_0": ("bottle", _prism(0.035, 0.25)), "mug_0": ("cup", _prism(0.04, 0.095)), "goblet_0": ("cup", _prism(0.033, 0.15, 20))}
    json.dump({k: {"class": c, "places": {"up": [1, 0, 0, 0]}} for k, (c, _) in items.items()}, open(f"{path}/library.json", "w"))
    np.savez(f"{path}/library.npz", **{f"{k}__v": m[0] for k, (_, m) in items.items()}, **{f"{k}__f": m[1] for k, (_, m) in items.items()})
    return {k: m for k, (_, m) in items.items()}


COLOUR = {"bottle": (200, 30, 30), "wine bottle": (200, 30, 30), "mug": (30, 30, 200), "cup": (30, 30, 200), "wine glass": (30, 30, 200)}
STATE_ = {"left_ee_pose": np.array(geo.wrist_looking((0.0, 0.05, 0.8), 0.45, 45.0, 20.0)),
          "right_ee_pose": np.array(geo.wrist_looking((0.0, 0.0, 0.8), 0.45, 40.0, -25.0)),
          "left_ee_joint_state": np.zeros(8), "right_ee_joint_state": np.zeros(8)}


class ColourSam3:
    """LocalSam3's three members sam3_candidates uses; a prompt's mask is the pixels of its object's colour."""

    def _state_for(self, pixels):
        return pixels

    def _autocast(self):
        return contextlib.nullcontext()

    @property
    def _processor(self):
        class P:
            def set_text_prompt(self, prompt, state):
                mask = (state == np.array(COLOUR[prompt], dtype=np.uint8)).all(axis=-1)
                return {"masks": mask[None, None], "scores": np.array([0.9])}
        return P()


def test_the_pour_service_answers_over_a_socket_as_its_direct_answer(tmp_path):
    meshes = _library(tmp_path)
    placed = {"bottle": ("bottle_0", 0.08, 0.02), "cup": ("mug_0", -0.10, 0.04)}
    views = geo.views_of(STATE_)
    images = {}
    for cam in CAMERAS:
        image = np.full(geo.SHAPE + (3,), 120, np.uint8)
        for label, (name, x, y) in placed.items():
            v, f = meshes[name]
            image[geo.silhouette(views[cam], v, f, np.eye(3), np.array([x, y, geo.TABLE_Z]), geo.Crop(0, geo.SHAPE[0], 0, geo.SHAPE[1]))] = COLOUR[label]
        images[cam] = image
    observation = {"vision": {c: {"color": images[c]} for c in CAMERAS}, "state": {k: STATE_[k] for k in STATE}}
    locate_pour.register()
    library = Library(str(tmp_path))
    make = lambda: pour_locate.pour_locator(list(pour_locate.LABELS), library)  # noqa: E731 - the old name, as h100_equiv.py builds it
    path = tempfile.mkdtemp(dir="/tmp") + "/s"
    server = locate_service.Service(path, ColourSam3(), locate_service.Episodes(make))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        for label, (name, x, y) in placed.items():
            params = {"attempt": "a", "t": 3, "label": label, "cameras": None, "near": None, "crops": False}
            direct, direct_detail = locate_service.answer(locate_service.Episodes(make), ColourSam3(), dict(params), observation)
            reading, detail = locate_service.locate(path, dict(params), review_locate.pack(observation))
            assert reading == direct and {k: v for k, v in detail.items() if k != "seconds"} == {k: v for k, v in direct_detail.items() if k != "seconds"}
            assert reading["instance"] == name and reading["kind"] == ("bottle" if label == "bottle" else "mug")
            assert np.hypot(reading["pos"][0] - x, reading["pos"][1] - y) < 0.005 and reading["lifted_m"] == 0.0
    finally:
        server.shutdown()
        server.server_close()
