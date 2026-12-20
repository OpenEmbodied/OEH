from perception_memory_helpers import observe_with_memory
from oeh_policy.memory.spatial_service import SpatialMemoryService
"""Geometry, identity and chronology regressions without GPU/model downloads."""
import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from oeh_policy.stmem import SpatialMemory
from oeh_policy.stmem_geometry import backproject, fit_box, angular_velocity
from oeh_policy.stmem_perception import PerceptionWorker
from oeh_policy.stmem_runtime import SpatialWorkerClient, validate_stmem


def observation(t=0., x=0., complete="complete", confidence=.8, feature=None):
    return {"time": t, "frame_id": "world", "label": "block", "confidence": confidence,
            "completeness": complete, "frontality": .8, "crop_path": "crop.png", "description": "red textured block",
            "feature": feature or [1., 0.], "box": {"center": [x, 0., 1.], "dimensions": [.08, .05, .03], "R": np.eye(3).tolist()}}


@pytest.mark.parametrize('seeded', [False, True])
@pytest.mark.parametrize('invalid', ['rotation', 'center', 'dimensions', 'confidence', 'timestamp'])
def test_rejected_batch_does_not_advance_or_partially_mutate_memory(tmp_path, seeded, invalid):
    memory = SpatialMemory(tmp_path)
    if seeded:
        memory.update([observation(0)], 0, sample_index=0)
    before = copy.deepcopy((getattr(memory, 'last_time_s', None), memory.sample_index,
                            memory.entities, memory.completeness_reviews))
    files = {str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()}
    good, bad = observation(10), observation(10)
    if invalid == 'rotation':
        bad['box']['R'] = np.zeros((3, 3)).tolist()
    elif invalid == 'center':
        bad['box']['center'][0] = float('nan')
    elif invalid == 'dimensions':
        bad['box']['dimensions'][0] = -.1
    elif invalid == 'confidence':
        bad['confidence'] = 1.1
    else:
        bad['time'] = 9
    batch = [good, bad]
    with pytest.raises(ValueError):
        memory.update(batch, 10, sample_index=20)
    assert (getattr(memory, 'last_time_s', None), memory.sample_index,
            memory.entities, memory.completeness_reviews) == before
    assert {str(path.relative_to(tmp_path)): path.read_bytes() for path in tmp_path.rglob('*') if path.is_file()} == files
    assert 'observation_id' not in good and 'observation_id' not in bad
    # A rejected future batch must not prevent a subsequent valid earlier batch.
    assert memory.update([observation(5)], 5, sample_index=1)[0] is not None
    assert memory.last_time_s == 5 and memory.sample_index == 1


def test_metric_projection_rejects_background_and_placeholder():
    depth = np.ones((10, 10)); depth[0, 0] = 8
    k = np.array([[100., 0, 5], [0, 100., 5], [0, 0, 1]])
    t = np.eye(4); t[0, 3] = 2
    points, retained = backproject(depth, np.ones_like(depth), k, t)
    assert retained == .99
    assert np.allclose(points[:, 2], 1)
    assert np.mean(points[:, 0]) > 1.9
    with pytest.raises(ValueError, match="placeholder"):
        backproject(depth, np.ones_like(depth), np.eye(3), t)


def test_full_3d_rotation_and_angular_velocity():
    rng = np.random.default_rng(7)
    points = rng.uniform(-1, 1, (10000, 3))*[.10, .04, .02]
    r = Rotation.from_euler("xyz", [35, 20, 15], degrees=True).as_matrix()
    box = fit_box(points @ r.T+[1, 2, 3], reference=r)
    assert np.allclose(box["center"], [1, 2, 3], atol=.005)
    assert np.allclose(box["R"], r, atol=.02)
    assert np.allclose(box["dimensions"], [.2, .08, .04], atol=.006)
    omega = angular_velocity(np.eye(3), Rotation.from_rotvec([0, np.pi/2, 0]).as_matrix(), 2)
    assert np.allclose(omega, [0, np.pi/4, 0])


def test_partial_updates_motion_but_does_not_shrink_shape(tmp_path):
    memory = SpatialMemory(tmp_path)
    eid = memory.update([observation()], 0)[0]
    partial = observation(1, .02, "partial", .99)
    partial["box"]["dimensions"] = [.04, .03, .01]
    assert memory.update([partial], 1) == [eid]
    state = memory.query("current", eid, now=2)
    assert state["model_dimensions"] == [.08, .05, .03]
    assert state["box"]["center"][0] == .02
    assert state["velocity_m_s"][0] == .02
    assert state["age_s"] == 1


def test_complete_wins_and_revision_preserves_motion(tmp_path):
    memory = SpatialMemory(tmp_path)
    eid = memory.update([observation(complete="partial", confidence=.99)], 0)[0]
    full = observation(1, .01, confidence=.7)
    memory.update([full], 1)
    assert memory.entities[eid]["best_observation"]["confidence"] == .7
    q = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    memory.revise_frame(eid, q, reason="canonical front corrected")
    history = memory.query("trajectory", eid)["states"]
    assert all(np.allclose(s["box"]["R"], q) for s in history)
    assert history[1]["box"]["center"][0] == .01
    assert history[0]["revision"] == 2  # shape improvement followed by canonical-axis revision
    raw = [json.loads(line) for line in (tmp_path/"history.jsonl").read_text().splitlines()]
    first = next(r for r in raw if r["kind"] == "observation")
    assert np.allclose(first["payload"]["observation"]["box"]["R"], np.eye(3))


def test_unseen_not_absent_reentry_ambiguous_new_id(tmp_path):
    memory = SpatialMemory(tmp_path)
    old = memory.update([observation()], 0)[0]
    memory.update([], 1, visibility={old: "out_of_view"})
    assert memory.query("current", old, now=1)["time"] == 0
    seen = []
    new = memory.update([observation(2, .01)], 2, reidentify=lambda evidence: seen.append(evidence))[0]
    assert new != old and seen
    assert len(memory.resolve("block")["alternatives"]) == 1
    assert memory.resolve("block")["unmatched"]["allowed"]
    assert memory.query("at", old, start=1)["exact_observation"] is False


def test_reentry_positive_texture_judgment_keeps_id(tmp_path):
    memory = SpatialMemory(tmp_path)
    old = memory.update([observation()], 0)[0]
    memory.update([], 1)
    assert memory.update([observation(2)], 2, reidentify=lambda evidence: old) == [old]


def test_distinct_simultaneous_instances_never_collapse(tmp_path):
    memory = SpatialMemory(tmp_path)
    first = memory.update([observation()], 0)[0]
    ids = memory.update([observation(1, .01), observation(1, -.01)], 1)
    assert len(set(ids)) == 2 and first in ids


def test_worker_fuses_masks_and_keeps_evidence(tmp_path):
    class Models:
        def infer(self, rgb, k, labels):
            mask = np.zeros(rgb.shape[:2], bool); mask[2:8, 2:8] = True
            return rgb, np.ones(rgb.shape[:2]), k, [{"mask": mask, "label": "block", "confidence": .9}]
    rgb = np.full((10, 10, 3), 100, np.uint8)
    file = tmp_path/"input.npz"
    np.savez(file, rgb=rgb, K=[[100, 0, 5], [0, 100, 5], [0, 0, 1]], world_from_camera=np.eye(4))
    worker = PerceptionWorker({"identity_mode":"legacy","labels": ["block"]}, tmp_path/"worker", models=Models())
    service = SpatialMemoryService(tmp_path / "worker" / "memory", {"observation_confidence_threshold": .6})
    result = observe_with_memory(worker, service, {"input": str(file), "time": 0, "frame_id": "world", "camera": "head"})
    assert len(result["context"]["entities"]) == 1
    assert list((tmp_path/"worker").rglob("object-000.png"))


@pytest.mark.asyncio
async def test_hung_worker_is_killed_and_request_is_bounded(tmp_path):
    client = SpatialWorkerClient.__new__(SpatialWorkerClient);client.geometry_store=None
    client.failed = False; client.lock = asyncio.Lock(); client.stderr = None
    import sys
    client.process = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(20)",
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, start_new_session=True)
    with pytest.raises(asyncio.TimeoutError):
        await client.request({"operation": "query"}, .05)
    assert client.process.returncode is not None and client.failed


def test_120s_budget_validation():
    cfg = {"stmem": {key: "/fixture" for key in ("python", "da3_checkpoint", "sam3_checkpoint", "calibration_file")},
           "review": {"teacher": {"api": "codex_app_server"}, "call_seconds": 90, "first_call_extra_seconds": 0, "hold_reserve_s": 12}}
    cfg["stmem"]["labels"]=["block"]
    assert validate_stmem(cfg)["perception_seconds"] == 20
    cfg["review"]["call_seconds"] = 110
    with pytest.raises(ValueError, match="120"):
        validate_stmem(cfg)
