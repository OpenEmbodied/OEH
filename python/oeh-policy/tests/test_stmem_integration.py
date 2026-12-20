"""review-stmem packet/tool routing without a model account or simulator."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from oeh_policy.contracts import validate_config
from oeh_policy.runtime import Runtime
from oeh_policy.teacher import TeacherBrain, runtime_tool


@pytest.mark.asyncio
async def test_review_stmem_packet_precedes_context_and_does_not_leak_truth(config, backend, tmp_path):
    template = json.loads((Path(__file__).parents[1]/"examples/openwam-review-stmem.template.json").read_text())
    calibration = tmp_path/"calibration.json"
    calibration.write_text(json.dumps({"cam_head": {"K": [[100, 0, 8], [0, 100, 6], [0, 0, 1]],
        "world_from_camera": np.eye(4).tolist(), "frame_id": "world", "convention": "opencv", "units": "m"}}))
    kernel = tmp_path/"kernel"; kernel.write_text("fixture")
    config.update(mode="review-stmem", review=template["review"], stmem=template["stmem"], kernel=str(kernel))
    config["stmem"]["calibration_file"] = str(calibration)
    config["stmem"]["identity_mode"] = "legacy"  # This test isolates packet routing; strict lifecycle has dedicated coverage.
    checked = validate_config(config)
    assert checked["mode"] == "review-stmem"
    runtime = Runtime(config, backend)
    runtime.client = SimpleNamespace(call=AsyncMock())
    obs = {"vision": {c: {"color": np.zeros((12, 16, 3), np.uint8), "oracle": "SECRET"} for c in runtime.contract.review_cameras},
           "state": {"left_ee_pose": [0, 0, .5, 1, 0, 0, 0], "right_ee_pose": [0, 0, .5, 1, 0, 0, 0],
                     "left_ee_joint_state": [1.], "right_ee_joint_state": [1.], "reward": "SECRET"},
           "instruction": "swap blocks", "native_success": "SECRET"}
    runtime.stmem.observe = AsyncMock(return_value={"entities": [{"entity_id": "entity_1"}]})
    from oeh_policy.robodojo_clock import RoboDojoClock
    obs["simulation_clock"] = RoboDojoClock(SimpleNamespace(sim=SimpleNamespace(_sim_step_counter=500,physics_dt=.004))).sample()
    await runtime.update_obs(obs)
    assert "SECRET" not in str(runtime.observation) and "SECRET" not in str(backend.updates)
    runtime.stmem.observe = AsyncMock(return_value={"entities": [{"entity_id": "entity_1"}]})
    runtime.review.candidate = [obs["state"]]
    runtime.review.candidate_id = "candidate"
    runtime.review.observation_id = "observation"
    runtime.client = SimpleNamespace(call=AsyncMock())
    await runtime._review_wake("request", None)
    packet = runtime.review.packet
    assert next(iter(packet)) == "spatial_context"
    assert "SECRET" not in json.dumps(packet)
    # Native observations commit memory before a decision; decisions never resample it.
    runtime.stmem.observe = AsyncMock(return_value={"entities": [{"entity_id": "entity_2"}]})
    await runtime.update_obs(obs)
    await runtime._review_packet()
    packet = runtime.review.packet
    assert next(iter(packet)) == "spatial_context"
    assert packet["spatial_context"] == {"entities": [{"entity_id": "entity_2"}]}
    runtime.stmem.observe.assert_awaited_once_with(packet["sim_time_s"])
    assert runtime.spatial_observation_sequence==2
    assert backend.calls == 1
    schema = runtime_tool(runtime)["parameters"]
    assert "anyOf" in schema["properties"]["action"]


@pytest.mark.asyncio
async def test_memory_query_returns_to_model_without_action_or_invalid_count(tmp_path):
    brain = TeacherBrain.__new__(TeacherBrain)
    packet = {"request_id": "r", "decision": 1, "sim_time_s": 2., "spatial_context": {"entities": []}}
    closed = {"value": False}
    state = SimpleNamespace(closed=lambda _: closed["value"])
    query = {"kind": "memory_query", "operation": "resolve", "entity_id": None, "text": "block", "start": None, "end": None}
    async def execute_query(*args):
        closed["value"] = True
        return {"status": "not_observed"}
    brain.runtime = SimpleNamespace(output=tmp_path, review=state, stmem=SimpleNamespace(query=execute_query),
        cfg={"stmem": {"max_query_calls": 2}}, emit=lambda *args: None)
    from oeh_policy.memory.episode_memory import EpisodeMemory
    brain.runtime.memory = EpisodeMemory(tmp_path / 'episode-memory')
    brain.runtime.stmem.read_scene_frame = AsyncMock(return_value={'status': 'not_observed', 'snapshot': None})
    brain.runtime.memory.observe(packet, {})
    brain.runtime.stmem.read_snapshot = AsyncMock(return_value={'status': 'ok', 'snapshot': {'entities': []}})
    brain.runtime.stmem.set_working_set = AsyncMock()
    brain.views = 3; brain.invalid = 0; brain.cfg = {}
    packets, answers = [], []
    brain.conversation = SimpleNamespace(add_packet=lambda *args: packets.append(args), add_error=answers.append)
    brain._call = AsyncMock(return_value={"arguments": json.dumps({"action": query,"stmem_working_set":{"phase":"inspect","entity_ids":[],"reason":"Resolve objects"}})})
    brain._propose = AsyncMock()
    await brain._decide(None, packet, [])
    assert json.loads(answers[0])["memory_result"]["status"] == "not_observed"
    assert brain.invalid == 0
    brain._propose.assert_not_called()
