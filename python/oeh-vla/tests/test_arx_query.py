"""The ARX X5 perception surface: back-projection geometry and the four query bodies.

The geometry cases are the ones worth the file. A back-projection with the wrong camera
convention does not fail — it returns a full, finite, plausible-looking point cloud
sitting on the far side of the camera, and every placement height computed from it is
wrong by twice the camera's altitude. So the acceptance check is a flat plane at a
known height read through a camera at a known height, asserted to land on z = 0, plus
the same data through the OpenCV convention asserted **not** to. That pins the default
as load-bearing rather than incidental.

No kernel is booted here: the capability bodies are driven directly with an `ExecCtx`
over a fixture client, which is also the only way to assert what `plugin/register` put
on the wire.
"""

from __future__ import annotations

import asyncio
import json

import numpy as np
import pytest
from oeh_sdk import ExecCtx, protocol as P

from oeh_vla.arx_depth import map_region, preview_to_full, tool_error, world_from_depth
from oeh_vla.arx_query import (
    PLACEMENT_SAMPLE_KIND,
    PLACEMENT_SAMPLE_SCHEMA,
    ArxEnvState,
    ArxQueryPlugin,
    artifact_name,
)

CAMERA_Z = 0.8
PLANE_DEPTH = 0.8
K = np.array([[200.0, 0.0, 31.5], [0.0, 200.0, 23.5], [0.0, 0.0, 1.0]])
CAM2WORLD = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, CAMERA_Z], [0.0, 0.0, 0.0, 1.0]]
)


def camera_meta(depth: np.ndarray, *, convention: str = "gl", intrinsics=K, extrinsics=CAM2WORLD):
    return {
        "intrinsic_matrix": np.asarray(intrinsics, float).tolist(),
        "cam2world": np.asarray(extrinsics, float).tolist(),
        "height": int(depth.shape[0]),
        "width": int(depth.shape[1]),
        "convention": convention,
        "depth_unit": "metre",
        "frame": "environment_origin",
    }


def flat_plane(h: int = 48, w: int = 64, depth: float = PLANE_DEPTH) -> np.ndarray:
    return np.full((h, w), float(depth), np.float32)


class FixtureClient:
    """Just enough of `Client` to register a plugin and capture what it sent.

    Modelled on `oeh-sdk/tests/test_plugin.py::_StubClient`: the register reply carries
    a heartbeat period long enough that the beat loop never fires during a test.
    """

    def __init__(self):
        self.closed = asyncio.Event()
        self.calls: list[tuple[str, dict]] = []

    def on_request(self, method, handler):
        pass

    def on_notification(self, method, handler):
        pass

    def notify(self, method, params=None):
        self.calls.append((method, params))

    async def call(self, method, params=None, timeout=None):
        self.calls.append((method, params))
        if method == P.PLUGIN_REGISTER:
            return {"fiber_id": 5, "state": "active", "streams": [], "heartbeat_ms": 100_000}
        return {}

    def of(self, method: str) -> list[dict]:
        return [params for name, params in self.calls if name == method]


class FakeQueryBackend:
    """CONTRACT section 6, read-only slice: `observe`, `status`, `episode_id`."""

    def __init__(self, *, depth=None, meta_convention="gl", intrinsics=K, extrinsics=CAM2WORLD,
                 views=("cam_high",), rgb_shape=(48, 64), step_id=7, max_episode_steps=1000):
        self.episode_id = "ep-1"
        self.step_id = int(step_id)
        self.max_episode_steps = int(max_episode_steps)
        self.depth = flat_plane(*rgb_shape) if depth is None else depth
        self.meta_convention = meta_convention
        self.intrinsics = intrinsics
        self.extrinsics = extrinsics
        self.views = tuple(views)
        self.rgb_shape = rgb_shape
        self.observes = 0
        self.steps = 0

    def observe(self, *, rgbd: bool = False):
        self.observes += 1
        h, w = self.rgb_shape
        observation = {
            "cam_high": np.zeros((h, w, 3), np.uint8),
            "cam_left_wrist": np.zeros((h, w, 3), np.uint8),
            "cam_right_wrist": np.zeros((h, w, 3), np.uint8),
            "states": [0.0] * 14,
            "eef_positions": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            "eef_quaternions_wxyz": [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]],
            "measured_gripper_openings": {"left": 0.71, "right": 0.02},
            "instruction": "tidy the table",
            "remaining_steps": self.max_episode_steps - self.step_id,
        }
        if rgbd:
            observation["camera_convention"] = self.meta_convention
            observation["rgbd"] = {
                cam: {
                    "depth": self.depth,
                    "intrinsic_matrix": self.intrinsics,
                    "cam2world": self.extrinsics,
                }
                for cam in self.views
            }
        return observation

    def status(self):
        return {
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "max_episode_steps": self.max_episode_steps,
            "remaining_steps": max(0, self.max_episode_steps - self.step_id),
            "terminated": False,
            "truncated": False,
            "native_success": False,
            "finished": False,
            "complete": False,
        }


async def registered(backend=None) -> tuple[ArxQueryPlugin, FixtureClient]:
    plugin = ArxQueryPlugin(backend if backend is not None else FakeQueryBackend())
    client = FixtureClient()
    await plugin.register(client)
    return plugin, client


def ctx_for(client: FixtureClient, params: dict) -> ExecCtx:
    return ExecCtx(client, "x-1", "t-1", params)


async def run(plugin: ArxQueryPlugin, client: FixtureClient, name: str, params: dict):
    body = plugin._caps[name].fn
    return await body(params, ctx_for(client, params))


# -- geometry ------------------------------------------------------------------------


def test_a_flat_plane_under_a_known_camera_lands_on_the_ground_in_gl():
    """The acceptance check. Camera 0.8 m up, identity rotation, a flat 0.8 m depth
    plane: in the USD/GL frame the camera looks down -z, so every point must land on
    z = 0 regardless of how far off-axis it is."""
    depth = flat_plane()
    world = world_from_depth(depth, camera_meta(depth))
    assert world is not None and world.shape == (48, 64, 3)
    assert np.isfinite(world).all()
    assert np.abs(world[..., 2]).max() < 0.05
    # x/y spread away from the principal point is real, not an artefact of z being flat.
    assert world[..., 0].max() - world[..., 0].min() > 0.1


def test_the_opencv_convention_does_not_land_on_that_plane_so_the_default_is_load_bearing():
    depth = flat_plane()
    world = world_from_depth(depth, camera_meta(depth, convention="opencv"), convention="opencv")
    assert world is not None
    # Looking down +z from 0.8 m puts the "surface" 1.6 m up: finite, plausible, wrong.
    assert np.abs(world[..., 2] - 1.6).max() < 1e-5
    assert np.abs(world[..., 2]).min() > 0.05


def test_depth_outside_the_validity_window_is_nan_not_a_point():
    depth = flat_plane()
    depth[0, 0] = 0.005  # inside the lens
    depth[0, 1] = 6.0  # the skybox
    depth[0, 2] = np.nan
    world = world_from_depth(depth, camera_meta(depth))
    assert not np.isfinite(world[0, 0]).any()
    assert not np.isfinite(world[0, 1]).any()
    assert not np.isfinite(world[0, 2]).any()
    assert np.isfinite(world[1, 1]).all()


def test_an_identity_intrinsic_matrix_is_refused_rather_than_back_projected():
    depth = flat_plane()
    assert world_from_depth(depth, camera_meta(depth, intrinsics=np.eye(3))) is None


@pytest.mark.parametrize(
    "meta_kwargs",
    [
        {"intrinsics": np.eye(2)},
        {"extrinsics": np.eye(3)},
        {"intrinsics": np.array([[-1.0, 0, 1], [0, 200.0, 1], [0, 0, 1]])},
    ],
)
def test_unusable_calibration_is_none_not_an_exception(meta_kwargs):
    depth = flat_plane()
    assert world_from_depth(depth, camera_meta(depth, **meta_kwargs)) is None


def test_a_shape_mismatch_against_the_recorded_size_is_refused():
    depth = flat_plane()
    meta = camera_meta(depth)
    meta["height"] = 47
    assert world_from_depth(depth, meta) is None


def test_a_one_dimensional_depth_buffer_is_refused():
    assert world_from_depth(np.zeros(12, np.float32), camera_meta(np.zeros((1, 12)))) is None


def test_preview_pixels_map_to_full_resolution_endpoint_to_endpoint():
    specs = {"head": {"image_shape": [1024, 1024], "preview_shape": [512, 512]}}
    assert preview_to_full(specs, "head", (0, 0)) == (0, 0)
    assert preview_to_full(specs, "head", (511, 511)) == (1023, 1023)
    # An unknown view has no scaling to apply and must not invent one.
    assert preview_to_full(specs, "left_wrist", (7, 9)) == (7, 9)
    assert preview_to_full(None, "head", (7, 9)) == (7, 9)


def test_top_surface_median_reads_the_upper_mode_not_the_whole_region():
    """A bbox around a shelf is mostly floor. `top_surface_median` must answer 'the top
    face', which the whole-region median never does."""
    world = np.zeros((10, 10, 3), np.float32)
    world[..., 2] = 0.0
    world[0, :5, 2] = 1.0  # 5 of 100 points, i.e. exactly the top 5 %
    region = map_region(world, (0, 0, 9, 9), 64)
    assert region["valid_points"] == 100
    assert region["xyz_median"][2] == pytest.approx(0.0)
    assert region["top_surface_median"][2] == pytest.approx(1.0)
    assert region["xyz_max"][2] == pytest.approx(1.0)


def test_map_region_reports_no_valid_world_points_rather_than_an_empty_statistic():
    world = np.full((4, 4, 3), np.nan, np.float32)
    region = map_region(world, (0, 0, 3, 3), 64)
    assert region["success"] is False
    assert region["error"]["code"] == "no_valid_world_points"


def test_sampled_points_are_plain_python_numbers():
    depth = flat_plane()
    world = world_from_depth(depth, camera_meta(depth))
    region = map_region(world, (0, 0, 47, 63), 8)
    assert len(region["points"]) == 8
    for value in region["xyz_median"] + region["top_surface_median"] + region["points"][0]:
        assert type(value) is float
    assert type(region["valid_points"]) is int
    json.dumps(region, allow_nan=False)


# -- capability surface --------------------------------------------------------------


async def test_the_four_query_capabilities_are_declared_with_the_contract_schemas():
    plugin, client = await registered()
    try:
        (params,) = client.of(P.PLUGIN_REGISTER)
        declared = {c["name"]: c for c in params["capabilities"]}
        assert set(declared) == {
            "arx_x5_render",
            "arx_x5_view_env_state",
            "arx_x5_sample_world_xyz",
            "arx_x5_query_world_map",
        }
        for decl in declared.values():
            assert (decl["class"], decl["risk_level"]) == ("query", "none")
            assert decl["lease_ttl_s"] == 0.0
        assert declared["arx_x5_render"]["params_schema"] == {
            "type": "object",
            "additionalProperties": False,
            "properties": {},
        }
        assert declared["arx_x5_view_env_state"]["params_schema"] == {
            "type": "object",
            "additionalProperties": False,
            "properties": {"step": {"type": "integer"}},
        }
        assert declared["arx_x5_sample_world_xyz"]["params_schema"] == {
            "type": "object",
            "additionalProperties": False,
            "required": ["view", "pixels"],
            "properties": {
                "view": {"type": "string", "enum": ["head", "left_wrist", "right_wrist"]},
                "pixels": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 128,
                    "items": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 2,
                        "maxItems": 2,
                    },
                },
                "step": {"type": "integer"},
                "neighborhood": {"type": "integer", "minimum": 0, "maximum": 32},
            },
        }
        assert declared["arx_x5_query_world_map"]["params_schema"] == {
            "type": "object",
            "additionalProperties": False,
            "required": ["view", "bbox"],
            "properties": {
                "view": {"type": "string", "enum": ["head", "left_wrist", "right_wrist"]},
                "bbox": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "minItems": 4,
                    "maxItems": 4,
                },
                "step": {"type": "integer"},
                "max_points": {"type": "integer", "minimum": 1, "maximum": 512},
                "label": {"type": "string", "minLength": 1, "maxLength": 64},
            },
        }
        assert params["manifest"]["provide"] == ["adapter.arx_x5.query"]
    finally:
        await plugin.unregister()


async def test_render_records_a_step_without_stepping_the_backend():
    backend = FakeQueryBackend(views=("cam_high", "cam_left_wrist", "cam_right_wrist"))
    plugin, client = await registered(backend)
    try:
        assert await run(plugin, client, "arx_x5_render", {}) == {"success": True, "step_idx": 0}
        assert await run(plugin, client, "arx_x5_render", {}) == {"success": True, "step_idx": 1}
        assert backend.observes == 2 and backend.steps == 0
        record = plugin.env_state.get()
        assert record.native_step == backend.step_id and record.episode_id == "ep-1"
        assert record.state["has_depth"] == {"head": True, "left_wrist": True, "right_wrist": True}
        assert record.state["view_specs"]["head"]["image_shape"] == [48, 64]
        # The MEASURED opening, not states[6]: CONTRACT section 2.1.
        assert record.state["robot_state"]["measured_gripper_openings"] == {"left": 0.71, "right": 0.02}
    finally:
        await plugin.unregister()


async def test_view_env_state_returns_the_record_and_base64_previews():
    plugin, client = await registered()
    try:
        await run(plugin, client, "arx_x5_render", {})
        result = await run(plugin, client, "arx_x5_view_env_state", {"step": -1})
        assert result["success"] is True and result["step"] == 0
        assert result["image_encoding"] == "base64_png"
        assert artifact_name("head", "preview") in result["artifacts"]
        for slot in ("_image_bytes", "_image_cam_bytes", "_image_wrist_bytes"):
            assert isinstance(result[slot], str) and result[slot]
        json.dumps(result, allow_nan=False)
    finally:
        await plugin.unregister()


async def test_view_env_state_on_a_step_that_was_never_recorded_is_an_error_envelope():
    plugin, client = await registered()
    try:
        result = await run(plugin, client, "arx_x5_view_env_state", {"step": 9})
        assert result["success"] is False and result["error"]["code"] == "state_not_found"
    finally:
        await plugin.unregister()


async def test_sample_world_xyz_reads_the_plane_through_the_preview_coordinates():
    plugin, client = await registered()
    try:
        await run(plugin, client, "arx_x5_render", {})
        result = await run(
            plugin, client, "arx_x5_sample_world_xyz", {"view": "head", "pixels": [[10, 20], [0, 0]]}
        )
        assert result["success"] is True and result["preview_shape"] == [48, 64]
        assert [s["pixel"] for s in result["samples"]] == [[10, 20], [0, 0]]
        for sample in result["samples"]:
            assert sample["valid"] is True
            assert abs(sample["xyz"][2]) < 0.05
            assert type(sample["xyz"][0]) is float
        json.dumps(result, allow_nan=False)
    finally:
        await plugin.unregister()


# -- the error envelope --------------------------------------------------------------


async def test_every_contract_error_code_is_reachable():
    """One refusal per code, so none of them is a branch nobody can trigger."""
    backend = FakeQueryBackend()
    plugin, client = await registered(backend)
    seen: dict[str, dict] = {}

    async def refusal(name, params):
        result = await run(plugin, client, name, params)
        assert result["success"] is False, (name, params, result)
        seen[result["error"]["code"]] = result
        return result

    try:
        # Nothing recorded yet.
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0, 0]]})
        await run(plugin, client, "arx_x5_render", {})
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0, 0]], "step": 99})
        await refusal("arx_x5_sample_world_xyz", {"view": "belly", "pixels": [[0, 0]]})
        await refusal("arx_x5_sample_world_xyz", {"view": "left_wrist", "pixels": [[0, 0]]})
        await refusal(
            "arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0, 0]], "neighborhood": 99}
        )
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": []})
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0]]})
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[900, 0]]})
        await refusal("arx_x5_query_world_map", {"view": "head", "bbox": [0, 0, 4]})
        await refusal("arx_x5_query_world_map", {"view": "head", "bbox": [0, 0, 900, 900]})

        # An unreadable artifact: the stored depth is a thunk that raises, which is how
        # a lazily materialised buffer fails in the field.
        record = plugin.env_state.get()

        def unreadable():
            raise OSError("depth buffer vanished")

        record.artifacts[artifact_name("head", "depth")] = unreadable
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0, 0]]})

        # Unusable calibration on an otherwise complete record.
        record.artifacts[artifact_name("head", "depth")] = flat_plane()
        record.artifacts[artifact_name("head", "camera_meta")] = camera_meta(
            flat_plane(), intrinsics=np.eye(3)
        )
        await refusal("arx_x5_sample_world_xyz", {"view": "head", "pixels": [[0, 0]]})

        # A bbox over a region with no surface.
        record.artifacts[artifact_name("head", "camera_meta")] = camera_meta(flat_plane())
        record.artifacts[artifact_name("head", "depth")] = np.full((48, 64), np.nan, np.float32)
        await refusal("arx_x5_query_world_map", {"view": "head", "bbox": [0, 0, 4, 4]})

        assert set(seen) == {
            "state_not_found",
            "view_not_found",
            "no_depth",
            "artifact_unreadable",
            "no_calibration",
            "invalid_neighborhood",
            "invalid_pixels",
            "invalid_pixel",
            "pixel_out_of_bounds",
            "invalid_bbox",
            "bbox_out_of_bounds",
            "no_valid_world_points",
        }
        for code in ("no_calibration", "pixel_out_of_bounds", "no_valid_world_points"):
            envelope = seen[code]
            assert set(envelope) >= {"success", "error"}
            assert set(envelope["error"]) >= {"code", "message"}
            assert isinstance(envelope["error"]["message"], str) and envelope["error"]["message"]
            json.dumps(envelope, allow_nan=False)
    finally:
        await plugin.unregister()


def test_the_error_envelope_shape_is_uniform():
    envelope = tool_error("no_depth", "nothing here", view="head", step=3)
    assert envelope == {
        "success": False,
        "error": {"code": "no_depth", "message": "nothing here", "view": "head", "step": 3},
    }


# -- the placement sample event ------------------------------------------------------


async def test_query_world_map_with_a_label_emits_exactly_one_placement_sample():
    plugin, client = await registered()
    try:
        await run(plugin, client, "arx_x5_render", {})
        result = await run(
            plugin,
            client,
            "arx_x5_query_world_map",
            {"view": "head", "bbox": [4, 4, 20, 20], "label": "alarm_clock"},
        )
        assert result["success"] is True
        emits = client.of("event/emit")
        assert len(emits) == 1
        (emit,) = emits
        assert emit["kind"] == PLACEMENT_SAMPLE_KIND
        assert emit["salience"] == 90
        assert emit["collapse_key"] == "arx_placement_sample:alarm_clock"
        payload = emit["payload"]
        assert set(payload) == {
            "schema",
            "label",
            "view",
            "step_idx",
            "episode_id",
            "native_step",
            "xyz_min",
            "xyz_max",
            "xyz_median",
            "top_surface_median",
            "valid_points",
            "bbox",
        }
        assert payload["schema"] == PLACEMENT_SAMPLE_SCHEMA
        assert (payload["label"], payload["view"]) == ("alarm_clock", "head")
        assert payload["episode_id"] == "ep-1" and payload["native_step"] == 7
        assert payload["bbox"] == [4, 4, 20, 20]
        assert len(payload["top_surface_median"]) == 3
        for value in payload["xyz_min"] + payload["xyz_max"] + payload["top_surface_median"]:
            assert type(value) is float
        json.dumps(payload, allow_nan=False)
    finally:
        await plugin.unregister()


async def test_query_world_map_without_a_label_emits_nothing():
    """An unlabelled look is the brain orienting itself, not asserting a placement;
    turning one into a protected keep-out register would fence off the whole table."""
    plugin, client = await registered()
    try:
        await run(plugin, client, "arx_x5_render", {})
        result = await run(plugin, client, "arx_x5_query_world_map", {"view": "head", "bbox": [4, 4, 20, 20]})
        assert result["success"] is True
        assert client.of("event/emit") == []
    finally:
        await plugin.unregister()


async def test_a_refused_query_emits_nothing_even_with_a_label():
    plugin, client = await registered()
    try:
        await run(plugin, client, "arx_x5_render", {})
        result = await run(
            plugin,
            client,
            "arx_x5_query_world_map",
            {"view": "head", "bbox": [0, 0, 900, 900], "label": "figurine"},
        )
        assert result["success"] is False
        assert client.of("event/emit") == []
    finally:
        await plugin.unregister()


# -- the recorded ring ---------------------------------------------------------------


def test_a_step_that_aged_out_of_the_ring_is_not_silently_a_different_step():
    state = ArxEnvState(capacity=2)
    for _ in range(3):
        state.record(
            native_step=0, episode_id="ep", terminated=False, truncated=False, state={}, artifacts={}
        )
    assert [r.step_idx for r in state.records()] == [1, 2]
    assert state.get().step_idx == 2
    assert state.get(-2).step_idx == 1
    with pytest.raises(KeyError):
        state.get(0)
    with pytest.raises(KeyError):
        state.get(-3)
