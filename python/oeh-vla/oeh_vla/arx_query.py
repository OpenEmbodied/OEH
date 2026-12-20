"""The ARX X5 perception surface: four read-only capabilities on their own connection.

Why a *second* plugin. ``capability/execute`` is a single reverse-request handler per
connection, so one :class:`~oeh_sdk.plugin.Plugin` owns a ``Client`` outright
(``oeh_sdk/plugin.py`` refuses a second one rather than letting the first go quietly
dead). The motion/control capabilities and these query capabilities are therefore two
``Plugin`` subclasses on two ``Client`` connections, not one plugin with twelve bodies.

Why that is not merely a workaround. These bodies never step the backend and never
touch the :class:`~oeh_vla.executor.GovernedExecutor`: they read a *recorded* step out
of :class:`ArxEnvState` and do arithmetic on it. So they declare ``class="query",
risk_level="none"``, never take admission's motion slot, and cannot preempt or be
preempted by a primitive that is mid-servo. A brain can look while the arm is moving.

``arx_x5_render`` is the one that touches the simulator, and it touches it the least
way possible: one ``backend.observe(rgbd=True)``, which is a read of the current
observation, not a step. Physics does not advance.

The one event this plugin writes is ``obs/arx_x5_placement_sample`` (CONTRACT section
4.2), emitted by ``arx_x5_query_world_map`` **only when the caller passes a ``label``**.
That is the deliberate seam between "the brain is looking around" and "the brain is
asserting this measurement is about a named object": ``distill-placement`` turns the
labelled ones into ``placement_verified.<object>`` registers that ``rule-keepout``
then protects, and an unlabelled look must not do that.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from oeh_sdk import ExecCtx, Plugin

from .arx_depth import (
    CAMERA_OF_VIEW,
    ROUND_M,
    VIEWS,
    map_region,
    preview_to_full,
    sample_points,
    tool_error,
    world_from_depth,
)

#: ``event/emit`` method name. The kernel stamps ``source`` itself and refuses ``act/*``
#: and ``capability/*`` kinds, so a plugin can only ever write ``obs/``-style facts.
EVENT_EMIT = "event/emit"
PLACEMENT_SAMPLE_KIND = "obs/arx_x5_placement_sample"
PLACEMENT_SAMPLE_SCHEMA = "oeh.arx_x5.placement_sample.v1"

#: Longest edge of the preview PNG handed to the planner. The full-resolution frame
#: stays in the record; every pixel the brain names is mapped back up (``preview_to_full``).
PREVIEW_MAX_EDGE = 512

_VIEW_ENUM = {"type": "string", "enum": list(VIEWS)}

RENDER_SCHEMA: dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": {}}

VIEW_ENV_STATE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {"step": {"type": "integer"}},
}

SAMPLE_WORLD_XYZ_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["view", "pixels"],
    "properties": {
        "view": _VIEW_ENUM,
        "pixels": {
            "type": "array",
            "minItems": 1,
            "maxItems": 128,
            "items": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2},
        },
        "step": {"type": "integer"},
        "neighborhood": {"type": "integer", "minimum": 0, "maximum": 32},
    },
}

QUERY_WORLD_MAP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["view", "bbox"],
    "properties": {
        "view": _VIEW_ENUM,
        "bbox": {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        "step": {"type": "integer"},
        "max_points": {"type": "integer", "minimum": 1, "maximum": 512},
        "label": {"type": "string", "minLength": 1, "maxLength": 64},
    },
}


def artifact_name(view: str, field_name: str) -> str:
    """The RPent artifact naming, kept so an archive writer can adopt these records."""
    suffix = {"rgb": ".png", "depth": ".npy", "camera_meta": ".json", "preview": ".png"}[field_name]
    return f"{view}_{field_name}{suffix}"


def preview_png(rgb: Any, max_edge: int = PREVIEW_MAX_EDGE) -> tuple[bytes, tuple[int, int]]:
    """Downscale one RGB frame to a PNG for the planner's context.

    ``cv2`` is the imaging library present in this environment (RPent used PIL). The
    conversion to BGR before ``imencode`` is not cosmetic: OpenCV writes the channel
    order it is given, so skipping it hands the planner a blue table and red sky.
    """
    import cv2

    image = np.ascontiguousarray(np.asarray(rgb, np.uint8))
    h, w = int(image.shape[0]), int(image.shape[1])
    scale = min(1.0, float(max_edge) / max(h, w)) if max_edge > 0 else 1.0
    if scale < 1.0:
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 and image.shape[2] == 3 else image
    ok, buffer = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("cv2 failed to encode the preview PNG")
    return buffer.tobytes(), (int(image.shape[0]), int(image.shape[1]))


@dataclass
class ArxStepRecord:
    """One recorded observation. Never a live read — the brain asks about a *step*."""

    step_idx: int
    native_step: int
    episode_id: str
    terminated: bool
    truncated: bool
    state: dict[str, Any]
    artifacts: dict[str, Any] = field(default_factory=dict)


class ArxEnvState:
    """A small in-memory ring of recorded steps and their per-view artifacts.

    An artifact may be stored either as the value itself or as a zero-argument thunk,
    so a large depth buffer can be materialised lazily (or, in a test, fail to
    materialise — which is the only way the ``artifact_unreadable`` branch is
    reachable at all).

    The ring is bounded because a 1000-step episode at three 480x640 float32 depth
    buffers per step is ~3.5 GB; the brain only ever reads the last few steps, and a
    step that has aged out answers ``state_not_found`` rather than being silently
    replaced by a different one.
    """

    def __init__(self, capacity: int = 32):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = int(capacity)
        self._records: list[ArxStepRecord] = []
        self._next_step = 0

    @property
    def next_step(self) -> int:
        """The ``step_idx`` the next :meth:`record` will use."""
        return self._next_step

    @property
    def latest_step(self) -> int | None:
        return self._records[-1].step_idx if self._records else None

    def records(self) -> list[ArxStepRecord]:
        return list(self._records)

    def record(
        self,
        *,
        native_step: int,
        episode_id: str,
        terminated: bool,
        truncated: bool,
        state: Mapping[str, Any],
        artifacts: Mapping[str, Any] | None = None,
    ) -> ArxStepRecord:
        record = ArxStepRecord(
            step_idx=self._next_step,
            native_step=int(native_step),
            episode_id=str(episode_id),
            terminated=bool(terminated),
            truncated=bool(truncated),
            state=dict(state),
            artifacts=dict(artifacts or {}),
        )
        self._next_step += 1
        self._records.append(record)
        del self._records[: max(0, len(self._records) - self.capacity)]
        return record

    def get(self, step: int | None = None) -> ArxStepRecord:
        """``None`` or a negative index counts back from the latest; otherwise by id."""
        if not self._records:
            raise KeyError("no step has been recorded yet")
        if step is None:
            return self._records[-1]
        step = int(step)
        if step < 0:
            if -step > len(self._records):
                raise KeyError(f"step {step} is older than the retained window")
            return self._records[step]
        for record in self._records:
            if record.step_idx == step:
                return record
        raise KeyError(f"step {step} is not in the retained window")

    def load(self, name: str, *, step: int | None = None) -> Any:
        record = self.get(step)
        if name not in record.artifacts:
            raise KeyError(f"{name} is not recorded at step {record.step_idx}")
        value = record.artifacts[name]
        return value() if callable(value) else value


def _load_world(
    env_state: ArxEnvState, *, view: str, step: int | None
) -> tuple[ArxStepRecord | None, np.ndarray | None, dict[str, Any] | None]:
    """Resolve (record, world-point cloud) or the error envelope explaining why not."""
    requested = -1 if step is None else int(step)
    try:
        record = env_state.get(requested)
    except Exception:
        return None, None, tool_error(
            "state_not_found", "The requested state step does not exist.", step=requested
        )
    if view not in VIEWS:
        return None, None, tool_error(
            "view_not_found", "Unknown view.", view=view, available_views=list(VIEWS)
        )
    depth_name, meta_name = artifact_name(view, "depth"), artifact_name(view, "camera_meta")
    if depth_name not in record.artifacts or meta_name not in record.artifacts:
        return None, None, tool_error(
            "no_depth",
            "This view has no persisted depth for that step (RGB-D disabled?).",
            view=view,
            step=record.step_idx,
        )
    try:
        depth = env_state.load(depth_name, step=record.step_idx)
        meta = env_state.load(meta_name, step=record.step_idx)
    except Exception as error:  # noqa: BLE001 - the reason belongs in the envelope
        return None, None, tool_error("artifact_unreadable", str(error))
    world = world_from_depth(depth, meta, convention=(meta or {}).get("convention", "gl"))
    if world is None:
        return None, None, tool_error(
            "no_calibration",
            "Depth exists but intrinsics/extrinsics are unusable for this view.",
            view=view,
        )
    return record, world, None


def _preview_shape(record: ArxStepRecord, view: str, world: np.ndarray) -> list[int]:
    spec = (record.state.get("view_specs") or {}).get(view) or {}
    shape = spec.get("preview_shape") or spec.get("image_shape") or list(world.shape[:2])
    return [int(shape[0]), int(shape[1])]


class ArxQueryPlugin(Plugin):
    """Four read-only capabilities over recorded RGB-D. One ``Client``, no motion.

    ``backend`` is the CONTRACT section 6 ``ArxBackend``; only ``observe``, ``status``
    and ``episode_id`` are used, and ``observe`` is a read, not a step.
    """

    def __init__(
        self,
        backend: Any,
        *,
        name: str = "oeh-vla-arx-x5-query",
        env_state: ArxEnvState | None = None,
        image_max_edge: int = PREVIEW_MAX_EDGE,
        heartbeat_ms: int = 1000,
    ):
        super().__init__(name=name, provide=["adapter.arx_x5.query"], heartbeat_ms=heartbeat_ms)
        self.backend = backend
        self.env_state = env_state if env_state is not None else ArxEnvState()
        self.image_max_edge = int(image_max_edge)
        self.capability("arx_x5_render", "query", "none", RENDER_SCHEMA)(self.render)
        self.capability("arx_x5_view_env_state", "query", "none", VIEW_ENV_STATE_SCHEMA)(
            self.view_env_state
        )
        self.capability("arx_x5_sample_world_xyz", "query", "none", SAMPLE_WORLD_XYZ_SCHEMA)(
            self.sample_world_xyz
        )
        self.capability("arx_x5_query_world_map", "query", "none", QUERY_WORLD_MAP_SCHEMA)(
            self.query_world_map
        )

    # -- recording ---------------------------------------------------------------------

    def capture(self) -> ArxStepRecord:
        """One ``observe(rgbd=True)`` into the ring. Steps nothing; physics stays put."""
        observation = self.backend.observe(rgbd=True)
        status = dict(self.backend.status())
        rgbd = observation.get("rgbd") or {}
        convention = observation.get("camera_convention", "gl")
        artifacts: dict[str, Any] = {}
        view_specs: dict[str, Any] = {}
        has_depth: dict[str, bool] = {}
        for view, cam in CAMERA_OF_VIEW.items():
            rgb = observation.get(cam)
            if rgb is not None:
                rgb = np.asarray(rgb, np.uint8)
                png, preview_shape = preview_png(rgb, self.image_max_edge)
                artifacts[artifact_name(view, "rgb")] = rgb
                artifacts[artifact_name(view, "preview")] = png
                view_specs[view] = {
                    "coordinate_space": view,
                    "image_shape": [int(rgb.shape[0]), int(rgb.shape[1])],
                    "preview_shape": [int(preview_shape[0]), int(preview_shape[1])],
                    "pixel_order": "row_col",
                }
            extra = rgbd.get(cam) or {}
            depth = extra.get("depth")
            has_depth[view] = depth is not None
            if depth is None:
                continue
            depth = np.asarray(depth, np.float32)
            artifacts[artifact_name(view, "depth")] = depth
            # Absent calibration stays absent. Substituting an identity matrix here is
            # exactly the placeholder `world_from_depth` refuses, and writing one would
            # turn "no calibration" into a confidently wrong point cloud.
            meta: dict[str, Any] = {
                "height": int(depth.shape[0]),
                "width": int(depth.shape[1]),
                "convention": convention,
                "depth_unit": "metre",
                "frame": "environment_origin",
            }
            if extra.get("intrinsic_matrix") is not None:
                meta["intrinsic_matrix"] = np.asarray(extra["intrinsic_matrix"], float).tolist()
            if extra.get("cam2world") is not None:
                meta["cam2world"] = np.asarray(extra["cam2world"], float).tolist()
            artifacts[artifact_name(view, "camera_meta")] = meta
        native_step = int(status.get("step_id", 0))
        state = {
            "step_idx": self.env_state.next_step,
            "instruction": observation.get("instruction"),
            "native_step": native_step,
            "remaining_steps": status.get("remaining_steps"),
            "max_episode_steps": status.get("max_episode_steps"),
            "episode_status": status,
            "robot_state": _robot_state(observation),
            "view_specs": view_specs,
            "has_depth": has_depth,
            "camera_convention": convention,
        }
        return self.env_state.record(
            native_step=native_step,
            episode_id=str(status.get("episode_id") or getattr(self.backend, "episode_id", "")),
            terminated=bool(status.get("terminated")),
            truncated=bool(status.get("truncated")),
            state=state,
            artifacts=artifacts,
        )

    # -- capabilities ------------------------------------------------------------------

    async def render(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        """Capture a fresh synchronized observation without moving the robot."""
        record = self.capture()
        return {"success": True, "step_idx": int(record.step_idx)}

    async def view_env_state(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        """One recorded step: native status, robot state, and the three previews.

        The preview slots carry base64 ASCII, not raw bytes: a capability result is
        JSON on the wire, so raw PNG bytes could not be serialised at all.
        """
        step = params.get("step", -1)
        if step is not None and not isinstance(step, int):
            return tool_error("state_not_found", "step must be an integer", step=step)
        try:
            record = self.env_state.get(-1 if step is None else int(step))
        except Exception as error:  # noqa: BLE001
            return tool_error("state_not_found", str(error), step=step)
        result: dict[str, Any] = {
            "success": True,
            "step": int(record.step_idx),
            "native_step": int(record.native_step),
            "episode_id": record.episode_id,
            "terminated": bool(record.terminated),
            "truncated": bool(record.truncated),
            "state": record.state,
            "artifacts": sorted(record.artifacts),
            "images": "head, left_wrist, right_wrist previews attached in that order",
            "image_encoding": "base64_png",
        }
        for slot, view in (
            ("_image_bytes", "head"),
            ("_image_cam_bytes", "left_wrist"),
            ("_image_wrist_bytes", "right_wrist"),
        ):
            name = artifact_name(view, "preview")
            if name in record.artifacts:
                try:
                    result[slot] = base64.b64encode(
                        self.env_state.load(name, step=record.step_idx)
                    ).decode("ascii")
                except Exception:  # noqa: BLE001 - a missing preview is not a failed read
                    pass
        return result

    async def sample_world_xyz(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        """Median environment-frame xyz under PREVIEW ``[row, col]`` pixels."""
        view = params.get("view")
        step = params.get("step")
        record, world, error = _load_world(self.env_state, view=view, step=step)
        if error is not None:
            return error
        radius = params.get("neighborhood", 2)
        if not isinstance(radius, int) or isinstance(radius, bool) or not 0 <= radius <= 32:
            return tool_error("invalid_neighborhood", "neighborhood must be 0..32", neighborhood=radius)
        pixels = params.get("pixels")
        if not isinstance(pixels, (list, tuple)) or not pixels or len(pixels) > 128:
            return tool_error("invalid_pixels", "pixels must contain 1..128 [row,col] pairs")
        preview = _preview_shape(record, view, world)
        full_pixels: list[tuple[int, int]] = []
        asked: list[list[int]] = []
        for pixel in pixels:
            if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
                return tool_error(
                    "invalid_pixel", "each pixel is an integer [row,col] pair", pixel=pixel
                )
            try:
                r, c = int(pixel[0]), int(pixel[1])
            except (TypeError, ValueError):
                return tool_error(
                    "invalid_pixel", "each pixel is an integer [row,col] pair", pixel=pixel
                )
            if not (0 <= r < preview[0] and 0 <= c < preview[1]):
                return tool_error(
                    "pixel_out_of_bounds",
                    "pixel outside the preview image",
                    pixel=[r, c],
                    preview_shape=preview,
                )
            asked.append([r, c])
            full_pixels.append(preview_to_full(record.state.get("view_specs"), view, (r, c)))
        samples = sample_points(world, full_pixels, radius)
        for sample, pixel in zip(samples, asked):
            sample["pixel"] = pixel  # report in the brain's own preview coordinates
        return {
            "success": True,
            "step_idx": int(record.step_idx),
            "view": view,
            "pixel_order": "row_col",
            "preview_shape": preview,
            "frame": "environment_origin",
            "unit": "metre",
            "neighborhood": int(radius),
            "samples": samples,
            "note": (
                "surface points, not object centres; the link6 EEF sits above the fingertips"
            ),
        }

    async def query_world_map(self, params: dict, ctx: ExecCtx) -> dict[str, Any]:
        """Surface statistics inside a PREVIEW bbox ``[row0, col0, row1, col1]`` (half-open).

        With a ``label``, the measurement is also published as
        ``obs/arx_x5_placement_sample`` so ``distill-placement`` can turn it into a
        protected ``placement_verified.<object>`` register. Without one it is a private
        look: naming the object is the brain asserting what it measured.
        """
        view = params.get("view")
        step = params.get("step")
        record, world, error = _load_world(self.env_state, view=view, step=step)
        if error is not None:
            return error
        bbox = params.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return tool_error("invalid_bbox", "bbox must be [row_start,col_start,row_end,col_end]")
        try:
            r0, c0, r1, c1 = (int(v) for v in bbox)
        except (TypeError, ValueError):
            return tool_error("invalid_bbox", "bbox must be four integers", bbox=list(bbox))
        preview = _preview_shape(record, view, world)
        if not (0 <= r0 < r1 <= preview[0] and 0 <= c0 < c1 <= preview[1]):
            return tool_error(
                "bbox_out_of_bounds",
                "bbox must be non-empty inside the preview image",
                bbox=[r0, c0, r1, c1],
                preview_shape=preview,
            )
        specs = record.state.get("view_specs")
        fr0, fc0 = preview_to_full(specs, view, (r0, c0))
        fr1, fc1 = preview_to_full(specs, view, (r1 - 1, c1 - 1))
        max_points = params.get("max_points", 64)
        if not isinstance(max_points, int) or isinstance(max_points, bool):
            max_points = 64
        region = map_region(world, (fr0, fc0, fr1, fc1), max_points)
        if region.get("success") is False:
            return dict(region, view=view, step_idx=int(record.step_idx), bbox=[r0, c0, r1, c1])
        result = {
            "success": True,
            "step_idx": int(record.step_idx),
            "view": view,
            "bbox": [r0, c0, r1, c1],
            "preview_shape": preview,
            "frame": "environment_origin",
            "unit": "metre",
            **region,
        }
        label = params.get("label")
        if isinstance(label, str) and label:
            await self._emit_placement_sample(label, view, record, result)
        return result

    # -- events ------------------------------------------------------------------------

    async def _emit_placement_sample(
        self, label: str, view: str, record: ArxStepRecord, result: Mapping[str, Any]
    ) -> None:
        """CONTRACT section 4.2. Outside any ``finally``: an emit in a cleanup path can
        race a cancellation and publish a measurement for work that was abandoned."""
        client = self._client
        if client is None:
            return
        payload = {
            "schema": PLACEMENT_SAMPLE_SCHEMA,
            "label": str(label),
            "view": str(view),
            "step_idx": int(record.step_idx),
            "episode_id": str(record.episode_id),
            "native_step": int(record.native_step),
            "xyz_min": [float(v) for v in result["xyz_min"]],
            "xyz_max": [float(v) for v in result["xyz_max"]],
            "xyz_median": [float(v) for v in result["xyz_median"]],
            "top_surface_median": [float(v) for v in result["top_surface_median"]],
            "valid_points": int(result["valid_points"]),
            "bbox": [int(v) for v in result["bbox"]],
        }
        await client.call(
            EVENT_EMIT,
            {
                "kind": PLACEMENT_SAMPLE_KIND,
                "payload": payload,
                "salience": 90,
                "collapse_key": f"arx_placement_sample:{label}",
            },
        )


def _robot_state(observation: Mapping[str, Any]) -> dict[str, Any]:
    """The JSON-clean slice of an observation a planner can read without images."""
    state: dict[str, Any] = {}
    states = observation.get("states")
    if states is not None:
        state["states"] = [float(v) for v in np.asarray(states, float).reshape(-1)]
    positions = observation.get("eef_positions")
    if positions is not None:
        state["eef_positions"] = [
            [round(float(v), ROUND_M) for v in row] for row in np.asarray(positions, float)
        ]
    quaternions = observation.get("eef_quaternions_wxyz")
    if quaternions is not None:
        state["eef_quaternions_wxyz"] = [
            [float(v) for v in row] for row in np.asarray(quaternions, float)
        ]
    measured = observation.get("measured_gripper_openings")
    if isinstance(measured, Mapping):
        # The MEASURED opening, which is the object's width when something is held --
        # never the command. CONTRACT section 2.1; design section 1.1.
        state["measured_gripper_openings"] = {k: float(v) for k, v in measured.items()}
    remaining = observation.get("remaining_steps")
    if remaining is not None:
        state["remaining_steps"] = int(remaining)
    return state
