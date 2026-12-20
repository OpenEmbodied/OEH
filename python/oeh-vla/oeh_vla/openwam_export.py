"""Opt-in conversion to the pinned OpenWAM-Official RoboDojo EEF reader.

NumPy is required for validation. Writing also needs optional h5py and OpenCV.
No model, simulator, or OpenWAM dependency is imported. A successful export is
structural compatibility evidence only, not a passed upstream loader/training run.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np

from .trajectory import CAMERAS, _dump, _sha, load_array, validate_episode

OPENWAM_REPOSITORY = "https://github.com/OpenWAM-Official/OpenWAM"
OPENWAM_REVISION = "a8992b613fdb5b1c4649f53b3a914379c49e3892"
EEF_FRAME_CONTRACT = "env_origin_relative_position_world_orientation_wxyz"
EEF_ENDPOINT = "link6"
EEF_POSE_FRAME_CONTRACT = "rigid_terminal_arm_frame_independent_of_gripper_motion"
EEF_FIELDS = ("left_ee_poses", "right_ee_poses", "left_ee_joint_states", "right_ee_joint_states")
GRIPPER_SOURCES = {"native_observation_prev_control": "commanded", "measured_joint_opening": "measured"}


def required_sim_calibration() -> dict:
    """Pinned dual-X5 constants; callers must verify their actual scene matches."""
    quat = [1 / math.sqrt(2), 0.0, 0.0, 1 / math.sqrt(2)]
    return {"schema_version": 1, "embodiment": "arx_x5",
            "endpoint": {"link_name": EEF_ENDPOINT, "pose_frame_contract": EEF_POSE_FRAME_CONTRACT},
            "arms": {"left": {"base_pos_relative_to_env_origin": [-0.3, -0.45, 0.765], "base_quat_wxyz": quat},
                     "right": {"base_pos_relative_to_env_origin": [0.3, -0.45, 0.765], "base_quat_wxyz": quat}}}


def _validate_calibration(value, *, allow_frame_difference=False):
    expected = required_sim_calibration()
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError("explicit pinned EEF calibration required")
    for key in ("schema_version", "embodiment", "endpoint"):
        if value[key] != expected[key]:
            raise ValueError("EEF calibration/endpoint contract mismatch")
    if not isinstance(value["arms"], dict) or set(value["arms"]) != {"left", "right"}:
        raise ValueError("EEF calibration requires both arms")
    for arm in ("left", "right"):
        if not isinstance(value["arms"][arm], dict) or set(value["arms"][arm]) != set(expected["arms"][arm]):
            raise ValueError("EEF calibration arm fields mismatch")
        for key, reference in expected["arms"][arm].items():
            actual = np.asarray(value["arms"][arm][key])
            if actual.shape != (len(reference),) or actual.dtype.kind not in "fiu" or not np.all(np.isfinite(actual)):
                raise ValueError("actual calibration differs from pinned dual-X5 reader")
            if key == "base_quat_wxyz":
                # A float32 simulator pose has rounding noise, and q/-q encode
                # the same orientation. Never alter the archived measurement.
                equivalent = (np.allclose(actual, reference, rtol=0, atol=1e-6)
                              or np.allclose(actual, -np.asarray(reference), rtol=0, atol=1e-6))
                if not math.isclose(float(np.linalg.norm(actual)), 1, rel_tol=0, abs_tol=1e-6):
                    raise ValueError("source calibration requires unit wxyz quaternion")
            else:
                equivalent = np.allclose(actual, reference, rtol=0, atol=1e-6)
            if not equivalent and not allow_frame_difference:
                raise ValueError("actual calibration differs from pinned dual-X5 reader")


def _quat_multiply(left, right):
    """Hamilton product for unit wxyz quaternions, broadcasting over poses."""
    lw, lx, ly, lz = np.moveaxis(np.asarray(left), -1, 0)
    rw, rx, ry, rz = np.moveaxis(np.asarray(right), -1, 0)
    return np.stack((lw * rw - lx * rx - ly * ry - lz * rz,
                     lw * rx + lx * rw + ly * rz - lz * ry,
                     lw * ry - lx * rz + ly * rw + lz * rx,
                     lw * rz + lx * ry - ly * rx + lz * rw), axis=-1)


def _base_matrix(calibration):
    quaternion = np.asarray(calibration["base_quat_wxyz"], dtype=np.float64)
    quaternion = quaternion / np.linalg.norm(quaternion)
    w, x, y, z = quaternion
    matrix = np.eye(4)
    matrix[:3, :3] = [[1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y)],
                      [2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x)],
                      [2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y)]]
    matrix[:3, 3] = calibration["base_pos_relative_to_env_origin"]
    return matrix, quaternion


def _reframe_poses(arrays, source_calibration):
    """Return canonical-frame derived poses and auditable per-arm corrections."""
    target = required_sim_calibration()
    output = dict(arrays)
    evidence = {"enabled": True,
                "formula": "T_export_EEF = T_pinned_base @ inverse(T_actual_base) @ T_actual_EEF",
                "source_calibration": source_calibration, "target_calibration": target, "arms": {}}
    for arm in ("left", "right"):
        source_matrix, source_quat = _base_matrix(source_calibration["arms"][arm])
        target_matrix, target_quat = _base_matrix(target["arms"][arm])
        correction = target_matrix @ np.linalg.inv(source_matrix)
        conjugate = source_quat * np.asarray([1, -1, -1, -1])
        correction_quat = _quat_multiply(target_quat, conjugate)
        key = f"{arm}_ee_poses"
        original = arrays[key].astype(np.float64)
        original_quat = original[:, 3:7] / np.linalg.norm(original[:, 3:7], axis=1, keepdims=True)
        transformed = np.empty_like(original)
        transformed[:, :3] = original[:, :3] @ correction[:3, :3].T + correction[:3, 3]
        transformed[:, 3:7] = _quat_multiply(correction_quat, original_quat)
        transformed[:, 3:7] /= np.linalg.norm(transformed[:, 3:7], axis=1, keepdims=True)
        delta_angle = 2 * np.arccos(np.clip(np.abs(np.sum(original_quat * transformed[:, 3:7], axis=1)), 0, 1))
        output[key] = transformed
        evidence["arms"][arm] = {
            "export_from_source_environment_matrix": correction.tolist(),
            "max_position_change_m": float(np.max(np.linalg.norm(transformed[:, :3] - original[:, :3], axis=1))),
            "max_orientation_change_rad": float(np.max(delta_angle)),
        }
    return output, evidence


def export_robodojo_episode(archive_path: str | Path, dataset_root: str | Path, *,
                           episode_name: str, selection_reason: str,
                           allow_failure: bool = False,
                           gripper_source: str = "native_observation_prev_control",
                           reframe_to_pinned_calibration: bool = False) -> Path:
    """Write ``<root>/<task>/arx_x5/data/episode_<name>.hdf5`` atomically.

    Requires selected, complete, real simulation records with every control
    transition and achieved EEF pose synchronized with each RGB frame. Native
    observation grippers come from prev_control, not measured joint position;
    a measured-gripper label variant requires explicit ``gripper_source``.
    Unknown/aborted/synthetic/replay episodes are refused. Known failed episodes
    require ``allow_failure=True`` as well as a nonempty selection reason.
    Joint target commands stay in the archive; they are never fabricated into EEF.
    A differing, measured source base frame is refused unless the caller opts
    into a derived reframe preserving the original base-relative endpoint pose.
    """
    root = Path(archive_path)
    if not isinstance(allow_failure, bool):
        raise ValueError("allow_failure must be an explicit boolean")
    if not isinstance(reframe_to_pinned_calibration, bool):
        raise ValueError("reframe_to_pinned_calibration must be an explicit boolean")
    if gripper_source not in GRIPPER_SOURCES:
        raise ValueError("unsupported explicit gripper_source")
    summary = validate_episode(root)
    manifest = json.loads((root / "manifest.json").read_text())
    metadata = manifest["metadata"]
    if summary["status"] != "completed" or metadata["data_kind"] != "simulation":
        raise ValueError("only completed simulation archives can be exported; synthetic/replay/aborted are excluded")
    if not metadata["training_eligible"] or not isinstance(selection_reason, str) or not selection_reason.strip():
        raise ValueError("explicit training eligibility and selection reason required")
    success = summary["native_outcome"]["success"]
    if success is None or (success is False and not allow_failure):
        raise ValueError("native success required; failed episodes need explicit allow_failure selection")
    if metadata.get("embodiment") != "arx_x5" or metadata.get("eef_frame_contract") != EEF_FRAME_CONTRACT:
        raise ValueError("explicit arx_x5 EEF source-frame contract required")
    _validate_calibration(metadata.get("eef_calibration"), allow_frame_difference=reframe_to_pinned_calibration)
    if metadata.get("gripper_convention") != "zero_closed_one_open":
        raise ValueError("gripper convention must be zero_closed_one_open")
    if metadata.get("gripper_source") != gripper_source:
        raise ValueError("explicit gripper_source must match archived semantics")
    period = metadata.get("control_dt_s")
    if isinstance(period, bool) or not isinstance(period, (float, int)) or not math.isfinite(period) or period <= 0:
        raise ValueError("positive measured control_dt_s required")
    instruction = metadata.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("nonempty recorded instruction required")
    for label, value in (("task", metadata["task"]), ("episode_name", episode_name)):
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise ValueError(f"{label} must be a safe single path component")

    records = [json.loads(line) for line in (root / "records.jsonl").read_text().splitlines()]
    observations = [record for record in records if record["type"] == "observation"]
    transitions = [record for record in records if record["type"] == "transition"]
    if len(observations) < 2 or len(transitions) != len(observations) - 1:
        raise ValueError("export requires exactly one transition between every pair of recorded observations")
    for index, record in enumerate(transitions):
        pre, post = observations[index], observations[index + 1]
        if record["status"] != "executed" or record["executed_action"] is None or record["pre_seq"] != pre["observation_seq"] or record["post_seq"] != post["observation_seq"]:
            raise ValueError("nonexecuted, skipped, or disconnected transition cannot become training data")
        if pre["sim_time_s"] is None or post["sim_time_s"] is None or not math.isclose(post["sim_time_s"] - pre["sim_time_s"], period, rel_tol=1e-6, abs_tol=1e-9):
            raise ValueError("recorded control timing is missing or irregular; no implicit resampling")
    for record in observations:
        if not set(EEF_FIELDS).issubset(record["extra_state"]):
            raise ValueError("missing achieved EEF pose/gripper; joint commands cannot substitute")
        if record["metadata"].get("eef_measurement") != "achieved" or record["metadata"].get("eef_timestamp_ns") != record["timestamp_ns"]:
            raise ValueError("EEF must be marked achieved and captured at the observation timestamp")
        if record["metadata"].get("gripper_measurement") != GRIPPER_SOURCES[gripper_source]:
            raise ValueError("observation gripper provenance disagrees with explicit export source")
    arrays = {key: np.stack([load_array(root, obs["extra_state"][key]) for obs in observations]) for key in EEF_FIELDS}
    for key, values in arrays.items():
        expected = (len(observations), 7 if key.endswith("_poses") else 1)
        if values.shape != expected or not np.all(np.isfinite(values)):
            raise ValueError(f"invalid achieved {key} shape/values")
        if key.endswith("_poses"):
            if not np.allclose(np.linalg.norm(values[:, 3:7].astype(np.float64), axis=1), 1, rtol=0, atol=1e-6):
                raise ValueError("achieved EEF pose requires unit wxyz quaternion")
        elif np.any(values < -1e-8) or np.any(values > 1 + 1e-8):
            raise ValueError("achieved gripper outside official [0,1] tolerance")
    if reframe_to_pinned_calibration:
        arrays, reframe = _reframe_poses(arrays, metadata["eef_calibration"])
    else:
        reframe = {"enabled": False, "source_calibration": metadata["eef_calibration"],
                   "target_calibration": required_sim_calibration()}

    # Delayed imports keep archival recording independent of these optional deps.
    import cv2
    import h5py

    destination = Path(dataset_root) / metadata["task"] / "arx_x5" / "data" / f"episode_{episode_name}.hdf5"
    if destination.resolve().is_relative_to(root.resolve()):
        raise ValueError("export destination must be outside the sealed source archive")
    sidecar = destination.with_suffix(".provenance.json")
    if destination.exists() or sidecar.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, pending_name = tempfile.mkstemp(dir=destination.parent, prefix=f".{destination.name}.", suffix=".partial")
    os.close(descriptor)
    pending = Path(pending_name)
    pending_sidecar = pending.with_suffix(".json.partial")
    sidecar_published = False
    episode_published = False
    try:
        with h5py.File(pending, "w") as handle:
            for key, values in arrays.items():
                handle.create_dataset(f"state/{key}", data=values)
            handle.create_dataset("instruction", data=instruction, dtype=h5py.string_dtype("utf-8"))
            for camera in CAMERAS:
                native_camera = "cam_head" if camera == "cam_high" else camera
                dataset = handle.create_dataset(f"vision/{native_camera}/colors", (len(observations),), dtype=h5py.vlen_dtype(np.dtype(np.uint8)))
                expected_shape = None
                for index, observation in enumerate(observations):
                    rgb = load_array(root, observation["cameras"][camera])
                    if expected_shape is not None and rgb.shape != expected_shape:
                        raise ValueError("camera resolution changed inside episode")
                    expected_shape = rgb.shape
                    # Pinned reader imdecodes without BGR->RGB: preserve that
                    # exact convention, but use lossless PNG rather than JPEG.
                    encoded_ok, encoded = cv2.imencode(".png", rgb)
                    if not encoded_ok or not np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_COLOR), rgb):
                        raise ValueError("lossless image encoding round trip failed")
                    dataset[index] = encoded.reshape(-1)
            handle.attrs["oeh_archive_schema"] = manifest["schema_version"]
            handle.attrs["oeh_archive_manifest_sha256"] = _sha(root / "manifest.json")
            handle.attrs["openwam_revision"] = OPENWAM_REVISION
            handle.attrs["image_encoding"] = "png_opencv_legacy_rgb_input"
            handle.attrs["control_dt_s"] = period
            handle.attrs["gripper_source"] = gripper_source
            handle.attrs["reframe_to_pinned_calibration"] = reframe_to_pinned_calibration
        with pending.open("rb") as handle:
            os.fsync(handle.fileno())
        provenance = {"schema_version": "oeh.openwam_export.v1", "source_archive": str(root.resolve()),
                      "source_manifest_sha256": _sha(root / "manifest.json"), "hdf5_sha256": _sha(pending),
                      "openwam_repository": OPENWAM_REPOSITORY, "openwam_revision": OPENWAM_REVISION,
                      "reader": "openwam.dataloader.robodojo", "reader_contract": "robodojo-eef20-v1",
                      "selection_reason": selection_reason, "allow_failure": allow_failure,
                      "native_outcome": summary["native_outcome"], "openwam_loader_validated": False,
                      "image_encoding": "lossless PNG bytes using pinned OpenCV channel convention",
                      "action_semantics": "reader uses achieved next EEF pose plus explicitly selected gripper source, not arm joint target command",
                      "gripper_source": gripper_source,
                      "gripper_label_variant": gripper_source != "native_observation_prev_control",
                      "reframe": reframe,
                      "observations": len(observations), "eef_calibration": metadata["eef_calibration"],
                      "calibration_tolerance": {"position_m": 1e-6, "unit_quaternion_component": 1e-6,
                                                "quaternion_sign_equivalent": True}}
        with pending_sidecar.open("xb") as handle:
            handle.write(_dump(provenance))
            handle.flush()
            os.fsync(handle.fileno())
        # Publish provenance first and the discoverable training episode last.
        # Hard links fail rather than overwriting any competing writer's output.
        os.link(pending_sidecar, sidecar)
        sidecar_published = True
        os.link(pending, destination)
        episode_published = True
    finally:
        if sidecar_published and not episode_published:
            sidecar.unlink()
        if pending_sidecar.exists():
            pending_sidecar.unlink()
        if pending.exists():
            pending.unlink()
    return destination
