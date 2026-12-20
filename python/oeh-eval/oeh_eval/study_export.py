"""Sealed RoboDojo eval attempts as ``oeh.trajectory.v1`` archives, and optionally as OpenWAM RoboDojo HDF5.

Conversion reads only what the attempt sealed: the raw policy-boundary sidecar (evidence ``policy_events``, which
keeps each row's capture-side ``mono_ns``) and the observation files it names, after ``validate_record`` has
re-checked every hash. Nothing is re-run and nothing is invented:

- one archive observation per recorded policy observation (three cameras, the 16-value end-effector state, and the
  four state fields as ``extra_state`` under the names OpenWAM's reader uses);
- one transition per native step between two observations: the direct arm's submitted action (proposed = executed),
  or the OEH arm's submitted action with OpenWAM's proposal found through the admission of the same trace (a clamp
  is recorded as ``action_transform``); the episode's last step has no recorded post-step observation and becomes
  an event, not a transition;
- model calls, admissions and every other row as events; the seal's native outcome as the archive's outcome.

What the sealed evidence does not hold is written as unknown or, where the export needs it, as a named declaration:
simulator time is not recorded (``sim_time_s`` is None) unless ``declare_fixed_step_timing`` derives it from the
native step count and RoboDojo's fixed control period; the arm base calibration is not measured by the eval, so an
OpenWAM export declares the pinned reader's constants and says so. See the eval guide's export section.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any, Mapping, Sequence

from .console import Console, read_seal
from .record import (npy_bytes, observation_bytes, observation_files, png_array, sha_bytes, sha_file,
                     stored_locations, validate_record)

CAMERA_MAP = {"cam_head": "cam_high", "cam_left_wrist": "cam_left_wrist", "cam_right_wrist": "cam_right_wrist"}
STATE_FIELDS = ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")
EXTRA_NAMES = {"left_ee_pose": "left_ee_poses", "right_ee_pose": "right_ee_poses",
               "left_ee_joint_state": "left_ee_joint_states", "right_ee_joint_state": "right_ee_joint_states"}
ACTION_SPACE = {"id": "robodojo.arx_x5.dual_arm_ee16.v1", "dimension": 16,
                "order": ["left_ee_pose[x,y,z,qw,qx,qy,qz]", "left_gripper", "right_ee_pose[x,y,z,qw,qx,qy,qz]",
                          "right_gripper"],
                "frame": "RoboDojo environment-relative world; quaternion wxyz",
                "units": "metres; unit quaternion; gripper opening in [0, 1] (0 closed, 1 open)",
                "source": "oeh_eval.robodojo scenario action contract (fields left_ee_pose, left_ee_joint_state, "
                          "right_ee_pose, right_ee_joint_state); the state vector is the same four fields in order"}
# RoboDojo ee67a14: env_cfg/sim/sim_config.yml dt 0.004 x render_interval 10, env_cfg/arx_x5.yml collect_freq 25.
ROBODOJO_CONTROL_DT_S = 0.04
EEF_SEMANTICS = ("RoboDojo ee67a14 observation: end-effector poses are measured link poses (env-relative position, "
                 "world wxyz); the gripper field is control_manager.prev_control, i.e. the commanded opening after "
                 "RoboDojo's per-step limiter (at most 20% of the range from the measured opening, "
                 "control_manager.process_gripper_val): neither the raw command nor a measured opening")
COLOUR = ("frames are the true-RGB arrays the policy received; the released OpenWAM-Alpha-Sim-RoboDojo checkpoint may "
          "have been trained on red/blue-swapped frames (upstream OpenWAM 519ec054, read through the web, "
          "unverified): check the colour convention before fine-tuning on these frames")
# RoboDojo ignores a submitted action once take_action_cnt reached step_lim or end_flag is set (eval_env.py:368):
# the official loop still submits the rest of its 32-row chunk. A real step renders and runs 10 physics sub-steps
# (~200 ms on L40S); a skipped one returns in well under a millisecond.
NOOP_SECONDS = 0.005


class ExportError(ValueError):
    """The attempt cannot be converted faithfully; nothing is written for it."""


def _vector(action: Any) -> list[float] | None:
    """A native RoboDojo action as 16 numbers, or None when it has another shape (kept as an event)."""
    if isinstance(action, Mapping) and set(STATE_FIELDS) <= set(action):
        values: list[Any] = []
        for key in STATE_FIELDS:
            item = action[key]
            values += list(item) if isinstance(item, (list, tuple)) else [item]
        action = values
    if isinstance(action, (list, tuple)) and len(action) == 16 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in action):
        return [float(v) for v in action]
    return None


def _load_file(attempt: Path, item: Mapping[str, Any]):
    """The array one observation file entry holds. ``item`` is an entry of record.observation_files (located: a
    retained-format entry needs its storage event); an entry whose bytes were dropped is a DroppedFrame."""
    import io
    import numpy as np
    if item.get("stored") is False or not isinstance(item.get("path"), str):
        raise DroppedFrame(f"observation frame {item.get('label')} ({item.get('sha256', '')[:12]}) was not stored")
    if not (attempt / item["path"]).resolve().is_relative_to(attempt.resolve()):
        raise ExportError(f"observation file outside the attempt: {item['path']}")
    if item.get("kind") == "encoded_bytes":
        raise ExportError(f"{item['path']}: encoded image bytes are not decoded by the exporter")
    data = observation_bytes(attempt, item)  # a whole file or its pack slice
    array = png_array(data) if item.get("format") == "png" else np.load(io.BytesIO(data), allow_pickle=False)
    if sha_bytes(npy_bytes(array)) != item["sha256"]:
        raise ExportError(f"{item['path']} does not hold the array its observation names")
    return array


class DroppedFrame(ExportError):
    """The frame's hash is in the record, its bytes were never stored (record.OBSERVATION_FORMAT retention)."""


def _observation(attempt: Path, payload: Mapping[str, Any], located: Mapping | None = None) -> tuple[dict, dict, dict]:
    """(cameras by archive name, state arrays by field, text fields) of one recorded policy observation.

    Raises DroppedFrame when a camera frame of this observation was not stored (chunk-rate retention)."""
    import numpy as np
    by_label = {item.get("label"): item for item in observation_files(payload, located)}
    cameras = {}
    for native, name in CAMERA_MAP.items():
        item = by_label.get(f"obs/vision/{native}/color")
        if item is None:
            raise ExportError(f"observation {payload.get('index')} has no {native} frame")
        rgb = _load_file(attempt, item)
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ExportError(f"{native} frame is not HxWx3 uint8 (got {rgb.dtype} {rgb.shape})")
        cameras[name] = rgb
    state = {}
    for field in STATE_FIELDS:
        item = by_label.get(f"obs/state/{field}")
        if item is None:
            raise ExportError(f"observation {payload.get('index')} has no state {field}")
        state[field] = _load_file(attempt, item)
    descriptor = payload.get("descriptor") or {}
    text = {key: descriptor[key] for key in ("instruction", "task_instruction") if isinstance(descriptor.get(key), str)}
    return cameras, state, text


def _rows(attempt: Path, seal: Mapping[str, Any]) -> list[dict[str, Any]]:
    attachment = (seal.get("attachments") or {}).get("policy_events")
    if not attachment:
        raise ExportError("the attempt holds no policy_events evidence")
    rows = []
    for line in (attempt / attachment["path"]).read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if isinstance(row, dict) and isinstance(row.get("kind"), str):
            rows.append(row)
    return rows


def kept_steps(rows: Sequence[Mapping[str, Any]], *, oeh: bool, step_limit: int | None) -> tuple[int, dict]:
    """How many submitted steps really advanced the simulator, and how that was decided.

    Steps from ``step_limit`` on are skipped by RoboDojo's own rule (certain). A native end inside a chunk (end_flag)
    skips the rest of the chunk too; the direct arm's per-step durations show it (a contiguous tail under
    NOOP_SECONDS), the OEH arm's sidecar has no per-step duration, so there it stays undetected.
    """
    submitted = sum(row["kind"] == ("native_action_submitted" if oeh else "action_proposed") for row in rows)
    limit_cut = submitted if step_limit is None else min(submitted, step_limit)
    durations = [row["payload"].get("duration_ns") for row in rows if row["kind"] == "native_step_completed"]
    tail = 0
    if not oeh and len(durations) == submitted:
        for value in reversed(durations[:limit_cut]):
            if isinstance(value, (int, float)) and value < NOOP_SECONDS * 1e9:
                tail += 1
            else:
                break
    kept = limit_cut - tail
    return kept, {"native_step_limit": step_limit, "steps_submitted": submitted, "steps_kept": kept,
                  "dropped_after_step_limit": submitted - limit_cut, "dropped_noop_tail": tail,
                  "rule": "steps at or past the task's step limit are skipped by RoboDojo (certain); "
                          + ("a contiguous tail of steps under 5 ms is a mid-chunk native end (inferred from "
                             "timing)" if not oeh else "a mid-chunk native end is not detectable from the OEH "
                                                       "sidecar (unverified: such no-op steps stay in)")}


def convert_attempt(attempt: Path, archive: Path, *, identity: Mapping[str, Any], training_reason: str | None = None,
                    declare_fixed_step_timing: bool = False, openwam_declarations: bool = False) -> dict[str, Any]:
    """Write one ``oeh.trajectory.v1`` archive from a sealed attempt; returns validate_episode's summary.

    Only steps that advanced the simulator become transitions (``kept_steps``); every submitted row past them is
    kept as an event, so the archive still shows what the official loop sent."""
    import numpy as np
    from oeh_vla.trajectory import EpisodeWriter
    attempt = Path(attempt)
    validate_record(attempt)
    manifest = json.loads((attempt / "manifest.json").read_text(encoding="utf-8"))
    seal = read_seal(attempt) or {}
    if manifest["scenario"]["benchmark"] != "robodojo":
        raise ExportError("only RoboDojo attempts are converted")
    rows = _rows(attempt, seal)
    oeh = (manifest["condition"]["policy"] or {}).get("kind") == "oeh"
    step_kind = "native_action_submitted" if oeh else "action_proposed"
    by_trace = {row["payload"].get("trace_id"): row["payload"] for row in rows
                if row["kind"] == "oeh_admission" and isinstance(row.get("payload"), dict)}
    proposals = {row["payload"].get("index"): row["payload"] for row in rows
                 if row["kind"] == "action_proposed" and isinstance(row.get("payload"), dict)}
    native = seal.get("native_outcome") or {}
    scenario, condition = manifest["scenario"], manifest["condition"]
    first = next((row for row in rows if row["kind"] == "observation"), None)
    if first is None:
        raise ExportError("the attempt recorded no policy observation")
    located = stored_locations(rows)
    limit = (scenario.get("budgets") or {}).get("native_step_limit")
    kept, tail = kept_steps(rows, oeh=oeh, step_limit=limit if isinstance(limit, int) else None)
    _, _, first_text = _observation(attempt, first["payload"], located)
    model = dict(condition.get("model") or {})
    metadata = {
        "episode_id": manifest["attempt_id"], "task": scenario["task"], "seed": int(scenario["seed"]),
        "reset": {**scenario["reset"], "epoch": 0},
        "model": {"id": model.get("model_id"), **{k: v for k, v in model.items() if k != "model_id"}},
        "source": {**identity, "attempt_dir": str(attempt), "seal_sha256": sha_file(attempt / "seal.json"),
                   "manifest_sha256": sha_file(attempt / "manifest.json"),
                   "policy_events_sha256": seal["attachments"]["policy_events"]["sha256"]},
        "action_space": dict(ACTION_SPACE), "data_kind": "simulation", "training_eligible": bool(training_reason),
        "max_camera_skew_ns": 0,
        "clock": "time.monotonic_ns() of the RoboDojo eval-client process at the policy boundary (BridgeLog rows); "
                 "cameras inherit their observation's capture time",
        "sim_time_source": ("derived: native step index x RoboDojo control period (fixed-step simulator config), "
                            "not measured" if declare_fixed_step_timing else "not recorded by the eval"),
        "eval": {"arm": condition["id"], "policy_kind": condition["policy"]["kind"], "status": seal.get("status"),
                 "status_reason": seal.get("status_reason"),
                 "native_outcome": {k: native.get(k) for k in ("valid", "complete", "success", "score",
                                                                "actual_layout", "reason")}},
        "eef_semantics": EEF_SEMANTICS, "colour_convention": COLOUR, "native_steps": tail,
    }
    if training_reason:
        metadata["selection_reason"] = training_reason
    instruction = first_text.get("instruction") or first_text.get("task_instruction")
    if instruction:
        metadata["instruction"] = instruction
    if openwam_declarations:
        from oeh_vla.openwam_export import EEF_FRAME_CONTRACT, required_sim_calibration
        metadata.update(embodiment="arx_x5", eef_frame_contract=EEF_FRAME_CONTRACT,
                        gripper_convention="zero_closed_one_open", gripper_source="native_observation_prev_control",
                        control_dt_s=ROBODOJO_CONTROL_DT_S, eef_calibration=required_sim_calibration(),
                        eef_calibration_source="declared: the pinned OpenWAM reader's dual-X5 constants; the eval does "
                                               "not measure the arm bases (unverified for this scene)")
    archive.parent.mkdir(parents=True, exist_ok=True)
    partial = archive.with_name(archive.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    observations = 0
    steps = 0
    frames_dropped = 0  # observations whose frames were not stored (retention): kept as events, no transition
    pending: dict[str, Any] | None = None
    last_seq: int | None = None
    with EpisodeWriter(partial, metadata) as writer:
        for row in rows:
            kind, payload, stamp = row["kind"], row.get("payload") or {}, int(row.get("mono_ns") or 0)
            if steps >= kept and pending is None and kind in ("observation", step_kind, "native_step_completed") \
                    and observations > kept:
                # Past the last step that advanced the simulator: what the loop still sent stays as events.
                writer.append_event(event_type=f"{kind}_after_last_executed_step",
                                    payload={"index": payload.get("index"), "sha256": payload.get("sha256"),
                                             "action": payload.get("action")}, timestamp_ns=stamp)
                continue
            if kind == "native_step_completed" and pending is not None and not oeh:
                pending["fields"]["metadata"]["step_duration_ns"] = payload.get("duration_ns")
                continue
            if kind == "observation":
                try:
                    cameras, state, text = _observation(attempt, payload, located)
                except DroppedFrame as dropped:
                    # Retention kept this observation's hashes but not its frames: the archive holds the observations
                    # that were stored (every one the model read), so its transitions run at that rate.
                    frames_dropped += 1
                    writer.append_event(event_type="observation_frames_not_stored",
                                        payload={"index": payload.get("index"), "sha256": payload.get("sha256"),
                                                 "reason": str(dropped)}, timestamp_ns=stamp)
                    if pending is not None:  # its post-step state was not stored: the step stays an event
                        writer.append_event(event_type="native_step_post_observation_not_stored",
                                            payload={"pre_seq": pending["pre"], "native_step_index": steps - 1,
                                                     "executed_action": pending["fields"]["executed_action"].tolist()},
                                            timestamp_ns=pending["fields"]["timestamp_ns"])
                        pending = None
                    last_seq = None  # a later step has no stored pre-observation until the next stored one
                    continue
                vector = np.concatenate([np.asarray(state[field], dtype=np.float64).reshape(-1)
                                         for field in STATE_FIELDS])
                seq = observations
                writer.append_observation(
                    observation_seq=seq, state=vector, cameras=cameras, timestamp_ns=stamp,
                    sim_time_s=steps * ROBODOJO_CONTROL_DT_S if declare_fixed_step_timing else None,
                    extra_state={EXTRA_NAMES[field]: np.asarray(state[field], dtype=np.float64).reshape(-1)
                                 for field in STATE_FIELDS},
                    metadata={"eef_measurement": "achieved", "eef_timestamp_ns": stamp,
                              "gripper_measurement": "commanded", "policy_observation_index": payload.get("index"),
                              "policy_input_sha256": payload.get("sha256"), **text})
                if pending is not None:
                    writer.append_transition(pre_seq=pending["pre"], post_seq=seq, **pending["fields"])
                    pending = None
                observations += 1
                last_seq = seq
                continue
            if kind == step_kind:
                if pending is not None:
                    raise ExportError("two native steps without an observation between them")
                if steps >= kept:  # submitted, but RoboDojo skipped it (step limit or native end)
                    steps += 1
                    writer.append_event(event_type="native_step_skipped_by_simulator",
                                        payload={"raw": payload, "native_step_index": steps - 1}, timestamp_ns=stamp)
                    continue
                executed = _vector(payload.get("action"))
                steps += 1
                if executed is None or last_seq is None:
                    note = ("not a 16-value action" if executed is None else "step before any observation"
                            if observations == 0 else "the step's pre-observation frames were not stored")
                    writer.append_event(event_type=kind, payload={"raw": payload, "note": note}, timestamp_ns=stamp)
                    continue
                proposed, transform, receipt = executed, None, {}
                if oeh:
                    admission = by_trace.get(payload.get("trace_id")) or {}
                    source = proposals.get(admission.get("action_index")) or {}
                    candidate = _vector(source.get("action"))
                    if candidate is not None:
                        proposed = candidate
                    if candidate != executed:
                        transform = {"kind": "oeh_admission", "verdict": admission.get("verdict"),
                                     "trace_id": payload.get("trace_id")}
                    receipt = {"trace_id": payload.get("trace_id"), "verdict": admission.get("verdict")}
                pending = {"pre": last_seq, "fields": {
                    "proposed_action": np.asarray(proposed), "executed_action": np.asarray(executed),
                    "timestamp_ns": stamp, "status": "executed",
                    "metadata": {"backend_receipt": receipt or {"native": "submitted through the official loop"},
                                 "native_step_index": steps - 1,
                                 **({"action_transform": transform} if transform else {})}}}
                continue
            writer.append_event(event_type=kind, payload=json.loads(json.dumps(payload, default=str)),
                                timestamp_ns=stamp)
        if pending is not None:  # the last step: executed, but the loop recorded no post-step observation
            writer.append_event(event_type="final_step_without_post_observation",
                                payload={"pre_seq": pending["pre"],
                                         "executed_action": pending["fields"]["executed_action"].tolist()},
                                timestamp_ns=pending["fields"]["timestamp_ns"])
        success = native.get("success") if native.get("valid") else None
        outcome = {"success": success, "score": native.get("score"), "valid": native.get("valid"),
                   "reason": native.get("reason"),
                   "provenance": {"judge": "RoboDojo official evaluation (sealed by oeh-eval)",
                                  "attempt": manifest["attempt_id"], "seal_status": seal.get("status")}}
        if seal.get("status") == "completed":
            summary = writer.finalize(status="completed", native_outcome=outcome)
        else:
            summary = writer.finalize(status="aborted", native_outcome=outcome,
                                      reason=f"eval attempt sealed {seal.get('status')}: {seal.get('status_reason')}")
    partial.rename(archive)
    return {**summary, "steps": steps, "observations": observations, "observations_frames_not_stored": frames_dropped,
            "archive": str(archive)}


def export_trajectories(planned: Mapping[str, Any], frozen: Mapping[str, Any], *, arms: Sequence[str] = (),
                        statuses: Sequence[str] = ("completed",), success_only: bool = False, limit: int | None = None,
                        nominate: str | None = None, openwam_root: Path | None = None, allow_failure: bool = False,
                        console: Console | None = None) -> dict[str, Any]:
    """Convert the study's selected sealed attempts; skip those already exported; refresh the index."""
    from .study import lock_path, planned_attempts
    from .study_report import trajectory_index
    lock_file = lock_path(planned)
    lock = json.loads(lock_file.read_text(encoding="utf-8"))
    sealed_split = planned.get("matrix_split") == "sealed"
    everything = planned_attempts(lock, lock["cases"])
    planned = dict(planned)
    planned["all_sealed"] = all((Path(item["path"]) / "seal.json").is_file() for item in everything)
    if sealed_split and not planned["all_sealed"]:
        raise ValueError("a test (sealed) study exports trajectories only when every planned attempt is sealed")
    if openwam_root is not None and not nominate:
        raise ValueError("--openwam writes training data: name why these attempts are selected with --nominate")
    identity = {"study_id": planned["card"]["study"]["id"], "card_sha256": planned["card_sha256"],
                "lock_sha256": sha_file(lock_file), "checkout": frozen.get("checkout")}
    result: dict[str, Any] = {"exported": [], "skipped": [], "failed": [], "openwam": []}
    count = 0
    for item in everything:
        attempt = Path(item["path"])
        seal = read_seal(attempt) if (attempt / "seal.json").is_file() else None
        if seal is None or (arms and item["condition"] not in arms) or seal.get("status") not in statuses:
            continue
        native = seal.get("native_outcome") or {}
        if success_only and not (native.get("valid") and native.get("success")):
            continue
        if limit is not None and count >= limit:
            break
        count += 1
        archive = Path(planned["output"]) / "trajectories" / item["condition"] / item["case_id"] / f"seed-{item['seed']}"
        if (archive / "manifest.json").is_file():
            result["skipped"].append({"attempt": str(attempt), "archive": str(archive), "reason": "already exported"})
            continue
        try:
            summary = convert_attempt(attempt, archive, identity=identity, training_reason=nominate,
                                      declare_fixed_step_timing=openwam_root is not None,
                                      openwam_declarations=openwam_root is not None)
        except Exception as exc:  # one attempt's failure never stops the others
            result["failed"].append({"attempt": str(attempt), "error": f"{type(exc).__name__}: {exc}"})
            if console:
                console.error(f"{item['case_id']} · {item['condition']}: {type(exc).__name__}: {exc}")
            continue
        result["exported"].append(summary)
        if console:
            console.success(f"{item['case_id']} · {item['condition']} → {archive} ({summary['observations']} "
                            f"observations, {summary['counts']['transitions']} transitions)")
        if openwam_root is not None and item["role"] != "direct":
            result["failed"].append({"attempt": str(attempt), "stage": "openwam", "error": (
                "not exported: the OEH arm's sidecar has no per-step duration, so steps RoboDojo skipped after a "
                "mid-chunk native end cannot be removed (unverified); direct-arm attempts only")})
            continue
        if openwam_root is not None:
            from oeh_vla.openwam_export import export_robodojo_episode
            name = f"{identity['study_id']}_{item['case_id']}_{item['condition']}_s{item['seed']}"
            try:
                written = export_robodojo_episode(archive, openwam_root, episode_name=name, selection_reason=nominate,
                                                  allow_failure=allow_failure)
                result["openwam"].append(str(written))
            except Exception as exc:
                result["failed"].append({"attempt": str(attempt), "stage": "openwam",
                                         "error": f"{type(exc).__name__}: {exc}"})
                if console:
                    console.error(f"{item['case_id']} · {item['condition']} OpenWAM export: {exc}")
    index = trajectory_index(planned, frozen, lock, identity["lock_sha256"])
    trajectories = Path(planned["output"]) / "trajectories"
    trajectories.mkdir(parents=True, exist_ok=True)
    with (trajectories / "index.jsonl").open("w", encoding="utf-8") as stream:
        for row in index:
            stream.write(json.dumps(row, sort_keys=True, default=str) + "\n")
    result["index"] = str(trajectories / "index.jsonl")
    return result
