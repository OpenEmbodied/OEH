"""Observation evidence retention (record.OBSERVATION_FORMAT): which bytes BridgeLog keeps, how a record with dropped
frames validates, and what the exporter does with it. Every record here is real BridgeLog output."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from oeh_eval.campaign import _import_sidecar
from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.direct_bridge import (HEAD_CAMERA_LABEL, RETENTION_ENV, BridgeLog, ModelClientProxy, parse_retention)
from oeh_eval.record import (OBSERVATION_FORMAT, OBSERVATION_PACK, OBSERVATION_STORED, EpisodeRecorder, observation_bytes,
                             observation_file_sha, observation_files, sha_bytes, stored_locations, validate_record)
from oeh_eval.study_export import convert_attempt

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
CAMERA_LABELS = {f"obs/vision/{camera}/color" for camera in CAMERAS}
POLICY = {"retention": "read-endpoints-head", "head_every": 5}


def observation(step: int, rng: np.random.Generator) -> dict:
    y, x = np.mgrid[0:48, 0:64]
    base = ((x + y + step) % 256).astype(np.uint8)
    images = {camera: np.stack([base, np.roll(base, i, axis=0), rng.integers(0, 256, base.shape, dtype=np.uint8)],
                               axis=-1) for i, camera in enumerate(CAMERAS)}
    return {"vision": {name: {"color": image} for name, image in images.items()},
            "state": {"left_ee_pose": np.full(7, step, dtype=np.float32), "left_ee_joint_state": [0.5],
                      "right_ee_pose": np.ones(7, dtype=np.float32), "right_ee_joint_state": [1.0]},
            "instruction": "cover the blocks"}


class FakeModel:
    """XPolicyLab's model client as the proxy sees it: update_obs replaces the held batch, get_action reads it."""

    def __init__(self):
        self.calls = []

    def call(self, *args, **kwargs):
        self.calls.append(kwargs.get("func_name"))
        return [[0.0] * 16] if kwargs.get("func_name") == "get_action" else None


def episode(root: Path, *, reads: set[int], steps: int = 12, retention=POLICY, close: bool = True) -> BridgeLog:
    """``steps`` observations through the model-client proxy; get_action after the observations in ``reads``."""
    rng = np.random.default_rng(1)
    log = BridgeLog(root / "policy-events.jsonl", {"vision", "state", "instruction"}, retention=retention)
    proxy = ModelClientProxy(FakeModel(), log)
    proxy.call(func_name="reset")
    for step in range(steps):
        proxy.call(func_name="update_obs", obs=observation(step, rng))
        if step in reads:
            proxy.call(func_name="get_action")
    if close:
        log.close()
    return log


def rows_of(log: BridgeLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def storage(rows: list[dict]) -> dict[int, dict[str, set[str]]]:
    """index -> {reason: labels stored under it}, from the storage events and the observation they name."""
    labels = {row["payload"]["index"]: [item["label"] for item in row["payload"]["files"]]
              for row in rows if row["kind"] == "observation"}
    result: dict[int, dict[str, set[str]]] = {}
    for row in rows:
        if row["kind"] == OBSERVATION_STORED:
            index = row["payload"]["index"]
            result.setdefault(index, {}).setdefault(row["payload"]["reason"], set()).update(
                labels[index][item["slot"]] for item in row["payload"]["files"])
    return result


def recorder_for(attempt: Path, frozen=None) -> EpisodeRecorder:
    """The campaign's recorder opens the attempt directory first; the run then writes its sidecar inside it."""
    scenario = ScenarioSpec("robodojo", "cover_blocks", 0, {"method": "native"}, ("vision", "state", "instruction"),
                            ActionContract("ee", ("left_ee_pose",), "world", "m", {"parity_atol": 1e-5}, 32),
                            {"wall_seconds": 60}, ("native terminal",), {})
    condition = ConditionSpec("direct", "direct", PolicyEntry("openwam_direct", attempt.parent, "env", "ckpt", "sim"),
                              {"model_id": "m"}, {"action_type": "ee"}, {"wall_seconds": 60}, {"concurrency": 1},
                              evidence_requirements=("initial_observation",))
    return EpisodeRecorder(AttemptPlan(attempt.name, "development", scenario, condition, attempt), frozen or {})


def sealed(recorder: EpisodeRecorder, log: BridgeLog) -> tuple[Path, dict]:
    summary = _import_sidecar(recorder, log.path)
    recorder.seal(NativeOutcome(True, True, False, 0.0, "0", None), "completed")
    return log.path.parent, summary


class RetentionPolicyTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def test_policy_parsing_and_defaults(self):
        self.assertEqual(parse_retention(None), {"retention": "all", "head_every": 1})
        self.assertEqual(parse_retention('{"retention": "read-endpoints-head"}'), POLICY)
        self.assertEqual(parse_retention({"retention": "read-endpoints-head", "head_every": 3})["head_every"], 3)
        for bad in ({"retention": "sometimes"}, {"retention": "all", "head_every": 0}, {"retention": "all", "k": 5},
                    {"retention": "read-endpoints-head", "head_every": "5"}):
            with self.assertRaises(ValueError):
                parse_retention(bad)

    def test_read_frames_endpoints_sampled_head_and_every_state_are_stored_the_rest_dropped(self):
        log = episode(self.root / "run", reads={0, 3, 7})
        rows = rows_of(log)
        self.assertEqual(rows[0]["kind"], "evidence_policy")
        self.assertEqual(rows[0]["payload"], {"format": OBSERVATION_FORMAT, "pack": OBSERVATION_PACK, **POLICY})
        stored = storage(rows)
        states = {f"obs/state/{f}" for f in ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state")}
        for index in range(12):
            kept = set().union(*stored[index].values())
            self.assertTrue(states <= stored[index]["retained"], index)  # every state array, at observation time
            if index == 0:
                self.assertEqual(stored[index], {"retained": states | CAMERA_LABELS})  # the first: whole, at once
            elif index in {3, 7}:
                self.assertEqual(stored[index]["read"], CAMERA_LABELS - ({HEAD_CAMERA_LABEL} if index % 5 == 0 else set()))
                self.assertEqual(kept, states | CAMERA_LABELS)
            elif index == 11:
                self.assertEqual(stored[index]["last"], CAMERA_LABELS)  # close(): the held observation, whole
            elif index % 5 == 0:
                self.assertEqual(kept, states | {HEAD_CAMERA_LABEL})  # the sampled head frame only
            else:
                self.assertEqual(kept, states)  # wrist and head frames dropped: hashes in the event, no bytes
        self.assertEqual(rows[-1]["kind"], "evidence_retention")
        # 36 camera frames: 3 kept whole at the first observation, 2 sampled head frames (5, 10), 6 read (3, 7),
        # 3 last (11); the other 22 dropped.
        self.assertEqual(rows[-1]["payload"], {"observations": 12, "stored_read": 6, "stored_last": 3, "dropped": 22})
        # The identities of every frame stay in the observation events, stored or not.
        located = stored_locations(rows)
        for row in rows:
            if row["kind"] != "observation":
                continue
            entries = observation_files(row["payload"], located)
            self.assertEqual(len(entries), 7)
            for item in entries:
                self.assertEqual(len(item["sha256"]), 64)
                if item["stored"]:
                    self.assertEqual(sha_bytes(observation_bytes(log.path.parent, item)), observation_file_sha(item))
                else:
                    self.assertNotIn("path", item)
                    self.assertIn(item["label"], CAMERA_LABELS)

    def test_a_retained_record_seals_validates_and_catches_a_changed_slice_or_a_lying_storage_event(self):
        recorder = recorder_for(self.root / "run")
        log = episode(self.root / "run", reads={2, 5})
        attempt, summary = sealed(recorder, log)
        self.assertEqual(summary["observation_evidence"]["formats"], [OBSERVATION_FORMAT])
        self.assertEqual(summary["observation_evidence"]["stored"] + summary["observation_evidence"]["dropped"], 12 * 7)
        self.assertEqual(summary["observation_evidence"]["dropped"], log.counts["dropped"])
        validate_record(attempt)
        rows = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
        located = stored_locations(rows)
        read = next(item for row in rows if row["kind"] == "observation" and row["payload"]["index"] == 5
                    for item in observation_files(row["payload"], located) if item["label"] == "obs/vision/cam_left_wrist/color")
        pack = attempt / OBSERVATION_PACK
        data = bytearray(pack.read_bytes())
        data[read["offset"]] ^= 0xFF
        pack.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "observation payload missing or changed"):
            validate_record(attempt)

        # A storage event that names a slice of an observation that never existed, or one past the pack's end,
        # invalidates the sidecar at import; a frame simply missing from every storage event is a dropped frame.
        def lying(mutate):
            recorder = recorder_for(self.root / f"lying-{mutate.__name__}")
            log = episode(self.root / f"lying-{mutate.__name__}", reads={1})
            rows = rows_of(log)
            mutate(rows)
            log.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            return sealed(recorder, log)

        def unknown_index(rows):
            next(row for row in rows if row["kind"] == OBSERVATION_STORED)["payload"]["index"] = 99

        def past_end(rows):
            next(row for row in rows if row["kind"] == OBSERVATION_STORED)["payload"]["files"][0]["offset"] = 10 ** 9

        def twice(rows):
            event = next(row for row in rows if row["kind"] == OBSERVATION_STORED)
            event["payload"]["files"].append(dict(event["payload"]["files"][0]))

        def inline_path(rows):
            next(row for row in rows if row["kind"] == "observation")["payload"]["files"][0]["path"] = OBSERVATION_PACK

        for mutate, message in ((unknown_index, "names no earlier observation"),
                                (past_end, "runs past the end"), (twice, "stored twice"),
                                (inline_path, "identity only")):
            with self.assertRaisesRegex(ValueError, message):
                lying(mutate)

    def test_keep_everything_policy_stores_each_observation_at_once(self):
        recorder = recorder_for(self.root / "all")
        log = episode(self.root / "all", reads=set(), retention={"retention": "all"})
        rows = rows_of(log)
        self.assertTrue(all(set(reasons) == {"retained"} for reasons in storage(rows).values()))
        self.assertEqual(rows[-1]["payload"], {"observations": 12, "stored_read": 0, "stored_last": 0, "dropped": 0})
        attempt, summary = sealed(recorder, log)
        self.assertEqual(summary["observation_evidence"]["dropped"], 0)
        validate_record(attempt)

    def test_the_policy_comes_from_the_launch_environment(self):
        from unittest.mock import patch
        with patch.dict("os.environ", {RETENTION_ENV: json.dumps({"retention": "read-endpoints-head", "head_every": 2})}):
            log = BridgeLog(self.root / "env" / "policy-events.jsonl")
        self.assertEqual(log.retention, {"retention": "read-endpoints-head", "head_every": 2})
        with patch.dict("os.environ", {RETENTION_ENV: json.dumps({"retention": "never"})}):
            with self.assertRaises(ValueError):
                BridgeLog(self.root / "bad" / "policy-events.jsonl")

    def test_a_batch_is_read_whole_and_an_unclosed_log_leaves_the_last_observation_pending(self):
        rng = np.random.default_rng(2)
        log = BridgeLog(self.root / "batch" / "policy-events.jsonl", retention=POLICY)
        proxy = ModelClientProxy(FakeModel(), log)
        proxy.call(func_name="update_obs_batch", obs=[observation(1, rng), observation(2, rng)])
        proxy.call(func_name="get_action_batch", env_idx_list=[0, 1])
        proxy.call(func_name="update_obs", obs=observation(3, rng))
        stored = storage(rows_of(log))  # indices 0 and 1 were the batch, 2 replaced them
        self.assertEqual(set(stored[0]), {"retained"})  # the first observation is kept whole at once
        self.assertEqual(stored[1]["read"], CAMERA_LABELS)
        self.assertEqual(set(stored[2]), {"retained"})
        self.assertEqual(len(log.pending), 1)
        log.close()
        self.assertEqual(storage(rows_of(log))[2]["last"], CAMERA_LABELS)
        with self.assertRaises(RuntimeError):
            log.observation(observation(4, rng))

    def test_the_exporter_keeps_the_stored_observations_and_names_the_dropped_ones(self):
        """Training export becomes chunk-rate: a transition needs its pre- and post-observation frames."""
        rng = np.random.default_rng(3)
        recorder = recorder_for(self.root / "export")
        log = BridgeLog(self.root / "export" / "policy-events.jsonl", retention=POLICY)
        proxy = ModelClientProxy(FakeModel(), log)
        proxy.call(func_name="reset")
        for step in range(8):
            proxy.call(func_name="update_obs", obs=observation(step, rng))
            if step in {0, 1, 4}:
                proxy.call(func_name="get_action")
            log.action([float(step)] * 16)
            log.append("native_step_completed", {"duration_ns": 40_000_000, "action_index": step})
        log.close()
        attempt, _ = sealed(recorder, log)
        identity = {"study_id": "fixture", "card_sha256": "e" * 64, "lock_sha256": "f" * 64, "checkout": {"head": "0" * 40}}
        summary = convert_attempt(attempt, self.root / "archive", identity=identity)
        # Stored whole: 0 (first), 1 and 4 (read), 5 (head only: not whole), 7 (last). Dropped: 2, 3, 5, 6.
        self.assertEqual((summary["observations"], summary["observations_frames_not_stored"]), (4, 4))
        records = [json.loads(line) for line in (self.root / "archive" / "records.jsonl").read_text().splitlines()]
        kinds = [record["event_type"] for record in records if record["type"] == "event"]
        self.assertEqual(kinds.count("observation_frames_not_stored"), 4)
        self.assertEqual(kinds.count("native_step_post_observation_not_stored"), 2)  # the steps after 1 and 4
        # One transition only: 0 -> 1 is the sole pair of consecutive stored observations.
        self.assertEqual([(r["pre_seq"], r["post_seq"]) for r in records if r["type"] == "transition"], [(0, 1)])


def remove_slot(rows, index, label):
    observation = next(row["payload"] for row in rows if row["kind"] == "observation" and
                       row["payload"]["index"] == index)
    slot = next(i for i, file in enumerate(observation["files"]) if file["label"] == label)
    for row in rows:
        if row["kind"] == OBSERVATION_STORED and row["payload"]["index"] == index:
            row["payload"]["files"] = [file for file in row["payload"]["files"] if file["slot"] != slot]


def assert_import_and_seal_refuse(recorder, log, rows, message):
    log.path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match=message):
        _import_sidecar(recorder, log.path)
    # Bypass import to exercise the standalone sealed-record validator with a valid event hash chain.
    for row in rows:
        recorder.append(row["kind"], row["payload"])
    with pytest.raises(ValueError, match=message):
        recorder.seal(NativeOutcome(True, True, False, 0.0, "0", None), "completed")


@pytest.mark.parametrize("missing", ["all", "first", "state", "sampled_head", "read", "last"])
def test_required_storage_cannot_be_reclassified_as_dropped(tmp_path, missing):
    recorder = recorder_for(tmp_path / "run")
    log = episode(recorder.path, reads={2}, steps=7,
                  retention={"retention": "all"} if missing == "all" else POLICY)
    rows = rows_of(log)
    if missing == "all":
        rows = [row for row in rows if row["kind"] != OBSERVATION_STORED]
        log.pack.unlink()
    else:
        index, label = {"first": (0, "obs/vision/cam_left_wrist/color"),
                        "state": (1, "obs/state/left_ee_pose"), "sampled_head": (5, HEAD_CAMERA_LABEL),
                        "read": (2, "obs/vision/cam_left_wrist/color"),
                        "last": (6, "obs/vision/cam_right_wrist/color")}[missing]
        remove_slot(rows, index, label)
    assert_import_and_seal_refuse(recorder, log, rows, "missing required retained slots")


@pytest.mark.parametrize("missing_index", [1, 2, 3])
def test_read_and_final_batches_require_all_their_observations(tmp_path, missing_index):
    recorder = recorder_for(tmp_path / "run")
    log = BridgeLog(recorder.path / "policy-events.jsonl", retention=POLICY)
    proxy = ModelClientProxy(FakeModel(), log)
    rng = np.random.default_rng(11)
    proxy.call(func_name="update_obs_batch", obs=[observation(0, rng), observation(1, rng)])
    proxy.call(func_name="get_action_batch", env_idx_list=[0, 1])
    proxy.call(func_name="update_obs_batch", obs=[observation(2, rng), observation(3, rng)])
    log.close()
    rows = rows_of(log)
    remove_slot(rows, missing_index, "obs/vision/cam_left_wrist/color")
    assert_import_and_seal_refuse(recorder, log, rows, "missing required retained slots")


@pytest.mark.parametrize("policy_problem", ["missing", "unknown", "frozen_mismatch"])
def test_retained_records_need_the_declared_and_frozen_policy(tmp_path, policy_problem):
    frozen = {"shared": {"observation_evidence": {"retention": "all"}}} if policy_problem == "frozen_mismatch" else {}
    recorder = recorder_for(tmp_path / "run", frozen)
    log = episode(recorder.path, reads={0}, steps=3)
    rows = rows_of(log)
    if policy_problem == "missing":
        rows = [row for row in rows if row["kind"] != "evidence_policy"]
        message = "preceding evidence policy"
    elif policy_problem == "unknown":
        rows[0]["payload"]["retention"] = "never"
        message = "observation retention must"
    else:
        message = "differs from the frozen policy"
    assert_import_and_seal_refuse(recorder, log, rows, message)


@pytest.mark.parametrize("completed", [False, True])
def test_unclosed_log_keeps_pending_cameras_only_for_incomplete_attempts(tmp_path, completed):
    recorder = recorder_for(tmp_path / "run")
    log = episode(recorder.path, reads={0}, steps=3, close=False)
    try:
        summary = _import_sidecar(recorder, log.path)
        assert summary["observation_evidence"]["dropped"] == 6
        if completed:
            with pytest.raises(ValueError, match="missing required retained slots"):
                recorder.seal(NativeOutcome(True, True, False, 0.0, "0", None), "completed")
        else:
            recorder.seal(NativeOutcome(False, False, None, None, None, None, "interrupted"), "aborted",
                          failure_class="infrastructure", status_reason="interrupted")
            validate_record(recorder.path)
    finally:
        log.writers.shutdown()


if __name__ == "__main__":
    unittest.main()
