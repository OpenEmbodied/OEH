"""Lossless PNG camera evidence (rdmem): smaller files, the same arrays, the same digests and pairs; and the three
storage formats a record may use (record.OBSERVATION_FORMATS)."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from oeh_eval.campaign import _import_sidecar
from oeh_eval.contracts import ActionContract, AttemptPlan, ConditionSpec, NativeOutcome, PolicyEntry, ScenarioSpec
from oeh_eval.direct_bridge import BridgeLog
from oeh_eval.record import (OBSERVATION_FORMAT, OBSERVATION_PACK, OBSERVATION_STORED, EpisodeRecorder, encoded,
                             lossless_png, npy_bytes, observation_bytes, observation_file_sha, observation_files,
                             png_array, sha_bytes, sha_file, stored_locations, validate_record)
from oeh_eval.report import initial_state_sha256

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")


def frames(seed: int = 0) -> dict:
    """Three 640x480 RGB frames: sensor-like noise (the worst case for PNG), a smooth scene, and noise + edges."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    y, x = np.mgrid[0:480, 0:640]
    smooth = np.stack([(x * 255 // 639), (y * 255 // 479), ((x + y) % 256)], axis=-1).astype(np.uint8)
    mixed = smooth.copy()
    mixed[::7] = noise[::7]
    return dict(zip(CAMERAS, (noise, smooth, mixed)))


def observation(images: dict) -> dict:
    return {"vision": {name: {"color": image} for name, image in images.items()},
            "state": {"left_ee_pose": np.arange(7, dtype=np.float32), "left_ee_joint_state": [0.5],
                      "right_ee_pose": np.ones(7, dtype=np.float32), "right_ee_joint_state": [1.0]},
            "instruction": "cover the blocks"}


def old_descriptor(obs: dict, directory: Path) -> dict:
    """The descriptor the .npy-only BridgeLog recorded before this change: np.save to a file, its sha256."""
    directory.mkdir(parents=True, exist_ok=True)

    def array(value):
        path = directory / f"{len(list(directory.iterdir())):03d}.npy"
        with path.open("xb") as stream:
            np.save(stream, value, allow_pickle=False)
        return {"array_sha256": sha_file(path), "dtype": str(value.dtype), "shape": list(value.shape)}

    state = {key: np.asarray(value, dtype=np.float64) for key, value in obs["state"].items()}
    return {"vision": {name: {"color": array(camera["color"])} for name, camera in obs["vision"].items()},
            "state": {key: array(value) for key, value in state.items()}, "instruction": obs["instruction"]}


def rows_of(log: BridgeLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text().splitlines()]


def first_observation(rows: list[dict]) -> tuple[dict, list[dict]]:
    """(payload, located file entries) of the first observation among the sidecar rows."""
    payload = next(row for row in rows if row["kind"] == "observation")["payload"]
    return payload, observation_files(payload, stored_locations(rows))


class PngEvidenceTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def record(self, obs: dict, name: str = "attempt") -> tuple[BridgeLog, dict, list[dict]]:
        """One observation through BridgeLog (no retention policy: everything stored): log, payload, located files."""
        log = BridgeLog(self.root / name / "policy-events.jsonl", {"vision", "state", "instruction"},
                        retention={"retention": "all"})
        log.observation(obs)
        payload, entries = first_observation(rows_of(log))
        return log, payload, entries

    def test_camera_frames_are_png_that_decode_to_the_same_bytes_and_the_rest_stays_npy(self):
        images = frames()
        log, payload, entries = self.record(observation(images))
        by_label = {item["label"]: item for item in entries}
        root = log.path.parent
        self.assertEqual(payload["evidence_format"], OBSERVATION_FORMAT)
        for name, image in images.items():
            item = by_label[f"obs/vision/{name}/color"]
            data = observation_bytes(root, item)
            self.assertEqual((item["format"], item["path"], item["stored"]), ("png", OBSERVATION_PACK, True))
            self.assertEqual(item["file_sha256"], sha_bytes(data))
            self.assertEqual(item["sha256"], sha_bytes(npy_bytes(image)))
            decoded = png_array(data)
            self.assertEqual((decoded.dtype, decoded.shape), (image.dtype, image.shape))
            self.assertEqual(npy_bytes(decoded), npy_bytes(image))  # byte for byte
            self.assertEqual(observation_file_sha(item), sha_bytes(data))
        smooth = by_label["obs/vision/cam_left_wrist/color"]
        self.assertLess(smooth["length"], len(npy_bytes(images["cam_left_wrist"])) / 5)
        for key in ("left_ee_pose", "left_ee_joint_state", "right_ee_pose", "right_ee_joint_state"):
            item = by_label[f"obs/state/{key}"]
            self.assertNotIn("format", item)
            self.assertEqual(sha_bytes(observation_bytes(root, item)), item["sha256"])
        # The observation event names identities only; one pack file holds the slices in slot order, end to end.
        self.assertTrue(all("path" not in item and "offset" not in item for item in payload["files"]))
        self.assertEqual([path.name for path in (root / "policy-observations").iterdir()], ["observations.pack"])
        offsets = [(item["offset"], item["length"]) for item in entries]
        self.assertEqual([o for o, _ in offsets], [sum(n for _, n in offsets[:i]) for i in range(len(offsets))])
        self.assertEqual((root / OBSERVATION_PACK).stat().st_size, sum(n for _, n in offsets))

    def test_descriptor_digest_and_initial_state_are_those_of_the_npy_format(self):
        obs = observation(frames(1))
        _, payload, _ = self.record(obs)
        old = old_descriptor(obs, self.root / "old")
        self.assertEqual(payload["descriptor"], old)
        self.assertEqual(payload["sha256"], sha_bytes(encoded(old)))
        self.assertEqual(initial_state_sha256(payload), initial_state_sha256({"descriptor": old}))

    def test_other_arrays_keep_npy_with_identical_bytes(self):
        """Depth-like float frames, 16-bit frames, 2-channel and Fortran-ordered 8-bit frames are not PNG-safe
        (or would not decode to the same .npy bytes): they stay .npy, byte for byte what np.save writes."""
        base = frames(2)["cam_head"]
        cases = {"cam_head": np.random.default_rng(3).random((480, 640, 1), dtype=np.float32),
                 "cam_left_wrist": base.astype(np.uint16) * 257,
                 "cam_right_wrist": np.asfortranarray(base)}
        log, _, entries = self.record(observation(cases))
        by_label = {item["label"]: item for item in entries}
        for name, image in cases.items():
            item = by_label[f"obs/vision/{name}/color"]
            self.assertNotIn("format", item)
            self.assertEqual(observation_bytes(log.path.parent, item), npy_bytes(image))
        rgba = np.concatenate([base, base[..., :1]], axis=-1)
        log, _, entries = self.record(observation({"cam_head": rgba, "cam_left_wrist": base,
                                                   "cam_right_wrist": base.copy()}), "rgba")
        for item in entries[:3]:
            self.assertEqual(item["format"], "png")
            self.assertEqual(sha_bytes(npy_bytes(png_array(observation_bytes(log.path.parent, item)))),
                             item["sha256"])
        gray = base[..., 1].copy()  # a single-channel frame the codec also carries exactly
        self.assertEqual(npy_bytes(png_array(lossless_png(gray, npy_bytes(gray)))), npy_bytes(gray))
        self.assertIsNone(lossless_png(base, npy_bytes(base.T)))  # the identity must match what it decodes to

    def seal(self, name: str, mutate=None):
        """Import a BridgeLog sidecar into a sealed record the way the campaign does, optionally after `mutate`."""
        scenario = ScenarioSpec("robodojo", "cover_blocks", 0, {"method": "native"}, ("vision", "state", "instruction"),
                                ActionContract("ee", ("left_ee_pose",), "world", "m", {"parity_atol": 1e-5}, 32),
                                {"wall_seconds": 60}, ("native terminal",), {})
        condition = ConditionSpec("direct", "direct", PolicyEntry("openwam_direct", self.root, "env", "ckpt", "sim"),
                                  {"model_id": "m"}, {"action_type": "ee"}, {"wall_seconds": 60}, {"concurrency": 1},
                                  evidence_requirements=("initial_observation",))
        # As in a campaign: the recorder opens the attempt directory, the run writes its sidecar there.
        recorder = EpisodeRecorder(AttemptPlan(name, "development", scenario, condition, self.root / name), {})
        log, _, _ = self.record(observation(frames(4)), name)
        log.close()
        if mutate:
            mutate(log)
        summary = _import_sidecar(recorder, log.path)
        recorder.seal(NativeOutcome(True, True, False, 0.0, "0", None), "completed")
        return log.path.parent, summary

    def test_sealed_record_validates_and_catches_a_changed_or_wrong_png(self):
        attempt, summary = self.seal("sealed")
        self.assertIsNotNone(summary["initial_observation_sha256"])
        self.assertEqual(summary["observation_evidence"], {"formats": [OBSERVATION_FORMAT], "stored": 7, "dropped": 0})
        validate_record(attempt)
        rows = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
        _, entries = first_observation(rows)
        item = entries[0]
        pack = attempt / OBSERVATION_PACK
        data = bytearray(pack.read_bytes())
        end = item["offset"] + item["length"]
        data[end - 8:end] = b"\x00" * 8
        pack.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "observation payload missing or changed"):
            validate_record(attempt)
        pack.write_bytes(bytes(data[:item["offset"] + 4]))  # a pack cut short: the slice runs past its end
        with self.assertRaisesRegex(ValueError, "observation payload missing or changed"):
            validate_record(attempt)

        def swap(log):
            """A valid PNG of another frame, with the storage event naming its slice and the observation its file
            hash: only decoding can tell."""
            rows = rows_of(log)
            payload, entries = first_observation(rows)
            other = png_array(observation_bytes(log.path.parent, entries[1]))
            import io
            from PIL import Image
            buffer = io.BytesIO()
            Image.fromarray(other).save(buffer, format="PNG")
            pack = log.path.parent / OBSERVATION_PACK
            stored = next(row for row in rows if row["kind"] == OBSERVATION_STORED and row["payload"]["index"] == 0)
            slot = next(slot for slot in stored["payload"]["files"] if slot["slot"] == 0)
            slot.update(offset=pack.stat().st_size, length=len(buffer.getvalue()))
            with pack.open("ab") as stream:
                stream.write(buffer.getvalue())
            payload["files"][0].update(file_sha256=hashlib.sha256(buffer.getvalue()).hexdigest(),
                                       bytes=len(buffer.getvalue()))
            log.path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        with self.assertRaisesRegex(ValueError, "does not decode to the recorded array"):
            self.seal("swapped", swap)

    def test_records_in_the_one_file_per_frame_layout_still_validate(self):
        """Records sealed before the pack (rounds 1-2, other benches) name whole files: still read and checked."""

        def unpack(log):
            rows = rows_of(log)
            root = log.path.parent
            located = stored_locations(rows)
            kept = []
            for row in rows:
                if row["kind"] == OBSERVATION_STORED:
                    continue
                if row["kind"] == "observation":
                    payload = row["payload"]
                    for slot, item in enumerate(observation_files(payload, located)):
                        name = f"policy-observations/{payload['index']:07d}-{slot:03d}." + \
                            ("png" if item.get("format") == "png" else "npy")
                        (root / name).write_bytes(observation_bytes(root, item))
                        payload["files"][slot]["path"] = name
                    del payload["evidence_format"]
                kept.append(row)
            (root / OBSERVATION_PACK).unlink()
            log.path.write_text("".join(json.dumps(row) + "\n" for row in kept))

        attempt, summary = self.seal("per-file", unpack)
        self.assertEqual(summary["observation_evidence"]["formats"], ["files"])
        validate_record(attempt)
        png = sorted((attempt / "policy-observations").glob("*.png"))[0]
        png.write_bytes(png.read_bytes()[:-8] + b"\x00" * 8)
        with self.assertRaisesRegex(ValueError, "observation payload missing or changed"):
            validate_record(attempt)

    def test_records_in_the_inline_pack_layout_still_validate(self):
        """The first pack layout named each slice in the observation event itself: still read and checked."""

        def inline(log):
            rows = rows_of(log)
            located = stored_locations(rows)
            kept = []
            for row in rows:
                if row["kind"] == OBSERVATION_STORED:
                    continue
                if row["kind"] == "observation":
                    payload = row["payload"]
                    for slot, item in enumerate(observation_files(payload, located)):
                        payload["files"][slot].update(path=item["path"], offset=item["offset"], length=item["length"])
                    del payload["evidence_format"]
                kept.append(row)
            log.path.write_text("".join(json.dumps(row) + "\n" for row in kept))

        attempt, summary = self.seal("inline", inline)
        self.assertEqual(summary["observation_evidence"]["formats"], ["pack"])
        validate_record(attempt)
        pack = attempt / OBSERVATION_PACK
        pack.write_bytes(pack.read_bytes()[:-8] + b"\x00" * 8)
        with self.assertRaisesRegex(ValueError, "observation payload missing or changed"):
            validate_record(attempt)

    def test_an_unknown_declared_format_is_refused_by_the_import_and_the_validator(self):
        def declare(log):
            rows = rows_of(log)
            next(row for row in rows if row["kind"] == "observation")["payload"]["evidence_format"] = "pack-v9"
            log.path.write_text("".join(json.dumps(row) + "\n" for row in rows))

        with self.assertRaisesRegex(ValueError, "unknown observation evidence format"):
            self.seal("unknown", declare)
        attempt, _ = self.seal("later-unknown")
        validate_record(attempt)
        rows = [json.loads(line) for line in (attempt / "events.jsonl").read_text().splitlines()]
        row = next(row for row in rows if row["kind"] == "observation")
        row["payload"]["evidence_format"] = "pack-v9"  # the chain hash catches the edit first; a reader never guesses
        (attempt / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaises(ValueError):
            validate_record(attempt)
        with self.assertRaisesRegex(ValueError, "unknown observation evidence format"):
            observation_files(row["payload"])


if __name__ == "__main__":
    unittest.main()
