"""Nomination guards and lossless copying; all fixture data is synthetic."""
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from oeh_vla.trajectory import CAMERAS, EpisodeWriter, load_array
from oeh_vla.openwam_export import EEF_FRAME_CONTRACT, required_sim_calibration

spec = importlib.util.spec_from_file_location("nomination", Path(__file__).resolve().parents[1] / "experiments/harness-vla/nominate_training.py")
nomination = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nomination)


def fixture(path, *, kind="simulation", sim_time=True, capture="server", success=True):
    # Simulation label solely exercises the validator, never exported as data.
    meta = dict(episode_id="nomination-unit-test", task="build_tower", seed=0,
                reset={"epoch": 1}, model={"id": "unit-test"}, source={"kind": "synthetic-unit-test"},
                action_space={"id": "joint14", "dimension": 14}, data_kind=kind,
                training_eligible=False, embodiment="arx_x5", instruction="unit test only",
                eef_frame_contract=EEF_FRAME_CONTRACT, eef_calibration=required_sim_calibration())
    with EpisodeWriter(path, meta) as writer:
        for i in range(2):
            writer.append_observation(observation_seq=i, state=np.arange(14, dtype=np.float32),
                cameras={key: np.full((4, 6, 3), i, np.uint8) for key in CAMERAS},
                timestamp_ns=100+i*10, sim_time_s=i*.04 if sim_time else None,
                metadata={"capture_source": capture})
        writer.append_proposal(dict(episode_id="nomination-unit-test", epoch=1, observation_seq=0, chunk_seq=0,
                                    action_space_id="joint14", model_id="unit-test", deadline_monotonic_s=10.0,
                                    actions=np.zeros((2, 14)), execute_prefix=2))
        writer.append_transition(pre_seq=0, post_seq=1, proposed_action=np.zeros(14),
                                 executed_action=np.zeros(14), timestamp_ns=105)
        writer.finalize(native_outcome={"success": success, "provenance": "synthetic unit test"})


def digest_tree(path):
    return {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


def test_nomination_preserves_source_and_all_recorded_arrays(tmp_path):
    source, target = tmp_path / "raw", tmp_path / "selected"
    fixture(source)
    before = digest_tree(source)
    summary = nomination.nominate(source, target, reason="unit test only")
    assert digest_tree(source) == before
    assert summary["native_outcome"]["success"] is True
    original = json.loads((source / "manifest.json").read_text())
    selected = json.loads((target / "manifest.json").read_text())
    assert original["metadata"]["training_eligible"] is False
    assert selected["metadata"]["training_eligible"] is True
    assert selected["metadata"]["source"]["training_nomination"]["loader_validated"] is False
    old_records = [json.loads(line) for line in (source / "records.jsonl").read_text().splitlines()]
    new_records = [json.loads(line) for line in (target / "records.jsonl").read_text().splitlines()]
    assert old_records == new_records
    for a, b in zip(old_records, new_records):
        if a["type"] == "observation":
            np.testing.assert_array_equal(load_array(source, a["state"]), load_array(target, b["state"]))
    assert digest_tree(source / "arrays") == digest_tree(target / "arrays")
    with pytest.raises(FileExistsError):
        nomination.nominate(source, target, reason="unit test")


@pytest.mark.parametrize("kwargs", [{"kind": "synthetic"}, {"sim_time": False}, {"capture": "reception"}, {"success": None}, {"success": False}])
def test_invalid_nomination_never_creates_candidate(tmp_path, kwargs):
    source, target = tmp_path / "raw", tmp_path / "selected"
    fixture(source, **kwargs)
    with pytest.raises(ValueError):
        nomination.nominate(source, target, reason="unit test")
    assert not target.exists()


def test_candidate_cannot_be_inside_source(tmp_path):
    source = tmp_path / "raw"
    fixture(source)
    with pytest.raises(ValueError, match="outside"):
        nomination.nominate(source, source / "selected", reason="unit test")
