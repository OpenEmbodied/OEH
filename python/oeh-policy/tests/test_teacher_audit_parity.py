"""Clock normalization must preserve audit integrity and semantic comparisons."""
import importlib.util
from pathlib import Path

import pytest

from oeh_policy.contracts import digest
from test_brain_teacher_channel import normalizer


def records(start=100, model="fixture"):
    return {
        "call-0001.json": {"started_monotonic_ns": start, "started_utc": start / 10,
                           "model": model, "full_input_sha256": "same-body"},
        "call-0001-output.json": {"completed_monotonic_ns": start + 10, "completed_utc": start / 10 + 1,
                                  "output": [{"text": "answer"}]},
    }


def test_audit_normalization_checks_raw_digest_before_comparing(tmp_path):
    left, right = records(), records(200)
    walks = [normalizer(tmp_path, rows) for rows in (left, right)]
    assert walks[0](left) == walks[1](right)
    events = [{"method": "teacher_codex", "input_artifact": "teacher/call-0001.json",
               "input_sha256": digest(rows["call-0001.json"])} for rows in (left, right)]
    assert walks[0](events[0]) == walks[1](events[1])
    with pytest.raises(AssertionError, match="raw artifact"):
        walks[0](events[1])
    changed = records(model="different")
    assert normalizer(tmp_path, changed)(changed) != walks[0](left)


def test_audit_normalization_requires_clocks_and_completion_order(tmp_path):
    missing = records()
    del missing["call-0001.json"]["started_utc"]
    with pytest.raises(KeyError):
        normalizer(tmp_path, missing)
    backwards = records()
    backwards["call-0001-output.json"]["completed_monotonic_ns"] = 99
    with pytest.raises(AssertionError):
        normalizer(tmp_path, backwards)


def test_first_request_comparison_normalizes_only_clock_values():
    path = Path(__file__).resolve().parents[3] / "experiments/openwam-gpt-hybrid/brain-check/brain_check.py"
    spec = importlib.util.spec_from_file_location("brain_check_clock_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    left, right = records()["call-0001.json"], records(200)["call-0001.json"]
    for compare in (module.without_ids, lambda value: module.masked(value, set(), [], [])):
        assert compare(left) == compare(right)
        assert compare(left) != compare({**right, "model": "different"})
        assert compare(left) != compare({k: v for k, v in right.items() if k != "started_utc"})


@pytest.mark.parametrize("method", ["vla_inference", "internal_native_brain"])
def test_non_teacher_hashes_are_compared_without_artifact_clock_normalization(tmp_path, method):
    artifacts = records()
    walk = normalizer(tmp_path, artifacts)
    # Even a coincidentally matching hash does not make this a teacher artifact.
    payload = {"method": method, "input_sha256": digest(artifacts["call-0001.json"])}
    if method == "internal_native_brain":
        payload["input_artifact"] = "brain-request-000001.json"
    event = {"kind": "model_call", "payload": payload}
    assert walk(event) == event
    different = {"kind": "model_call", "payload": {**payload, "input_sha256": "different"}}
    assert walk(event) != walk(different)


def test_teacher_digest_must_match_the_named_artifact(tmp_path):
    artifacts = records()
    artifacts["call-0002.json"] = {**artifacts["call-0001.json"], "started_monotonic_ns": 200}
    walk = normalizer(tmp_path, artifacts)
    payload = {"method": "teacher_codex", "input_artifact": "teacher/call-0001.json",
               "input_sha256": digest(artifacts["call-0002.json"])}
    with pytest.raises(AssertionError, match="raw artifact"):
        walk(payload)
    with pytest.raises(AssertionError, match="no matching input artifact"):
        walk({**payload, "input_artifact": "teacher/call-9999.json"})
