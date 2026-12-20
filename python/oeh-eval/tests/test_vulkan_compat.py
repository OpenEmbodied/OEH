"""The driver-595 Vulkan compatibility hook is driver-gated and pinned (oeh_eval.vulkan_compat)."""

import hashlib

import pytest

from oeh_eval import vulkan_compat as vc


def live(*drivers):
    return {"gpu_model": "NVIDIA L40S", "driver_version": drivers[0] if len(set(drivers)) == 1 else None,
            "gpus": [{"name": "NVIDIA L40S", "driver_version": d} for d in drivers]}


@pytest.fixture
def wrapper(tmp_path):
    """A wrapper laid out like the vendored copy (cache at parents[3]), prepared."""
    path = tmp_path / "robodawn" / "scripts" / "robodojo" / "compat" / "vulkan_driver_compat.py"
    path.parent.mkdir(parents=True)
    path.write_text("print('wrapper')\n")
    marker = vc.prepared_marker(path)
    marker.parent.mkdir(parents=True)
    marker.write_text("{}\n")
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def pointed_at(path, sha, mode="auto"):
    return {vc.MODE: mode, vc.WRAPPER: str(path), vc.WRAPPER_SHA256: sha}


def test_the_vendored_wrapper_matches_its_pin():
    assert vc.DEFAULT_WRAPPER.is_file()
    assert hashlib.sha256(vc.DEFAULT_WRAPPER.read_bytes()).hexdigest() == vc.WRAPPER_PIN
    assert (vc.DEFAULT_WRAPPER.parent / "vulkan_probe.py").is_file()
    assert hashlib.sha256(vc.DEFAULT_WRAPPER.with_name("vulkan_probe.py").read_bytes()).hexdigest() == vc.PROBE_PIN


def test_a_modified_default_probe_is_refused(wrapper, monkeypatch):
    path, sha = wrapper
    monkeypatch.setattr(vc, "DEFAULT_WRAPPER", path)
    monkeypatch.setattr(vc, "WRAPPER_PIN", sha)
    path.with_name("vulkan_probe.py").write_text("# modified probe\n")
    with pytest.raises(ValueError, match="probe missing or changed"):
        vc.decide({}, live("595.91.07"))


def test_off_changes_nothing_even_on_595():
    decision = vc.decide({vc.MODE: "off"}, live("595.91.07"))
    assert decision == {"mode": "off", "wrap": False, "reason": "OEH_VULKAN_COMPAT=off"}
    assert vc.wrap(["bash", "robodojo.sh"], decision) == ["bash", "robodojo.sh"]


@pytest.mark.parametrize("drivers", [("580.159.04",), ("570.133.20", "570.133.20"), ("580.126.20", "595.91.07")])
def test_a_host_that_is_not_all_595_runs_unchanged_by_default(drivers):
    decision = vc.decide({}, live(*drivers))
    assert decision["mode"] == "auto" and decision["wrapper_sha256"] == vc.WRAPPER_PIN
    assert decision["wrap"] is False and "not the affected 595.x" in decision["reason"]
    assert vc.wrap(["bash", "robodojo.sh"], decision) == ["bash", "robodojo.sh"]


def test_595_wraps_the_simulator_command(wrapper):
    path, sha = wrapper
    decision = vc.decide(pointed_at(path, sha), live("595.91.07", "595.91.07"))
    assert decision["wrap"] is True and decision["wrapper_sha256"] == sha and decision["driver_majors"] == [595, 595]
    command = vc.wrap(["bash", "robodojo.sh", "eval"], decision, gpu_index=3, python="/py")
    assert command == ["/py", str(path), "--isaac51", "--gpu-index", "3", "--", "bash", "robodojo.sh", "eval"]


def test_a_changed_missing_or_unprepared_wrapper_is_refused_on_595(wrapper, tmp_path):
    path, sha = wrapper
    with pytest.raises(ValueError, match="pinned"):
        vc.decide(pointed_at(path, "0" * 64), live("595.91.07"))
    with pytest.raises(ValueError, match="wrapper missing"):
        vc.decide(pointed_at(tmp_path / "absent.py", sha), live("595.91.07"))
    vc.prepared_marker(path).unlink()
    with pytest.raises(ValueError, match="not prepared"):
        vc.decide(pointed_at(path, sha), live("595.91.07"))


def test_a_malformed_setting_is_refused_and_an_unreadable_driver_is_left_alone(wrapper):
    path, sha = wrapper
    with pytest.raises(ValueError, match="must be one of"):
        vc.decide({vc.MODE: "on"}, live("595.91.07"))
    with pytest.raises(ValueError, match="or neither"):
        vc.decide({vc.WRAPPER: str(path)}, live("595.91.07"))
    decision = vc.decide({}, {"error": "nvidia-smi: not found"})
    assert decision["wrap"] is False and decision["reason"].startswith("driver unreadable")
