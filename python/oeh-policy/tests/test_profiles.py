import json
from pathlib import Path

import pytest

from oeh_policy.contracts import validate_config
from oeh_policy.escalation import validate_escalation
from oeh_policy.profiles import (DUAL_ARM_EE16, PLACEHOLDER, SINGLE_ARM_EEF, check_embodiment,
                                 check_primitive_limits, normalize_benchmark, profile_for)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.mark.parametrize("benchmark,profile", [("robodojo", DUAL_ARM_EE16), ("robotwin", DUAL_ARM_EE16),
                                               ("libero", SINGLE_ARM_EEF), ("libero_plus", SINGLE_ARM_EEF),
                                               ("libero-plus", SINGLE_ARM_EEF)])
def test_benchmark_selects_its_profile(benchmark, profile):
    assert profile_for(benchmark) is profile
    assert check_embodiment(profile.name, benchmark) is profile
    assert profile.persona_path.is_file()


def test_libero_plus_spellings_normalise():
    assert normalize_benchmark("libero-plus") == normalize_benchmark("libero_plus") == "libero_plus"
    with pytest.raises(ValueError, match="no embodiment profile"):
        profile_for("maniskill")


@pytest.mark.parametrize("value,benchmark,message", [
    (None, "robodojo", "required"), ("tri_arm", "robodojo", "unknown"),
    ("single_arm_eef", "robodojo", "does not match"), ("single_arm_eef", "robotwin", "does not match"),
    ("dual_arm_ee16", "libero", "does not match"), ("dual_arm_ee16", "libero-plus", "does not match")])
def test_mismatched_or_missing_embodiment_fails(value, benchmark, message):
    with pytest.raises(ValueError, match=message):
        check_embodiment(value, benchmark)


def test_conventions_differ_where_the_native_contracts_do():
    assert SINGLE_ARM_EEF.quaternion == "xyzw" and DUAL_ARM_EE16.quaternion == "wxyz"
    assert SINGLE_ARM_EEF.openness(-1) == 1 and SINGLE_ARM_EEF.openness(1) == 0
    assert DUAL_ARM_EE16.openness(1) == 1 and DUAL_ARM_EE16.openness(0) == 0
    assert SINGLE_ARM_EEF.cameras == ("agentview", "eye_in_hand") and len(DUAL_ARM_EE16.cameras) == 3
    assert SINGLE_ARM_EEF.arms == ("left",) and DUAL_ARM_EE16.arms == ("left", "right")


def test_robodojo_configuration_requires_its_profile(config):
    assert validate_config(config)["embodiment"] == "dual_arm_ee16"
    with pytest.raises(ValueError, match="does not match"):
        validate_config({**config, "embodiment": "single_arm_eef"})
    missing = dict(config)
    missing.pop("embodiment")
    with pytest.raises(ValueError, match="embodiment"):
        validate_config(missing)


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.template.json")), ids=lambda p: p.name)
def test_every_template_declares_the_profile_of_its_benchmark(path):
    template = json.loads(path.read_text())
    check_embodiment(template.get("embodiment"), template.get("benchmark", "robodojo"))


def test_hybrid_templates_cite_their_control_rate_and_validate():
    for path in EXAMPLES.glob("*hybrid.template.json"):
        escalation = json.loads(path.read_text())["escalation"]
        assert validate_escalation(escalation)["control_hz_source"].strip(), path.name
    with pytest.raises(ValueError, match="control_hz_source"):
        validate_escalation({**json.loads((EXAMPLES / "openwam-hybrid.template.json").read_text())["escalation"],
                             "control_hz_source": 25})


def test_primitive_limits_refuse_unfilled_pinned_values():
    dual = {"chunk_rows": 32, "frame": "robotwin_world", "quaternion": "wxyz",
            "left_xyz_bounds": [[-1, 0], [-1, 1], [0, 2]], "right_xyz_bounds": [[0, 1], [-1, 1], [0, 2]],
            "bounds_source": "pinned embodiment config"}
    assert check_primitive_limits(DUAL_ARM_EE16, dual)["chunk_rows"] == 32
    for change in ({"left_xyz_bounds": PLACEHOLDER}, {"bounds_source": PLACEHOLDER},
                   {"chunk_rows": 33}, {"quaternion": "xyzw"}, {"right_xyz_bounds": [[1, 0], [0, 1], [0, 1]]}):
        with pytest.raises(ValueError):
            check_primitive_limits(DUAL_ARM_EE16, {**dual, **change})
    single = {"chunk_rows": 32, "bounds_frame": "home_anchored_base_axes",
              "workspace_bounds_m": [[-.5, .5], [-.5, .5], [-.5, .5]], "bounds_source": "design value"}
    assert check_primitive_limits(SINGLE_ARM_EEF, single)["workspace_bounds_m"][2] == [-.5, .5]
    with pytest.raises(ValueError, match="contain the first-seen pose"):
        check_primitive_limits(SINGLE_ARM_EEF, {**single, "workspace_bounds_m": [[.1, .5], [-.5, .5], [-.5, .5]]})
    with pytest.raises(ValueError, match="exactly"):
        check_primitive_limits(SINGLE_ARM_EEF, dual)
