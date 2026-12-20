"""A comparison's require_equal paths must resolve in the sealed condition spec of both sides.

The report compares ``plain(ConditionSpec)`` field by field and counts an absent or null value as a mismatch, so
a path such as ``policy.env`` (the spec field is ``policy.policy_env``) made every pilot pair a
configuration_mismatch whatever the episodes did. Such a path is now refused when the config loads.
"""
import json
from pathlib import Path

import pytest

from oeh_eval.record import plain, sha_file
from oeh_eval.report import _field
from oeh_eval.robodojo import RoboDojoConfig

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def pilot(tmp_path, change=None):
    """The shipped pilot config with its task panel frozen the way ops/pod/fill_pilot.py freezes it."""
    data = json.loads((EXAMPLES / "robodojo-pilot.json").read_text())
    panel = EXAMPLES / "task-panel.json"
    data["task_panel"].update(path=str(panel), sha256=sha_file(panel))
    if change:
        change(data)
    path = tmp_path / "campaign.json"
    path.write_text(json.dumps(data))
    return RoboDojoConfig.load(path)


def test_the_pilot_config_loads_and_every_required_field_is_comparable(tmp_path):
    config = pilot(tmp_path)
    assert {c.id for c in config.comparisons} == {"direct_vs_oeh_fast", "oeh_fast_vs_hybrid"}
    for comparison in config.comparisons:
        left, right = (plain(config.conditions[side]) for side in (comparison.left, comparison.right))
        for path in comparison.require_equal:
            assert _field(left, path) is not None and _field(right, path) is not None, (comparison.id, path)
    fields = {path for comparison in config.comparisons for path in comparison.require_equal}
    assert {"policy.policy_env", "policy.policy_dir"} <= fields


def test_the_five_seed_example_uses_spec_field_names():
    data = json.loads((EXAMPLES / "robodojo-five-seed.json").read_text())
    fields = {path for comparison in data["comparisons"] for path in comparison["require_equal"]}
    assert "policy.policy_env" in fields and not fields & {"policy.env", "policy.dir"}


@pytest.mark.parametrize("path", ["policy.env", "policy.dir", "inputs.no_such_field", "policy.endpoint"])
def test_an_unresolvable_require_equal_path_is_refused_at_load(tmp_path, path):
    def change(data):
        data["comparisons"][0]["require_equal"].append(path)  # direct_vs_oeh_fast; direct has no endpoint
    with pytest.raises(ValueError, match=f"require_equal path '{path}' does not resolve in condition"):
        pilot(tmp_path, change)


def _state_row(descriptor, **changes):
    from oeh_eval.record import encoded, sha_bytes
    from oeh_eval.report import initial_state_sha256
    observation = {"descriptor": descriptor, "sha256": sha_bytes(encoded(descriptor))}
    return {"attempt_id": "a", "status": "completed", "status_reason": None,
            "condition_spec": {"policy": {"policy_env": "/env"}}, "runtime_config": {},
            "native": {"valid": True, "success": False, "actual_layout": "0"}, "evidence_complete": True,
            "evidence_issues": [], "seed": 0, "initial_observation_sha256": observation["sha256"],
            "initial_state_sha256": initial_state_sha256(observation), "action_sha256": ["x"], "actions": [[0.0]],
            "parity_atol": 1e-5, "episode_wall_seconds": 1.0, "tokens": None, **changes}


def test_pairs_match_on_the_initial_state_and_report_whether_images_were_identical():
    """RoboDojo's Isaac Sim renders the same seed, layout and state with different pixel noise run to run: its pairs
    match on the initial observation without images, and say whether the images were identical."""
    from oeh_eval.report import _pair
    comparison = {"id": "direct_vs_oeh_fast", "left": "d", "right": "f", "require_equal": ["policy.policy_env"],
                  "match_on": ["seed", "actual_layout", "initial_state_sha256"]}
    state = {"state": {"left_ee_pose": "p"}, "instruction": "sort the objects"}
    left = _state_row({**state, "vision": {"cam_head": "render-1"}})
    right = _state_row({**state, "vision": {"cam_head": "render-2"}})
    pair = _pair(left, right, comparison)
    assert (pair["status"], pair["initial_observation_identical"]) == ("matched", False)
    moved = _state_row({**state, "state": {"left_ee_pose": "q"}, "vision": {"cam_head": "render-1"}})
    assert _pair(left, moved, comparison)["status"] == "initial_state_mismatch"
    exact = dict(comparison, match_on=["seed", "actual_layout", "initial_observation_sha256"])
    assert _pair(left, right, exact)["status"] == "initial_observation_mismatch"
    same = _state_row({**state, "vision": {"cam_head": "render-1"}})
    assert _pair(left, same, comparison)["initial_observation_identical"] is True


@pytest.mark.parametrize("left, right, expected", [
    (["a", "b", "c"], ["a", "b", "c"], None),  # identical
    (["a", "b", "c"], ["x", "b", "c"], 0),
    (["a", "b", "c"], ["a", "x", "c"], 1),  # the first difference, not the last
    (["a", "b", "x"], ["a", "y", "z"], 1),
    (["a", "b"], ["a", "b", "c"], 2),  # a strict prefix diverges at its length
    (["a", "b", "c"], ["a"], 1),
    ([], ["a"], None),  # nothing to compare
    (["a"], [], None),
])
def test_a_matched_pair_names_the_first_proposal_whose_hash_differs(left, right, expected):
    from oeh_eval.report import _pair
    comparison = {"id": "direct_vs_oeh_fast", "left": "d", "right": "f", "require_equal": ["policy.policy_env"],
                  "match_on": ["seed", "initial_observation_sha256"]}
    descriptor = {"state": {"q": [0.0]}, "vision": {"cam": "frame"}}
    pair = _pair(_state_row(descriptor, action_sha256=left, actions=[[0.0]] * len(left)),
                 _state_row(descriptor, action_sha256=right, actions=[[0.0]] * len(right)), comparison)
    assert pair["status"] == "matched"
    assert pair["action_parity_first_divergence"] == expected
    assert pair["action_counts"] == [len(left), len(right)]


def test_kept_seeds_that_differ_part_a_robotwin_pair_on_the_layout_not_on_a_setting():
    """RoboTwin's expert check is not reproducible, so the conditions of one case can keep different seeds, and the
    instruction seeded from the kept seed differs with them (place_bread_skillet under J: 100001 / 100000 / 100004)."""
    from oeh_eval.report import _pair
    comparison = {"id": "direct_vs_oeh_fast", "left": "d", "right": "f", "require_equal": ["policy.policy_env"],
                  "match_on": ["seed", "actual_layout", "initial_observation_sha256"]}

    def row(layout, instruction, **client):
        base = _state_row({"state": {"left_ee_pose": layout}, "instruction": instruction})
        base["native"] = dict(base["native"], actual_layout=layout)
        base["runtime_config"] = {"robotwin_client": {"task_name": "place_bread_skillet", "instruction": instruction,
                                                      **client}}
        return base

    pair = _pair(row("100001", "put the bread in the skillet"), row("100000", "move the bread into the pan"),
                 comparison)
    assert (pair["status"], pair["left"], pair["right"]) == ("layout_mismatch", "100001", "100000")
    assert [item["field"] for item in pair["layout_derived"]] == ["robotwin_client.instruction"]
    # Another setting that differs as well is still a runtime-config mismatch, and so is an instruction that differs
    # on the same layout.
    assert _pair(row("100001", "a"), row("100000", "b", step_lim=900), comparison)["status"] == "runtime_config_mismatch"
    assert _pair(row("100000", "a"), row("100000", "b"), comparison)["status"] == "runtime_config_mismatch"
