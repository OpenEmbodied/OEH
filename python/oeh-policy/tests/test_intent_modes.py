"""The intent schema the brain is shown states each mode's fields as the validators enforce them.

On the pod (2026-09-25) Codex sent `arm` with a vla intent: valid under the flat schema it was shown, refused by the
method ("parameters do not match selected capability"). The kernel's schema subset cannot express per-mode field
sets, so the schema states them in descriptions generated from the validators' own tables.
"""
import pytest

from oeh_policy import single_arm
from oeh_policy.actions import MODE_FIELDS, Method, intent_schema


def test_dual_arm_schema_states_the_fields_the_validator_requires():
    schema = intent_schema(8)
    for mode, fields in MODE_FIELDS.items():
        assert f"{mode}: {', '.join(fields) or 'no other field'}" in schema["description"]
    for field in ("subgoal", "arm", "delta_xyz", "opening"):
        modes = [mode for mode, fields in MODE_FIELDS.items() if field in fields]
        assert schema["properties"][field]["description"] == f"Only with mode {' or '.join(modes)}."
    # What the kernel checks is unchanged: the same flat structure, which it validates.
    assert (schema["additionalProperties"], sorted(schema["required"])) == (
        False, ["execute_steps", "mode", "observation_id", "phase", "target"])


def test_single_arm_schema_states_the_fields_the_validator_requires():
    schema = single_arm.intent_schema(4)
    for mode, fields in single_arm.MODES.items():
        assert f"{mode}: {', '.join(sorted(fields)) or 'no other field'}" in schema["description"]
    assert schema["properties"]["gripper_command"]["description"] == "Only with mode gripper."


def test_a_vla_intent_with_an_arm_is_refused_and_without_it_accepted():
    method = Method({"max_chunk_steps": 8, "mode": "hybrid"})
    intent = {"observation_id": "o", "mode": "vla", "phase": "grasp", "execute_steps": 2,
              "target": "smooth bowl with glossy finish nearest the left gripper",
              "subgoal": "Secure the bowl at its rim and lift it slightly to check retention."}
    method.check_intent(intent)
    with pytest.raises(ValueError, match="parameters do not match selected capability"):
        method.check_intent({**intent, "arm": "left"})  # the pod's refused intent
