import json
import math
import unittest
from dataclasses import replace

from oeh_vla.contracts import ActionChunk, ActionSpace, ContractError


def space():
    # Synthetic fixture limits ONLY. No robot limits are inferred by production code.
    return ActionSpace((-2.0,) * 6 + (0.0,) + (-2.0,) * 6 + (0.0,),
                       (2.0,) * 6 + (1.0,) + (2.0,) * 6 + (1.0,), "synthetic-test-fixture")


def chunk():
    row = (0.12345678901234566,) * 6 + (0.5,) + (-0.0,) * 6 + (1.0,)
    return ActionChunk("ep", 1, 0, 0, space().action_space_id, "sha256:" + "a" * 64,
                       101.0, (row,), 1)


class ContractTests(unittest.TestCase):
    def test_wire_round_trip_preserves_values_and_signed_zero(self):
        original = chunk()
        restored = ActionChunk.from_dict(json.loads(json.dumps(original.to_dict(), allow_nan=False)))
        self.assertEqual(original, restored)
        self.assertEqual(math.copysign(1, restored.actions[0][7]), -1)
        self.assertEqual(restored.actions[0][0].hex(), original.actions[0][0].hex())

    def test_wrong_dimensions_and_mutable_rows(self):
        for rows in ((tuple([0.0] * 13),), (tuple([0.0] * 15),), ([0.0] * 14,), []):
            with self.subTest(rows=rows), self.assertRaises(ContractError):
                replace(chunk(), actions=rows)

    def test_rejects_nonfinite_and_boolean_values(self):
        for bad in (float("nan"), float("inf"), -float("inf"), True, "0.1", 10 ** 1000):
            row = list(chunk().actions[0])
            row[3] = bad
            with self.subTest(bad=str(bad)[:20]), self.assertRaises(ContractError):
                replace(chunk(), actions=(tuple(row),))

    def test_prefix_and_chunk_bounds(self):
        row = chunk().actions[0]
        self.assertEqual(len(replace(chunk(), actions=(row,) * 50, execute_prefix=50).actions), 50)
        for changes in ({"actions": ()}, {"actions": (row,) * 51}, {"execute_prefix": 0},
                        {"execute_prefix": 2}, {"execute_prefix": True}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                replace(chunk(), **changes)

    def test_identifiers_and_deadline_are_strict(self):
        for field, bad in (("epoch", True), ("observation_seq", -1), ("chunk_seq", 1.0),
                           ("episode_id", " "), ("model_id", "checkpoint-directory"),
                           ("action_space_id", "v1"), ("deadline_monotonic_s", float("nan")),
                           ("deadline_monotonic_s", 0.0)):
            with self.subTest(field=field), self.assertRaises(ContractError):
                replace(chunk(), **{field: bad})

    def test_robot_limits_must_be_supplied_and_well_formed(self):
        with self.assertRaises(TypeError):
            ActionSpace()
        for changes in ({"limits_source": ""}, {"lower": (0,) * 13}, {"upper": space().lower},
                        {"schema_version": "eef_v1"}, {"upper": (2.0,) * 14}):
            with self.subTest(changes=changes), self.assertRaises(ContractError):
                replace(space(), **changes)

    def test_limits_and_source_are_bound_to_action_space_identity(self):
        self.assertEqual(space(), ActionSpace.from_dict(space().to_dict()))
        self.assertNotEqual(space().action_space_id,
                            replace(space(), limits_source="a-different-config").action_space_id)
        limits = list(space().upper)
        limits[0] = 1.0
        self.assertNotEqual(space().action_space_id, replace(space(), upper=tuple(limits)).action_space_id)

    def test_wrong_order_and_units_rejected(self):
        for field in ("order", "units"):
            wire = space().to_dict()
            wire[field][0] = "different"
            with self.subTest(field=field), self.assertRaises(ContractError):
                ActionSpace.from_dict(wire)

    def test_unknown_or_missing_fields_rejected(self):
        for make in (chunk, space):
            obj = make()
            wire = obj.to_dict()
            wire["untrusted_extra"] = 1
            with self.assertRaises(ContractError):
                type(obj).from_dict(wire)
            del wire["untrusted_extra"]
            del wire[next(iter(wire))]
            with self.assertRaises(ContractError):
                type(obj).from_dict(wire)

    def test_range_validation_rejects_without_clamping(self):
        row = list(chunk().actions[0])
        row[0] = 2.00001
        bad = replace(chunk(), actions=(tuple(row),))
        with self.assertRaises(ContractError):
            space().validate_actions(bad.actions)
        self.assertEqual(bad.actions[0][0], 2.00001)


if __name__ == "__main__":
    unittest.main()
