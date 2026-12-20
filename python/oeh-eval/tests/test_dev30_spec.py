"""The v2 development panel (dev30) and its specs: disjoint from the formal cases; the dev30 lock is the formal
rounds' two arms (direct, review every chunk), the guard lock is arm R2 (review with the v2 guard), the brain
check is two one-arm locks, and the candidate iteration adds direct alone and the guard arm on the brain channel."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

from oeh_eval.matrix import compile_matrix, load_spec
from oeh_eval.panel import load_case

from test_default_spec import STEP_LIM, build_panel60_pod
from test_matrix import PINS, write
from test_review_spec import FORMAL_CASES, cases

PACKAGE = Path(__file__).resolve().parents[1]
REPO = PACKAGE.parents[1]
SPEC = PACKAGE / "examples/matrix/robodojo-review-dev30.yaml"
PANEL = PACKAGE / "examples/task-panel-robodojo-dev30.json"
PANEL60 = PACKAGE / "examples/task-panel-robodojo-panel60.json"
DEV30_CASES = REPO / "experiments/openwam-gpt-hybrid/dev30-cases.txt"
PANEL_SHA256 = "51c08a357119b1f703bb83ad5abd60c58bbb0244d98cca5ddcc4cf97ecaec7b4"


class Dev30PanelTest(unittest.TestCase):
    def test_the_panel_is_pinned_and_every_case_loads(self):
        self.assertEqual(hashlib.sha256(PANEL.read_bytes()).hexdigest(), PANEL_SHA256)
        ids = cases(DEV30_CASES)
        self.assertEqual((len(ids), len(set(ids))), (30, 30))
        for case_id in ids:
            load_case({"path": str(PANEL), "sha256": PANEL_SHA256, "case_id": case_id}, "robodojo")

    def test_no_formal_case_and_three_per_task(self):
        ids = cases(DEV30_CASES)
        self.assertFalse(set(ids) & set(cases(FORMAL_CASES)))
        tasks = [case.split("__")[0] for case in ids]
        self.assertEqual({tasks.count(task) for task in tasks}, {3})
        self.assertEqual(len(set(tasks)), 10)

    def test_the_spec_is_the_formal_review_spec_on_the_dev_panel(self):
        spec = load_spec(SPEC)
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [("openwam_direct", "direct"), ("openwam_oeh_review", "oeh_review")])
        self.assertNotIn("hybrid_v4", spec)
        formal = load_spec(PACKAGE / "examples/matrix/robodojo-review-panel60.yaml")
        for key in set(formal) | set(spec):
            if key not in ("campaign_id", "panel"):
                self.assertEqual(spec.get(key), formal.get(key), key)
        self.assertTrue(spec["panel"].endswith("/task-panel-robodojo-dev30.json"))


class Dev30SpecPodTest(unittest.TestCase):
    """The spec compiles on a fixture pod. The fixture's layouts are not RoboDojo's, so the fixture's own panel60
    stands in for the panel here; the real panel's hashes are checked when the spec compiles on a pod."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        text = SPEC.read_text(encoding="utf-8").replace("task-panel-robodojo-dev30.json",
                                                       "task-panel-robodojo-panel60.json")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        self.spec = write(self.tmp / "robodojo-review-dev30.yaml", text)
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def test_the_lock_freezes_the_every_chunk_review_arm(self):
        lock = compile_matrix(self.spec, self.tmp / "out", roots=self.pod["roots"], state=self.pod["state"],
                              roles=["pilot"])
        self.assertEqual(lock.get("warnings", []), [])
        self.assertTrue(lock["cases"])
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]),
                             ["openwam_direct", "openwam_oeh_review"])
            review = json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8"))
            self.assertNotIn("schedule", review["review"])


BRAIN_CHECK_CASES = REPO / "experiments/openwam-gpt-hybrid/dev30-brain-check-cases.txt"


class BrainCheckSpecTest(unittest.TestCase):
    """The brain-channel check: two one-arm locks over six dev30 cases whose frozen review configs differ only in
    review.teacher.channel (brain, or absent: the python channel as in every formal round)."""

    def test_six_panel60_extras_of_dev30_and_no_formal_case(self):
        ids = cases(BRAIN_CHECK_CASES)
        self.assertEqual(len(set(ids)), 6)
        self.assertLessEqual(set(ids), set(cases(DEV30_CASES)))
        self.assertFalse(set(ids) & set(cases(FORMAL_CASES)))

    def test_the_two_specs_are_dev30s_review_arm_apart_from_the_channel(self):
        brain, pyref = (load_spec(PACKAGE / f"examples/matrix/robodojo-review-dev30-{kind}.yaml")
                        for kind in ("brain", "pyref"))
        dev30 = load_spec(SPEC)
        for spec in (brain, pyref):
            self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                             [("openwam_oeh_review", "oeh_review")])
            self.assertEqual(spec["comparisons"], [])
            self.assertEqual(spec["benchmarks"], dev30["benchmarks"])
            self.assertEqual(spec["panel"], dev30["panel"])
        self.assertEqual(brain["review"]["teacher"].pop("channel"), "brain")
        self.assertNotIn("channel", pyref["review"]["teacher"])
        self.assertEqual(brain["review"], pyref["review"])
        self.assertEqual(pyref["review"], dev30["review"])
        self.assertEqual({brain["campaign_id"], pyref["campaign_id"]},
                         {"openwam-gpt-review-dev30-brain", "openwam-gpt-review-dev30-pyref"})


class PodFixture(unittest.TestCase):
    """The fixture pod (panel60 standing in for dev30's panel) and helpers to compile a spec on it."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.tmp = Path(self.temp.name).resolve()
        self.pod = build_panel60_pod(self.tmp)
        template = "python/oeh-policy/examples/openwam-review.template.json"
        shutil.copy(REPO / template, write(self.pod["oeh"] / template, ""))
        self.environ = patch.dict(os.environ, {"FAKE_STEP_LIM": str(STEP_LIM)})
        self.environ.start()

    def tearDown(self):
        self.environ.stop()
        self.temp.cleanup()

    def compiled(self, source, name):
        text = source.read_text(encoding="utf-8").replace("task-panel-robodojo-dev30.json",
                                                         "task-panel-robodojo-panel60.json")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        spec = write(self.tmp / f"{name}.yaml", text)
        lock = compile_matrix(spec, self.tmp / name, roots=self.pod["roots"], state=self.pod["state"],
                              roles=["pilot"])
        self.assertEqual(lock.get("warnings", []), [])
        self.assertTrue(lock["cases"])
        return lock

    def configs(self, lock, name):
        """{case id: (seeds, {condition: its entry in the case config, the lock directory as <out>})}."""
        made = {}
        for case in lock["cases"]:
            text = Path(case["config"]).read_text(encoding="utf-8").replace(str(self.tmp / name), "<out>")
            made[case["case_id"]] = (case["seeds"], json.loads(text)["conditions"])
        return made


class BrainCheckPodTest(PodFixture):
    """Both brain-check specs compile on the fixture pod (panel60, which holds the six cases, standing in for dev30's
    panel as above)."""

    def frozen(self, kind):
        source = PACKAGE / f"examples/matrix/robodojo-review-dev30-{kind}.yaml"
        text = source.read_text(encoding="utf-8").replace("task-panel-robodojo-dev30.json",
                                                         "task-panel-robodojo-panel60.json")
        for key, pin in self.pod["heads"].items():
            text = text.replace(PINS[key], pin)
        spec = write(self.tmp / source.name, text)
        lock = compile_matrix(spec, self.tmp / kind, roots=self.pod["roots"], state=self.pod["state"],
                              roles=["pilot", "real"], case_ids=cases(BRAIN_CHECK_CASES))
        self.assertEqual(lock.get("warnings", []), [])
        self.assertEqual(sorted(case["case_id"] for case in lock["cases"]), sorted(cases(BRAIN_CHECK_CASES)))
        frozen = {}
        for case in lock["cases"]:
            data = json.loads(Path(case["config"]).read_text(encoding="utf-8"))
            self.assertEqual(list(data["conditions"]), ["openwam_oeh_review"])
            text = Path(case["policy_configs"]["oeh_review"]["path"]).read_text(encoding="utf-8")
            frozen[case["case_id"]] = json.loads(text.replace(str(self.tmp / kind), "<out>"))
        return frozen

    def test_each_case_freezes_the_same_review_config_but_for_the_channel(self):
        brain, pyref = self.frozen("brain"), self.frozen("pyref")
        self.assertEqual(sorted(brain), sorted(pyref))
        for case_id, config in brain.items():
            self.assertEqual(config["review"]["teacher"].pop("channel"), "brain")
            self.assertNotIn("channel", pyref[case_id]["review"]["teacher"])
            self.assertNotIn("schedule", pyref[case_id]["review"])
            self.assertEqual(config, pyref[case_id], case_id)


GUARD_SPEC = PACKAGE / "examples/matrix/robodojo-review-dev30-guard.yaml"


class GuardSpecTest(unittest.TestCase):
    """Arms R2/R3: dev30's two teacher arms with the v2 guard, in a lock of their own (direct is the dev30 lock's)."""

    def test_the_guard_lock_is_dev30s_teacher_arms_plus_the_v2_guard(self):
        from oeh_policy.review_guard import EXAMPLE
        spec, dev30 = load_spec(GUARD_SPEC), load_spec(SPEC)
        self.assertEqual(spec["campaign_id"], "openwam-gpt-review-dev30-guard")
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]],
                         [("openwam_oeh_review", "oeh_review")])
        self.assertEqual(spec["comparisons"], [])
        guard = spec["review"].pop("guard")
        self.assertEqual({k: v for k, v in EXAMPLE.items() if v not in (0, False) and k != "gripper_delta"},
                         {k: v for k, v in guard.items() if k != "gripper_delta"})
        self.assertEqual(spec["review"], dev30["review"])
        self.assertNotIn("hybrid_v4", spec)
        for key in ("panel", "benchmarks", "brain", "escalation", "defaults", "roots", "state", "roles"):
            self.assertEqual(spec[key], dev30[key], key)

    def test_the_review_arm_freezes_the_v2_guard(self):
        from oeh_policy.review_guard import EXAMPLE
        pod_test = Dev30SpecPodTest("test_the_lock_freezes_the_every_chunk_review_arm")
        pod_test.setUp()
        try:
            text = GUARD_SPEC.read_text(encoding="utf-8").replace("task-panel-robodojo-dev30.json",
                                                                 "task-panel-robodojo-panel60.json")
            for key, pin in pod_test.pod["heads"].items():
                text = text.replace(PINS[key], pin)
            spec = write(pod_test.tmp / GUARD_SPEC.name, text)
            lock = compile_matrix(spec, pod_test.tmp / "guard", roots=pod_test.pod["roots"],
                                  state=pod_test.pod["state"], roles=["pilot"])
            self.assertEqual(lock.get("warnings", []), [])
            self.assertTrue(lock["cases"])
            for case in lock["cases"]:
                configs = {role: json.loads(Path(case["policy_configs"][role]["path"]).read_text(encoding="utf-8"))
                           for role in ("oeh_review",)}
                self.assertNotIn("oeh_direct", case["policy_configs"])
                for role, config in configs.items():
                    self.assertEqual(config["review"]["guard"], EXAMPLE, role)
                self.assertNotIn("schedule", configs["oeh_review"]["review"])
        finally:
            pod_test.tearDown()


DIRECT_SPEC = PACKAGE / "examples/matrix/robodojo-review-dev30-direct.yaml"
GUARD_BRAIN_SPEC = PACKAGE / "examples/matrix/robodojo-review-dev30-guard-brain.yaml"


class CandidateSpecTest(unittest.TestCase):
    """The candidate iteration (amendment 5): direct once, R0 and the candidate guard arm twice each, every attempt a
    one-arm lock of its own. Direct alone is dev30's direct arm; the guard arm on the brain channel is the guard lock's
    arm but for review.teacher.channel."""

    def test_the_direct_spec_is_dev30_without_its_review_arm(self):
        spec, dev30 = load_spec(DIRECT_SPEC), load_spec(SPEC)
        self.assertEqual(spec["campaign_id"], "openwam-gpt-review-dev30-direct")
        self.assertEqual([(c["id"], c["role"]) for c in spec["conditions"]], [("openwam_direct", "direct")])
        self.assertEqual(spec["conditions"][0], dev30["conditions"][0])
        self.assertEqual(spec["comparisons"], [])
        self.assertNotIn("review", spec)
        for key in set(spec) | set(dev30):
            if key not in ("campaign_id", "conditions", "comparisons", "review"):
                self.assertEqual(spec.get(key), dev30.get(key), key)

    def test_the_guard_brain_spec_is_the_guard_lock_on_the_brain_channel(self):
        spec, guard = load_spec(GUARD_BRAIN_SPEC), load_spec(GUARD_SPEC)
        self.assertEqual(spec["campaign_id"], "openwam-gpt-review-dev30-guard-brain")
        self.assertEqual(spec["review"]["teacher"].pop("channel"), "brain")
        self.assertNotIn("channel", guard["review"]["teacher"])
        for key in set(spec) | set(guard):
            if key != "campaign_id":
                self.assertEqual(spec.get(key), guard.get(key), key)


class CandidateSpecPodTest(PodFixture):
    """The candidate specs compile on the fixture pod and freeze what the r1 locks froze."""

    def test_the_direct_lock_freezes_dev30s_direct_arm(self):
        dev30 = self.configs(self.compiled(SPEC, "dev30"), "dev30")
        direct = self.configs(self.compiled(DIRECT_SPEC, "direct"), "direct")
        self.assertEqual(sorted(direct), sorted(dev30))
        for case_id, (seeds, conditions) in direct.items():
            self.assertEqual(list(conditions), ["openwam_direct"])
            self.assertEqual(seeds, dev30[case_id][0])
            self.assertEqual(conditions["openwam_direct"], dev30[case_id][1]["openwam_direct"], case_id)

    def test_the_guard_brain_lock_freezes_the_guard_lock_but_for_the_channel(self):
        from oeh_policy.review_guard import EXAMPLE
        frozen = {}
        for source, name in ((GUARD_SPEC, "guard"), (GUARD_BRAIN_SPEC, "guard-brain")):
            lock = self.compiled(source, name)
            frozen[name] = {case["case_id"]: json.loads(Path(case["policy_configs"]["oeh_review"]["path"])
                                                        .read_text(encoding="utf-8")
                                                        .replace(str(self.tmp / name), "<out>"))
                            for case in lock["cases"]}
        self.assertEqual(sorted(frozen["guard"]), sorted(frozen["guard-brain"]))
        for case_id, config in frozen["guard-brain"].items():
            self.assertEqual(config["review"]["guard"], EXAMPLE)
            self.assertEqual(config["review"]["teacher"].pop("channel"), "brain")
            self.assertNotIn("channel", frozen["guard"][case_id]["review"]["teacher"])
            self.assertEqual(config, frozen["guard"][case_id], case_id)

    def test_a_second_lock_of_one_spec_is_an_independent_attempt_on_the_same_seeds(self):
        first, second = self.compiled(GUARD_SPEC, "r0-a"), self.compiled(GUARD_SPEC, "r0-b")
        self.assertNotEqual(first["output_root"], second["output_root"])
        frozen = []
        for lock, name in ((first, "r0-a"), (second, "r0-b")):
            frozen.append({case["case_id"]: (case["seeds"], case["condition_order"],
                                             json.loads(Path(case["policy_configs"]["oeh_review"]["path"])
                                                        .read_text(encoding="utf-8")
                                                        .replace(str(self.tmp / name), "<out>")))
                           for case in lock["cases"]})
        self.assertEqual(frozen[0], frozen[1])  # the same seeds and frozen config, the lock directory aside
        for lock in (first, second):
            self.assertFalse(any((Path(lock["output_root"]) / "attempts").glob("*")))


FORMAL_SPEC = PACKAGE / "examples/matrix/robodojo-review-panel60.yaml"
FORMAL_VARIANTS = {"brain": (False, True), "guard": (True, False), "guard-brain": (True, True)}


class FormalVariantSpecTest(unittest.TestCase):
    """The formal round's lock can hold R0 or R2 on the python or the brain channel: three variants of the formal spec,
    each the base but for review.guard (= EXAMPLE) and/or review.teacher.channel: brain."""

    def test_each_variant_is_the_formal_spec_but_for_the_guard_and_the_channel(self):
        from oeh_policy.review_guard import EXAMPLE, validate_guard
        base = load_spec(FORMAL_SPEC)
        for name, (guarded, brain) in FORMAL_VARIANTS.items():
            spec = load_spec(PACKAGE / f"examples/matrix/robodojo-review-panel60-{name}.yaml")
            if guarded:
                self.assertEqual(validate_guard(spec["review"].pop("guard")), EXAMPLE, name)
            if brain:
                self.assertEqual(spec["review"]["teacher"].pop("channel"), "brain", name)
            self.assertEqual(spec, base, name)


class FormalVariantPodTest(PodFixture):
    """The variants compile on the fixture pod and freeze the base's configs but for the guard and the channel."""

    def frozen_configs(self, source, name):
        lock = self.compiled(source, name)
        return {case["case_id"]: (case["seeds"], case["condition_order"], self.configs(lock, name)[case["case_id"]][1]
                                  ["openwam_direct"],
                                  json.loads(Path(case["policy_configs"]["oeh_review"]["path"]).read_text(
                                      encoding="utf-8").replace(str(self.tmp / name), "<out>")))
                for case in lock["cases"]}

    def test_the_variants_freeze_the_base_but_for_the_guard_and_the_channel(self):
        from oeh_policy.review_guard import EXAMPLE
        base = self.frozen_configs(FORMAL_SPEC, "formal")
        for name, (guarded, brain) in FORMAL_VARIANTS.items():
            variant = self.frozen_configs(PACKAGE / f"examples/matrix/robodojo-review-panel60-{name}.yaml",
                                          f"formal-{name}")
            self.assertEqual(sorted(variant), sorted(base))
            for case_id, (seeds, order, direct, review) in variant.items():
                self.assertEqual((seeds, order), base[case_id][:2], case_id)  # same seeds and arm order
                self.assertEqual(review["review"].pop("guard", None), EXAMPLE if guarded else None)
                self.assertEqual(review["review"]["teacher"].pop("channel", None), "brain" if brain else None)
                self.assertEqual(review, base[case_id][3], case_id)
