"""The review guard (oeh_policy.review_guard), the teacher-side v2 switches, under either schedule: the hand-back on no
progress, the after-home rule, the release check, the wrist-turn limit, the workspace bounds in the packet, the grip
and reason notes, the final-home gate, how a correction's rows are built (hold_grip, even_eef, home_lift) and the
optional whole-chunk rules.

The first part needs no kernel: the rules on hand-built packets, the configuration, the replay and the rows of
ReviewMethod. The second runs the review mode on the real kernel with the fake teacher of test_review_mode.
"""
import copy
import json
import math
import os
from pathlib import Path
import shutil

import numpy as np
import pytest

from oeh_policy import review, review_guard
from oeh_policy.contracts import validate_config, validate_review
from oeh_policy.evidence import validate_attempt
from oeh_policy.review import DEFAULT_LIMITS, PROPOSAL_COLUMNS, ReviewMethod, eef_view, validate_teacher_response
from oeh_policy.review_guard import (ACTING, DEFAULTS, EXAMPLE, REASON_NOTE, RESEND_EVERY, ReviewGuard,
                                     inspection_only, release_rows, replay, validate_guard)
from oeh_policy.runtime import ReviewState, Runtime
from oeh_policy.teacher_bridge import TeacherBridge
from oeh_policy.takeover import HANDBACK_EXECUTION, HANDBACK_INTENT

from test_review_mode import (ON_STALL, ChunkBackend, FakeTeacher, StallingBackend, assessment, empty_fields,
                              review_config, run_decisions)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
kernel = pytest.mark.skipif(not os.environ.get("OEH_TEST_KERNEL"), reason="real kernel must be built explicitly")
SATISFIED = {"execution_status": "progressing", "intent_status": "aligned"}
FAILED = {"execution_status": "failed", "intent_status": "aligned"}
LEFT, RIGHT = (0.2, 0.1, 0.9), (0.2, -0.1, 0.9)
UPRIGHT = (1.0, 0.0, 0.0, 0.0)
BOUNDS = {"left": [[-0.5, 0.5], [-0.4, 0.6], [0.715, 1.2]], "right": [[-0.5, 0.5], [-0.6, 0.4], [0.715, 1.2]]}
AT_HOME = {"left": {"distance_m": 0.01, "rotation_deg": 2.0}, "right": {"distance_m": 0.02, "rotation_deg": 1.0}}
FROM_HOME = {"left": {"distance_m": 0.188, "rotation_deg": 117.0}, "right": {"distance_m": 0.02, "rotation_deg": 1.0}}
FAR = {"left": {"distance_m": 0.42, "rotation_deg": 150.0}, "right": {"distance_m": 0.02, "rotation_deg": 1.0}}
HOLDING = [(0.55, 1.0)] * 20 + [(0.95, 1.0)] * 12  # OpenWAM carries at 0.55 and releases at row 20


def judged(subgoal, remaining, status="progressing", intent="misaligned"):
    """An assessment in the teacher's words (only what the guard reads)."""
    return {"task_progress": {"verified_completed": ["the objects are in place"], "currently_attempting": subgoal,
                              "remaining": list(remaining)},
            "current_subgoal": subgoal, "execution_status": status, "intent_status": intent}


INSPECTING = judged("Inspect the placed blocks from the head camera", ["Place the cup on the tray"])
DONE = judged("Hold the arrangement still", ["Native task success confirmation", "Return both arms home"])
WORK = judged("Place the red block on the blue one", ["Place the red block on the blue one",
                                                      "Confirm native success"])


def zturn(degrees):
    """A wxyz quaternion turning `degrees` about z."""
    half = math.radians(degrees) / 2
    return (math.cos(half), 0.0, 0.0, math.sin(half))


def packet(decision, *, previous=None, left=None, right=RIGHT, left_q=UPRIGHT, ledger=(0.0, 1.0), rows=32,
           openings=None, step=None, home=None, remaining=None):
    """A teacher packet as runtime._review_wake builds it, with only what the guard reads. By default the left arm
    is 1 cm further in x at every decision, so takeovers move it."""
    left = (LEFT[0] + 0.01 * decision, LEFT[1], LEFT[2]) if left is None else left
    openings = list(openings) if openings is not None else [ledger] * rows
    table = [[i, *left, 0.0, 0.0, 0.0, grip[0], *right, 0.0, 0.0, 0.0, grip[1]] for i, grip in enumerate(openings)]
    eef = {"left": {"position": list(left), "quaternion_wxyz": list(left_q), "gripper_command": ledger[0]},
           "right": {"position": list(right), "quaternion_wxyz": list(UPRIGHT), "gripper_command": ledger[1]}}
    made = {"request_id": f"request-{decision}", "decision": decision,
            "native_step": decision * 10 if step is None else step, "current_eef": eef,
            "home_offset": copy.deepcopy(home or AT_HOME),
            "student_proposal": {"rows": len(openings), "columns": list(PROPOSAL_COLUMNS), "table": table},
            "previous_result": previous}
    if remaining is not None:
        made["remaining_steps"] = remaining
    return made


def record(decision, mode, steps, *, source="teacher", executed=None, status="failed"):
    """The previous_result of an executed decision (oeh_policy.review.executed_record)."""
    executed = steps if executed is None else executed
    return {"decision": decision, "mode": mode, "requested_steps": steps, "executed_steps": executed,
            "source": source, "executed_gripper_closed": [{"left": True, "right": False}] * executed,
            "assessment": {"execution_status": status, "intent_status": "misaligned"} if source == "teacher" else None}


def student(steps):
    return {"mode": "student", "steps": steps}


def eef(steps=1, left=None, left_q=UPRIGHT):
    """An eef decision; with `left` (or a turn) its target, the right arm where RIGHT is."""
    decision = {"mode": "eef", "steps": steps}
    if left is not None or left_q != UPRIGHT:
        decision["target"] = {
            "left": {"position": list(left or LEFT), "quaternion_wxyz": list(left_q), "gripper_closed": False},
            "right": {"position": list(RIGHT), "quaternion_wxyz": list(UPRIGHT), "gripper_closed": False}}
    return decision


def edit(steps=2):
    return {"mode": "edit", "steps": steps}


HOME = {"mode": "home", "steps": 10}


def guard(**changes):
    return ReviewGuard({**EXAMPLE, **changes}, 32, BOUNDS)


def takeovers(g, statuses, *, start=0, mode="eef", still=False):
    """Show `g` a first packet, then one packet after each executed takeover, decided on an execution the teacher
    judged as the given status. The left arm moves 1 cm per takeover unless `still`. Returns the last status."""
    where = (lambda i: LEFT) if still else (lambda i: None)
    status = g.at_packet(packet(start, left=where(start)))
    for i, judged_as in enumerate(statuses, 1):
        status = g.at_packet(packet(start + i, left=where(start + i),
                                    previous=record(start + i - 1, mode, 1, status=judged_as)))
    return status


def rule(status, name):
    return next(item for item in status["rules"] if item.startswith(name + ":"))


# --------------------------------------------------------------------------------------------------------------
# Configuration.

def review_block(**changes):
    return {"teacher": {"model": "synthetic-teacher", "reasoning_effort": "xhigh", "api_key_file": "/root/key.env",
                        "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}}, **changes}


@pytest.mark.parametrize("change, message", [
    ({"enforce": 1}, "enforce must be a boolean"),
    ({"after_home": "yes"}, "after_home must be a boolean"),
    ({"handback_home": 0}, "handback_home must be a boolean"),
    ({"show_bounds": "show"}, "show_bounds must be a boolean"),
    ({"grip_note": 1}, "grip_note must be a boolean"),
    ({"hold_grip": None}, "hold_grip must be a boolean"),
    ({"handback_failed": 3.0}, "an integer"),
    ({"handback_still": True}, "an integer"),
    ({"handback_after": 1001}, "handback_after"),
    ({"release_check": 33}, "release_check"),
    ({"wrist_turn_deg": 361}, "wrist_turn_deg"),
    ({"final_home_steps": -1}, "final_home_steps"),
    ({"min_student_steps": 257}, "min_student_steps"),
    ({"gripper_delta": 1.5}, "gripper_delta"),
    ({"enforce": False}, "show_bounds changes what the teacher sees or what executes"),
    ({"enforce": False, **ACTING, "even_eef": True}, "even_eef changes"),
    ({"enforce": False, **ACTING, "final_home_steps": 40}, "final_home_steps changes"),
    ({"grip_note": False}, "hold_grip needs grip_note"),  # review N5: a kept grip of 0.5-0.6 reads as open
    ({**{key: value for key, value in DEFAULTS.items() if key != "gripper_delta"}, "enforce": True,
      "hold_grip": True}, "hold_grip needs grip_note"),
    ({**{key: value for key, value in DEFAULTS.items() if key != "gripper_delta"}}, "switches nothing on"),
    ({"bounds": "clip"}, "unknown review.guard settings"),
    ({"max_corrections": 5}, "unknown review.guard settings"),
])
def test_the_guard_block_is_checked(change, message):
    with pytest.raises(ValueError, match=message):
        validate_guard({**EXAMPLE, **change})


def test_left_out_switches_are_off_and_frozen_explicitly():
    with pytest.raises(ValueError, match="enforce is required"):
        validate_guard({"handback_failed": 3})
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_guard([("enforce", True)])
    only = validate_guard({"enforce": True, "handback_failed": 3})
    assert only == {**DEFAULTS, "enforce": True, "handback_failed": 3}
    assert list(only) == list(review_guard.GUARD_KEYS) and validate_guard(only) == only
    assert validate_guard(dict(EXAMPLE)) == EXAMPLE and list(EXAMPLE) == list(review_guard.GUARD_KEYS)
    shadow = validate_guard({**EXAMPLE, "enforce": False, **ACTING})  # the refusal rules alone may run in shadow
    assert shadow["enforce"] is False and shadow["handback_failed"] == 3
    assert validate_guard({"enforce": True, "hold_grip": True, "grip_note": True})["hold_grip"] is True


def test_without_a_guard_the_review_block_gains_no_key():
    # The frozen every_chunk block and the v4 block validate as before (test_frozen_review_parity pins the hash).
    assert "guard" not in validate_review(review_block())
    v4 = validate_review(review_block(schedule="on_stall", on_stall=dict(ON_STALL)))
    assert "guard" not in v4 and v4["on_stall"] == ON_STALL


def test_the_guard_is_validated_into_the_review_block_under_either_schedule():
    assert validate_review(review_block(guard=dict(EXAMPLE)))["guard"] == EXAMPLE
    both = validate_review(review_block(schedule="on_stall", on_stall=dict(ON_STALL), guard=dict(EXAMPLE)))
    assert both["guard"] == EXAMPLE and both["schedule"] == "on_stall"
    with pytest.raises(ValueError, match="review.guard"):
        validate_review(review_block(guard={"after_home": True}))
    validated = validate_review(review_block(guard=dict(EXAMPLE)))
    assert validate_review(validated) == validated  # a frozen config validates to itself


def test_the_v2_example_is_the_frozen_template_with_the_guard_on():
    base = json.loads((EXAMPLES / "openwam-review.template.json").read_text())
    v2 = json.loads((EXAMPLES / "openwam-review-v2.template.json").read_text())
    assert v2["review"].pop("guard") == EXAMPLE
    assert v2.pop("review_source").startswith(base.pop("review_source"))
    assert v2 == base


def test_the_constants_are_the_harness_ones():
    assert review_guard.FULL_EXECUTION == HANDBACK_EXECUTION and review_guard.FULL_INTENT == HANDBACK_INTENT
    assert review_guard.HOLD_MAX == review.HOLD_MAX


# --------------------------------------------------------------------------------------------------------------
# The hand-back on no progress.

def test_three_failed_judgments_in_a_row_hand_openwam_a_whole_chunk():
    g = guard()
    status = takeovers(g, ["failed", "failed", "progressing", "failed", "failed"])
    assert status["failed_run"] == 2 and not status["handback_required"]  # a judgment of progress resets the run
    assert g.check("request-5", eef(), FAILED) is None
    status = g.at_packet(packet(6, previous=record(5, "edit", 2, status="failed")))
    assert status["failed_run"] == 3 and status["handback_required"] and status["handback_why"] == ["failed"]
    for decision in (eef(), edit(), HOME, student(31)):
        rule_, reason = g.check("request-6", decision, FAILED)
        assert rule_ == "handback" and "3 decisions in a row" in reason and "steps=32" in reason
    assert g.check("request-6", student(32), FAILED) is None
    # Review ladder L3: a program rescue cell's row is not held to the handback rule (the other rules still apply)
    assert g.check("request-6", eef(), FAILED, exempt=("handback",)) is None
    summary = g.summary()
    assert summary["handbacks"] == [[60, ["failed"]]] and summary["refused"]["handback"] == 4
    assert summary["longest_stretch"] == 6 and summary["handback_packets"] == 1


def test_a_short_student_prefix_judged_failed_continues_the_run():
    g = guard()
    g.at_packet(packet(0))
    g.at_packet(packet(1, previous=record(0, "eef", 1)))
    g.at_packet(packet(2, previous=record(1, "student", 8)))  # OpenWAM's prefix, cut short
    status = g.at_packet(packet(3, previous=record(2, "eef", 1)))
    assert status["failed_run"] == 3 and status["takeovers_since_whole_chunk"] == 2 and status["handback_required"]


def test_long_stretches_the_teacher_judges_progressing_stay_its_own():
    # The teacher's wins re-route OpenWAM over long stretches it judges progressing (no plain cap by default).
    g = guard()
    status = takeovers(g, ["progressing", "failed"] * 15)
    assert status["takeovers_since_whole_chunk"] == 30 and not status["handback_required"]
    capped = guard(handback_after=24)
    status = takeovers(capped, ["progressing"] * 24)
    assert status["handback_why"] == ["count"]
    assert "24 takeovers have run" in capped.check("request-24", eef(), SATISFIED)[1]


def test_takeovers_that_leave_both_arms_where_they_are_hand_back():
    g = guard(handback_failed=0)
    status = takeovers(g, ["progressing"], still=True)
    assert status["still_run"] == 1 and not status["handback_required"]
    status = g.at_packet(packet(2, left=LEFT, previous=record(1, "eef", 1, status="progressing")))
    assert status["still_run"] == 2 and status["handback_why"] == ["still"]
    assert "2 takeovers in a row left both arms where they were" in g.check("request-2", eef(), SATISFIED)[1]
    # Motion, a turn or a gripper change is not still.
    for after in (packet(2, left=(0.206, 0.1, 0.9)), packet(2, left=LEFT, ledger=(1.0, 1.0)),
                  packet(2, left=LEFT, left_q=zturn(6))):
        g = guard(handback_failed=0)
        takeovers(g, ["progressing"], still=True)
        after["previous_result"] = record(1, "eef", 1, status="progressing")
        assert g.at_packet(after)["still_run"] == 0


def test_a_home_that_brings_an_arm_no_closer_to_its_start_pose_hands_back():
    g = guard(handback_failed=0, handback_still=0)
    g.at_packet(packet(0, home=FROM_HOME))
    status = g.at_packet(packet(1, home=FROM_HOME, previous=record(0, "home", 20, status="progressing")))
    assert status["handback_why"] == ["home"]
    rule_, reason = g.check("request-1", HOME, FAILED)
    assert rule_ == "handback" and "the left arm 0.188 m and 117.0 degrees" in reason and "no closer" in reason
    assert g.check("request-1", student(32), FAILED) is None
    assert not g.at_packet(packet(2, previous=record(1, "student", 32)))["handback_required"]  # the whole chunk
    for before, after in ((FAR, FROM_HOME), (FROM_HOME, AT_HOME)):  # closer but not there yet; there
        g = guard(handback_failed=0, handback_still=0)
        g.at_packet(packet(0, home=before))
        status = g.at_packet(packet(1, home=after, previous=record(0, "home", 20, status="failed")))
        assert not status["handback_required"]  # the teacher may home again or correct what it sees from there


def test_in_the_final_home_window_the_hand_back_lets_home_through():
    g = guard(handback_failed=0, handback_still=0)
    g.at_packet(packet(0, home=FROM_HOME, remaining=50))
    status = g.at_packet(packet(1, home=FROM_HOME, remaining=30, previous=record(0, "home", 20,
                                                                                  status="progressing")))
    assert status["handback_why"] == ["home"] and "except home in the final_home window" in rule(status, "handback")
    assert g.check("request-1", HOME, FAILED) is None  # the final return comes first
    assert g.check("request-1", eef(), FAILED)[0] == "handback" and g.check("request-1", student(8), FAILED)[0] == \
        "handback"
    g.at_packet(packet(2, home=FROM_HOME, remaining=41, previous=record(1, "eef", 1)))
    assert g.check("request-2", HOME, FAILED)[0] == "handback"  # before the window
    assert "except home" not in rule(guard(final_home_steps=0).at_packet(packet(0)), "handback")


def test_a_whole_openwam_chunk_ends_the_stretch_and_a_short_prefix_does_not():
    for previous in (record(5, "student", 32, status="failed"),  # the teacher's own whole chunk
                     record(5, "student", 32, source="harness"),  # the fallback
                     {**record(5, "student", 32, source="auto"), "decision": None}):  # OpenWAM alone (on_stall)
        g = guard()
        assert takeovers(g, ["failed"] * 5)["handback_required"]
        status = g.at_packet(packet(6, previous=previous))
        assert status["takeovers_since_whole_chunk"] == 0 and status["failed_run"] == 0
        assert not status["handback_required"] and g.check("request-6", eef(), FAILED) is None
    g = guard()
    takeovers(g, ["failed"] * 5)
    status = g.at_packet(packet(6, previous=record(5, "student", 8, status="progressing")))
    assert status["failed_run"] == 0 and status["takeovers_since_whole_chunk"] == 5  # judged progressing: run ends


def test_the_whole_chunk_is_the_proposal_s_admitted_rows():
    g = guard(handback_failed=2)
    takeovers(g, ["failed"])
    status = g.at_packet(packet(2, rows=12, previous=record(1, "eef", 1)))  # a truncated candidate
    assert status["handback_required"]
    assert g.check("request-2", student(11), FAILED)[0] == "handback"
    assert g.check("request-2", student(12), FAILED) is None
    assert g.at_packet(packet(3, previous=record(2, "student", 12)))["takeovers_since_whole_chunk"] == 0
    empty = guard(handback_failed=1)
    takeovers(empty, ["failed"])
    assert not empty.at_packet(packet(2, rows=0, previous=record(1, "eef", 1)))["handback_required"]  # nothing to hand


def test_a_packet_that_repeats_its_previous_result_counts_nothing_twice():
    g = guard()
    takeovers(g, ["failed"] * 2)
    status = g.at_packet(packet(3, previous=record(1, "eef", 1)))  # after an abandoned packet
    assert status["takeovers_since_whole_chunk"] == 2 and status["failed_run"] == 2


# --------------------------------------------------------------------------------------------------------------
# after_home.

def test_inspection_only_reads_the_teacher_s_own_words():
    assert inspection_only(INSPECTING) and inspection_only(DONE)
    assert inspection_only(judged("Hold the final pose", []))
    assert inspection_only(judged("Wait", ["Resolve any discrepancy preventing native success",
                                           "Arms remain near their start poses"]))
    assert not inspection_only(WORK) and not inspection_only({**judged("Regrasp the cup", []), "task_progress": None})
    assert not inspection_only(None) and not inspection_only({"current_subgoal": "Grasp the cup"})


def test_after_its_home_the_teacher_cannot_spend_the_episode_inspecting():
    g = guard(handback_failed=0, handback_still=0, handback_home=False)
    assert g.at_packet(packet(0))["after_home"] is False
    assert g.check("request-0", eef(), INSPECTING) is None  # before any home: the teacher's call
    assert g.at_packet(packet(1, previous=record(0, "home", 20, status="progressing")))["after_home"] is True
    for decision in (eef(), edit(), student(8)):
        rule_, reason = g.check("request-1", decision, INSPECTING)
        assert rule_ == "after_home" and "steps=32" in reason
    assert g.check("request-1", eef(), DONE)[0] == "after_home"
    assert g.check("request-1", eef(), WORK) is None  # concrete remaining work
    assert g.check("request-1", student(8), WORK) is None
    assert g.check("request-1", student(32), INSPECTING) is None
    assert g.check("request-1", HOME, DONE) is None
    g.at_packet(packet(2, previous=record(1, "student", 32)))  # it lasts for the rest of the episode
    assert g.check("request-2", eef(), DONE)[0] == "after_home"
    summary = g.summary()
    assert summary["refused"]["after_home"] == 5 and summary["after_home_packets"] == 2


# The teacher's own words (review B2): a subgoal that names work is no inspection, whatever the remaining list says.
FINAL_PLACEMENTS = [
    judged("Place the final tower piece.", ["Verify the completed tower remains stable after release.",
                                            "Return both arms near their starting poses with grippers open."]),
    judged("Place the green piece on the rectangular top support.", [
        "Verify the green piece remains stable on the support.", "Return both arms near their starting poses."]),
    judged("Re-seat the green block so it no longer overhangs", []),
    judged("Check and center the green block on the wooden piece", ["Confirm native success"])]
# build_tower's precision fixes (R1 l1 s764, R1 l2 s790), as recorded and with completion items only.
PRECISION_FIXES = [
    judged("Align above the green block.", ["Center the green block on the small wooden piece.",
                                            "Release and return both arms home.", "Obtain native success."]),
    judged("Align above the green block.", ["Obtain native success."]),
    judged("Translate the elevated green block toward the support center.", [
        "Lower and release the centered green block.", "Withdraw and return home.",
        "Obtain native success confirmation."]),
    judged("Translate the elevated green block toward the support center.", ["Obtain native success confirmation."])]
CORRECTIONS_NAMED = ["Reach a raised pregrasp above the green block.",
                     "Orient the right gripper above the green piece.", "Descend to the green-block grasp.",
                     "Center the open right gripper over the green piece.", "Shift the red block 2 cm left",
                     "Nudge the cup upright", "Adjust the grasp on the handle", "Straighten the stack",
                     "Reposition the bottle on the shelf", "Re-align the lid", "Slide the plate in"]
# A motion of the arms alone names no work (review R2-2): approaches, and REVIEW-r2's returns after a home.
APPROACHES = ["Approach the green piece from above.", "Elevated right-arm approach.",
              "Lower the open right fingers around the green piece.", "Close around the green piece."]
RETURNS = [judged("Lower the left arm toward its start pose.", ["Return the left arm near its starting pose.",
                                                                "Confirm native success"]),
           judged("Reach the left-arm home pose.", ["Confirm native success"]),
           judged("Translate the right arm back toward home.", ["Confirm native success"]),
           judged("Lower the left wrist closer to the tower top.", ["Confirm native success"])]


def test_a_subgoal_that_names_work_is_no_inspection():
    for words in FINAL_PLACEMENTS + PRECISION_FIXES:
        assert not inspection_only(words), words["current_subgoal"]
    for subgoal in CORRECTIONS_NAMED:
        assert not inspection_only(judged(subgoal, [])), subgoal
        assert not inspection_only(judged(subgoal, ["Confirm native success"])), subgoal
    # A motion of the arms alone only inspects when nothing but completion items remain (review R2-2).
    for subgoal in APPROACHES + [words["current_subgoal"] for words in RETURNS]:
        assert inspection_only(judged(subgoal, [])), subgoal
        assert inspection_only(judged(subgoal, ["Confirm native success"])), subgoal
        assert not inspection_only(judged(subgoal, ["Place the cup on the tray"])), subgoal
    assert all(inspection_only(words) for words in RETURNS)
    # The export's inspection loops.
    assert inspection_only(judged("Approach the tower inspection pose.", [
        "Resolve any visible placement discrepancy.",
        "Return the left arm home and obtain native success confirmation."]))
    assert inspection_only(judged("Raise the empty left wrist safely for an inspection approach.", []))
    assert inspection_only(judged("Complete the recovered return motion.",
                                  ["Reach the required left-arm home tolerance."]))
    # A state is no work: centered, aligned, seated or grasped describes the result an inspection checks, and the
    # noun "adjustment" names no work either (review R2-3; pack random l2 s1079).
    assert inspection_only(judged("Verify the green block is centered and seated on the support",
                                  ["Confirm native success"]))
    assert inspection_only(judged("Confirm the blocks are aligned and the tower stands", []))
    assert inspection_only(judged("Verify the block is grasped", ["Confirm native success"]))
    assert inspection_only(judged("Inspect alignment after the student's closed-gripper adjustment.", []))
    assert inspection_only(judged("Hold still while the result settles", ["Native task success confirmation"]))


def test_after_its_home_a_correction_that_names_its_work_stays_allowed():
    g = guard(handback_failed=0, handback_still=0, handback_home=False)
    g.at_packet(packet(0))
    g.at_packet(packet(1, previous=record(0, "home", 20, status="progressing")))
    for words in FINAL_PLACEMENTS + PRECISION_FIXES:
        for decision in (eef(), edit(), student(8)):
            assert g.check("request-1", decision, words) is None, words["current_subgoal"]
    rule_, reason = g.check("request-1", eef(), judged("Check that the tower stands", ["Confirm native success"]))
    assert rule_ == "after_home" and "name that work in your current_subgoal" in reason
    assert "name that work in your current_subgoal" in rule(guard().at_packet(packet(0)), "after_home")


def test_after_its_home_a_return_an_approach_or_a_state_is_no_correction():
    # review R2-2 and R2-3: with nothing but completion items remaining, these only inspect, and are refused.
    g = guard(handback_failed=0, handback_still=0, handback_home=False)
    g.at_packet(packet(0))
    g.at_packet(packet(1, previous=record(0, "home", 20, status="progressing")))
    for words in RETURNS + [judged("Verify the block is grasped", ["Confirm native success"])]:
        for decision in (eef(), edit(), student(8)):
            rule_, reason = g.check("request-1", decision, words)
            assert rule_ == "after_home" and "steps=32" in reason, words["current_subgoal"]
        assert g.check("request-1", student(32), words) is None
    assert "a return or an approach of the arms alone names none" in reason


def test_after_home_binds_only_while_the_proposal_has_rows():
    # An arm pushed outside the bounds empties the proposal (review N2): student and edit are unavailable, and an eef
    # is the way back.
    g = guard(handback_failed=0, handback_still=0, handback_home=False)
    g.at_packet(packet(0))
    status = g.at_packet(packet(1, rows=0, previous=record(0, "home", 20, status="progressing")))
    assert status["after_home"] is False
    for decision in (eef(), eef(3, left=(0.2, 0.1, 0.8)), HOME):
        for words in (DONE, INSPECTING, FAILED):
            assert g.check("request-1", decision, words) is None  # nothing refused, so no "steps=0" either
    status = g.at_packet(packet(2, previous=record(1, "eef", 3, status="failed")))
    assert status["after_home"] is True  # the proposal has rows again
    rule_, reason = g.check("request-2", eef(), DONE)
    assert rule_ == "after_home" and "steps=32" in reason
    assert g.summary()["after_home_packets"] == 1


# --------------------------------------------------------------------------------------------------------------
# The release check and the wrist-turn limit.

def test_release_check_stops_a_student_before_openwam_lets_go():
    g = guard()
    status = g.at_packet(packet(0, ledger=(0.53, 1.0), openings=HOLDING))
    assert status["release_rows"] == {"left": 20, "right": None} and status["release_check_steps"] == 20
    rule_, reason = g.check("request-0", student(32), SATISFIED)
    assert rule_ == "release_check" and "row 20" in reason and "steps=20" in reason
    assert g.check("request-0", student(20), SATISFIED) is None and g.check("request-0", eef(), FAILED) is None
    # The next packet is the look: the release is the teacher's to approve, not limited again.
    status = g.at_packet(packet(1, ledger=(0.55, 1.0), openings=HOLDING[15:],
                                previous=record(0, "student", 20, status="progressing")))
    assert status["release_looked"] and status["release_check_steps"] is None
    assert g.check("request-1", student(17), SATISFIED) is None
    # After a release it ran through, the next release is checked again.
    status = g.at_packet(packet(2, ledger=(0.55, 1.0), openings=HOLDING, previous=record(1, "student", 17)))
    assert not status["release_looked"] and status["release_check_steps"] == 20
    assert g.summary()["refused"]["release_check"] == 1 and g.summary()["release_packets"] == 2


def test_release_check_leaves_grips_imminent_releases_and_required_whole_chunks_alone():
    g = guard()
    jitter = [(0.45, 1.0), (0.62, 1.0)] * 16  # a grip that hovers around 0.5 is no release
    assert g.at_packet(packet(0, ledger=(0.5, 1.0), openings=jitter))["release_rows"]["left"] is None
    status = g.at_packet(packet(1, ledger=(0.55, 1.0), openings=HOLDING[19:], previous=record(0, "student", 32)))
    assert status["release_rows"]["left"] == 1 and status["release_check_steps"] is None  # one row ahead: looked
    closing = [(1.0, 1.0)] * 4 + [(0.3, 1.0)] * 4 + [(1.0, 1.0)] * 24  # open, grasp, open again
    status = g.at_packet(packet(2, ledger=(1.0, 1.0), openings=closing, previous=record(1, "student", 32)))
    assert status["release_rows"]["left"] == 8 and status["release_check_steps"] == 8
    required = guard(handback_failed=1)
    takeovers(required, ["failed"])
    required.at_packet(packet(2, ledger=(0.53, 1.0), openings=HOLDING, previous=record(1, "eef", 1)))
    assert required.check("request-2", student(32), FAILED) is None  # the hand-back's whole chunk runs through


def test_a_rise_within_the_carry_band_is_no_release():
    # review B3: OpenWAM closes low and carries higher, within 0.6; a release opens above 0.6.
    carry = [(0.3, 1.0)] * 4 + [(0.56, 1.0)] * 28
    g = guard()
    status = g.at_packet(packet(0, ledger=(0.3, 1.0), openings=carry))
    assert status["release_rows"]["left"] is None and status["release_check_steps"] is None
    assert status["gripper"]["left"]["release_row"] is None and g.check("request-0", student(32), SATISFIED) is None

    def releases(pairs, ledger):
        return release_rows([{"left": a, "right": b} for a, b in pairs], {"left": ledger[0], "right": ledger[1]}, .25)

    # After the teacher closed fully (the ledger 0.0), OpenWAM's own grip is no release either.
    for decision, openings in enumerate(([(0.5, 1.0)] * 32, [(0.1, 1.0)] * 3 + [(0.45, 1.0)] * 29), 1):
        assert releases(openings, (0.0, 1.0)) == {"left": None, "right": None}
        status = g.at_packet(packet(decision, ledger=(0.0, 1.0), openings=openings,
                                    previous=record(decision - 1, "student", 32)))
        assert status["gripper"]["left"]["release_row"] is None and status["release_check_steps"] is None
        assert g.check(f"request-{decision}", student(32), SATISFIED) is None  # the whole carry chunk runs
    # Opening out of the band is a release, from any low.
    assert releases([(0.3, 1.0)] * 4 + [(0.62, 1.0)], (0.3, 1.0))["left"] == 4
    assert releases([(0.1, 1.0)] * 3 + [(0.95, 1.0)], (0.0, 1.0))["left"] == 3
    assert releases([(0.5, 1.0), (0.7, 1.0)], (0.5, 1.0))["left"] is None  # by less than gripper_delta
    assert releases([(0.5, 0.3), (0.5, 0.9)], (0.5, 0.3)) == {"left": None, "right": 1}



def test_wrist_turn_past_the_limit_already_lets_a_hold_or_a_turn_back_through():
    # sort_nesting_dolls: cuRobo's IK switched branch and the measured wrist jumped to 146 degrees (limit 120): before, every
    # target was refused, the hold included, until OpenWAM ran a whole chunk
    g = guard()
    g.at_packet(packet(0))
    g.at_packet(packet(1, left_q=zturn(146), previous=record(0, "eef", 5)))
    assert g.check("request-1", eef(5, left_q=zturn(146)), FAILED) is None  # hold where it is
    assert g.check("request-1", eef(5, left_q=zturn(20)), FAILED) is None  # back toward the reference
    assert g.check("request-1", eef(5, left_q=zturn(160)), FAILED)[0] == "wrist_turn"  # further still
    assert g.check("request-1", eef(5, left_q=zturn(130)), FAILED) is None  # past the limit, but less than now

def test_wrist_turn_limits_the_turn_since_the_takeovers_began():
    g = guard()
    g.at_packet(packet(0))
    rule_, reason = g.check("request-0", eef(5, left_q=zturn(130)), FAILED)
    assert rule_ == "wrist_turn" and "left wrist 130 degrees" in reason and "limit 120" in reason
    assert g.check("request-0", eef(5, left_q=zturn(100)), FAILED) is None
    status = g.at_packet(packet(1, left_q=zturn(100), previous=record(0, "eef", 5)))
    assert status["wrist_turned_deg"] == {"left": 100.0, "right": 0.0}
    assert g.check("request-1", eef(5, left_q=zturn(130)), FAILED)[0] == "wrist_turn"  # 130 from where it began
    assert g.check("request-1", eef(5, left_q=zturn(130)), FAILED, exempt=("handback", "wrist_turn")) is None
    assert g.check("request-1", eef(5, left_q=zturn(115)), FAILED) is None
    # A whole OpenWAM chunk starts a new stretch: the turn is counted from there.
    status = g.at_packet(packet(2, left_q=zturn(100), previous=record(1, "student", 32)))
    assert status["wrist_turned_deg"]["left"] == 0.0 and g.check("request-2", eef(5, left_q=zturn(130)), FAILED) is None


# --------------------------------------------------------------------------------------------------------------
# What the packet shows: bounds, the grip note, the reason note.

def test_the_packet_shows_the_workspace_bounds_and_the_margin():
    g = guard()
    status = g.at_packet(packet(0, left=(0.2, 0.1, 0.73)))
    left = status["workspace"]["left"]
    assert left["bounds_xyz"] == BOUNDS["left"] and left["margin_m"] == pytest.approx(0.015) and left["outside"] == []
    assert "z floor" in rule(status, "bounds") and "is refused" in rule(status, "bounds")
    status = g.at_packet(packet(1, left=(0.2, 0.1, 0.70), previous=record(0, "eef", 1, status="progressing")))
    assert status["workspace"]["left"]["margin_m"] == pytest.approx(-0.015)
    assert status["workspace"]["left"]["outside"] == ["z 0.700 below 0.715"]


def test_an_eef_target_outside_the_bounds_is_refused_before_admission():
    g = guard()
    g.at_packet(packet(0))
    rule_, reason = g.check("request-0", eef(3, left=(0.2, 0.1, 0.70)), FAILED)
    assert rule_ == "bounds" and "target.left" in reason and "z 0.700 is below 0.715" in reason
    assert g.check("request-0", eef(3, left=(0.2, 0.1, 0.715)), FAILED) is None  # on the floor is inside
    assert g.check("request-0", eef(3, left=(0.2, 0.1, 0.8)), FAILED) is None
    shown_only = guard(show_bounds=False)
    shown_only.at_packet(packet(0))
    assert shown_only.check("request-0", eef(3, left=(0.2, 0.1, 0.70)), FAILED) is None  # admission's, as before
    assert g.summary()["refused"]["bounds"] == 1


def test_the_grip_note_shows_where_openwam_releases():
    g = guard()
    status = g.at_packet(packet(0, ledger=(0.53, 1.0), openings=HOLDING))
    grip = status["gripper"]
    assert grip["left"] == {"last_command": 0.53, "proposal_opening_range": [0.55, 0.95], "release_row": 20}
    assert grip["right"] == {"last_command": 1.0, "proposal_opening_range": [1.0, 1.0], "release_row": None}
    assert "0.3-0.6" in rule(status, "grip_note") and "no release" in rule(status, "grip_note")
    assert "gripper" not in guard(grip_note=False, hold_grip=False).at_packet(packet(0))


def test_the_reason_note_names_the_supported_takeover_reasons():
    status = guard().at_packet(packet(0))
    assert rule(status, "reason_note") == REASON_NOTE
    assert "observed failure" in REASON_NOTE and "is no reason" in REASON_NOTE and "from above" in REASON_NOTE
    assert not [item for item in guard(reason_note=False).at_packet(packet(0))["rules"]
                if item.startswith("reason_note:")]


# --------------------------------------------------------------------------------------------------------------
# How a correction's rows are built (ReviewMethod), and the final-home gate.

STATE = {"left_ee_pose": np.array([.2, .1, .5, 1, 0, 0, 0], np.float32),
         "right_ee_pose": np.array([.2, -.1, .5, 1, 0, 0, 0], np.float32),
         "left_ee_joint_state": np.array([1.], np.float32), "right_ee_joint_state": np.array([1.], np.float32)}


def methods(config, tmp_path, *switches, seed=STATE, bounds=None):
    """ReviewMethod without the guard block and with each switch on: {name: method} ("absent" for none)."""
    base = review_config(config, tmp_path, "http://127.0.0.1:9/v1")
    if bounds is not None:
        base["action_limits"]["left_xyz_bounds"] = bounds
    made = {}
    for name in ("absent",) + switches:
        cfg = copy.deepcopy(base)
        if name != "absent":  # hold_grip needs grip_note (validate_guard)
            cfg["review"]["guard"] = {"enforce": True, name: True,
                                      **({"grip_note": True} if name == "hold_grip" else {})}
        made[name] = ReviewMethod(validate_config(cfg))
        made[name].seed({k: np.asarray(v).copy() for k, v in seed.items()})
    return made


def eef_to(state, left=None, closed=(False, False), steps=3):
    target = {arm: {"position": [float(v) for v in state[arm + "_ee_pose"][:3]], "quaternion_wxyz": [1, 0, 0, 0],
                    "gripper_closed": closed[i]} for i, arm in enumerate(("left", "right"))}
    if left is not None:
        target["left"]["position"] = list(left)
    return {"observation_id": "o", "candidate_id": "c", "mode": "eef", "steps": steps, "reason": "r",
            "target": target}


def test_without_the_switches_the_rows_are_the_frozen_method_s(config, tmp_path):
    made = methods(config, tmp_path)["absent"]
    assert not (made.hold_grip or made.even_eef or made.home_lift)
    with pytest.raises(ValueError, match="outside frozen workspace bounds"):  # admission refuses it, as before
        made.rows(eef_to(STATE, left=[.2, .1, 1.01]), None, {**STATE, "left_ee_pose": np.array(
            [.2, .1, .99, 1, 0, 0, 0], np.float32)})


def test_hold_grip_keeps_openwam_s_grip_instead_of_closing_fully(config, tmp_path):
    held = {**STATE, "left_ee_joint_state": np.array([.55], np.float32)}  # OpenWAM carries at 0.55
    made = methods(config, tmp_path, "hold_grip", seed=held)
    keep = eef_to(held, closed=(True, False))
    assert [float(r["left_ee_joint_state"][0]) for r in made["absent"].rows(keep, None, held)] == [0.0] * 3
    assert [float(r["left_ee_joint_state"][0]) for r in made["hold_grip"].rows(keep, None, held)] == pytest.approx(
        [.55] * 3)
    candidate = []
    for opening in (.52, .9):  # OpenWAM's own rows: a grip, then an opening the teacher overrides
        row = {k: np.asarray(v).copy() for k, v in held.items()}
        row["left_ee_joint_state"] = np.array([opening], np.float32)
        candidate.append(row)
    closed = {"observation_id": "o", "candidate_id": "c", "mode": "edit", "steps": 2, "reason": "keep it held",
              "edit": {arm: {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0],
                             "gripper": "closed" if arm == "left" else "keep"} for arm in ("left", "right")}}
    assert [float(r["left_ee_joint_state"][0]) for r in made["absent"].rows(closed, candidate, held)] == [0.0, 0.0]
    assert [float(r["left_ee_joint_state"][0]) for r in made["hold_grip"].rows(closed, candidate, held)] == \
        pytest.approx([.52, .55])
    # From an open gripper, "closed" still closes fully.
    (tmp_path / "open").mkdir()
    made = methods(config, tmp_path / "open", "hold_grip")
    assert [float(r["left_ee_joint_state"][0]) for r in made["hold_grip"].rows(keep, None, STATE)] == [0.0] * 3


def test_hold_grip_reads_the_grip_from_the_last_command_and_never_loosens_it(config, tmp_path):
    """review B1: a 5-row edit with the left gripper "closed": whether the arm grips is its last command (the
    ledger), never OpenWAM's rows; a grip may tighten with OpenWAM's row but never opens."""
    def closed_rows(ledger, own):
        seed = {**STATE, "left_ee_joint_state": np.array([ledger], np.float32)}
        directory = tmp_path / f"ledger-{ledger}-{own[0]}"
        directory.mkdir()
        made = methods(config, directory, "hold_grip", seed=seed)
        candidate = []
        for opening in own:
            row = {k: np.asarray(v).copy() for k, v in seed.items()}
            row["left_ee_joint_state"] = np.array([opening], np.float32)
            candidate.append(row)
        closed = {"observation_id": "o", "candidate_id": "c", "mode": "edit", "steps": len(own), "reason": "hold it",
                  "edit": {arm: {"delta_position": [0, 0, 0], "delta_rotation_vector": [0, 0, 0],
                                 "gripper": "closed" if arm == "left" else "keep"} for arm in ("left", "right")}}
        return {name: [float(r["left_ee_joint_state"][0]) for r in method.rows(closed, candidate, seed)]
                for name, method in made.items()}

    cases = [(0.3, (0.3, 0.45, 0.58, 0.8, 1.0), [0.3] * 5),  # A: holding while OpenWAM starts to release
             (1.0, (1.0, 0.8, 0.5, 0.35, 0.3), [0.0] * 5),  # B: open while OpenWAM closes
             (1.0, (0.55,) * 5, [0.0] * 5),  # C: open while OpenWAM's rows sit at its grip
             (0.6, (0.7, 0.4, 0.6), [0.6, 0.4, 0.6]),  # the band's top is a grip: kept, tightened, never opened
             (0.61, (0.5, 0.5), [0.0, 0.0])]  # just above it is open: "closed" closes fully
    for ledger, own, kept in cases:
        rows = closed_rows(ledger, own)
        assert rows["absent"] == [0.0] * len(own)  # the frozen method
        assert rows["hold_grip"] == pytest.approx(kept, abs=1e-6), (ledger, own)


def test_even_eef_spreads_the_motion_over_the_rows(config, tmp_path):
    high = {**STATE, "left_ee_pose": np.array([.2, .1, .9, 1, 0, 0, 0], np.float32)}
    made = methods(config, tmp_path, "even_eef", seed=high)
    reach = eef_to(high, left=[.25, .1, .9], steps=5)  # 5 cm in 5 rows

    def steps_cm(rows):
        xs = [.2] + [float(r["left_ee_pose"][0]) for r in rows]
        return [round((b - a) * 100, 3) for a, b in zip(xs, xs[1:])]

    assert steps_cm(made["absent"].rows(reach, None, high)) == pytest.approx([2, 2, 1, 0, 0], abs=1e-3)
    assert steps_cm(made["even_eef"].rows(reach, None, high)) == pytest.approx([1, 1, 1, 1, 1], abs=1e-3)
    one = eef_to(high, left=[.25, .1, .9], steps=1)  # one row: at most the 2 cm row limit, as before
    assert steps_cm(made["even_eef"].rows(one, None, high)) == pytest.approx([2], abs=1e-3)
    turn = eef_to(high, steps=5)
    turn["target"]["left"]["quaternion_wxyz"] = list(zturn(20))
    angles = [2 * np.degrees(np.arccos(min(1.0, abs(float(r["left_ee_pose"][3]))))) for r in
              made["even_eef"].rows(turn, None, high)]
    assert np.diff([0] + angles) == pytest.approx([4] * 5, abs=0.05)


def test_home_lift_rises_before_it_moves_across(config, tmp_path):
    start = {**STATE, "left_ee_pose": np.array([.2, .1, .9, 1, 0, 0, 0], np.float32)}
    low = {**STATE, "left_ee_pose": np.array([.3, .1, .82, 1, 0, 0, 0], np.float32)}  # 8 cm below, 10 cm across
    made = methods(config, tmp_path, "home_lift", seed=start)
    home = {"observation_id": "o", "candidate_id": "c", "mode": "home", "steps": 12, "reason": "home"}
    straight = made["absent"].rows(home, None, low)
    lifted = made["home_lift"].rows(home, None, low)
    assert float(straight[0]["left_ee_pose"][0]) < .3  # the straight path moves across at once
    path = [(round(float(r["left_ee_pose"][0]), 4), round(float(r["left_ee_pose"][2]), 4)) for r in lifted]
    assert path[:4] == [(.3, .84), (.3, .86), (.3, .88), (.3, .9)]  # straight up to the start height first
    assert path[-1] == (.2, .9)
    np.testing.assert_allclose(lifted[0]["right_ee_pose"], low["right_ee_pose"], atol=1e-6)  # already at its height


def test_even_eef_and_home_lift_start_where_the_rows_start(config, tmp_path):
    # An arm OpenWAM pushed under the z floor: its correction rows start from its clip into the bounds (start_clipped).
    floor = [[-1, 1], [-1, 1], [.715, 1.2]]
    start = {**STATE, "left_ee_pose": np.array([.2, .1, .9, 1, 0, 0, 0], np.float32)}
    below = {**STATE, "left_ee_pose": np.array([.2, .1, .70, 1, 0, 0, 0], np.float32)}
    made = methods(config, tmp_path, "even_eef", "home_lift", seed=start, bounds=floor)
    up = eef_to(below, left=[.2, .1, .735], steps=5)
    assert [float(r["left_ee_pose"][2]) for r in made["even_eef"].rows(up, None, below)] == pytest.approx(
        [.719, .723, .727, .731, .735], abs=1e-4)
    assert made["even_eef"].clip["arms"]["left"]["held"][2] == pytest.approx(.715)
    home = {"observation_id": "o", "candidate_id": "c", "mode": "home", "steps": 12, "reason": "home"}
    lifted = made["home_lift"].rows(home, None, below)
    assert [float(r["left_ee_pose"][2]) for r in lifted[:3]] == pytest.approx([.735, .755, .775], abs=1e-4)
    assert all(float(r["left_ee_pose"][0]) == pytest.approx(.2) for r in lifted)


def test_final_home_passes_the_gate_only_in_the_last_steps(config, tmp_path):
    made = methods(config, tmp_path)
    packet_ = {"request_id": "r", "decision": 5, "native_step": 1060, "max_episode_steps": 1100,
               "remaining_steps": 40, "student_proposal": {"rows": 4}, "current_eef": eef_view(STATE, {
                   "left": 1.0, "right": 1.0})}
    answer_ = {"request_id": "r", "mode": "home", "steps": 10, "reason": "return the arms",
               **empty_fields(packet_), "assessment": assessment("progressing")}
    limits = made["absent"].limits
    with pytest.raises(ValueError, match="requires execution_status=failed"):
        validate_teacher_response(answer_, packet_, limits)
    assert validate_teacher_response(answer_, packet_, limits, final_home_steps=40)["trigger"] == "final_return"
    with pytest.raises(ValueError, match="requires execution_status=failed"):
        validate_teacher_response(answer_, {**packet_, "remaining_steps": 41}, limits, final_home_steps=40)
    with pytest.raises(ValueError, match="requires execution_status=failed"):  # only home
        validate_teacher_response({**answer_, "mode": "eef", "steps": 1}, packet_, limits, final_home_steps=40)
    failed = {**answer_, "assessment": assessment("failed")}
    assert validate_teacher_response(failed, packet_, limits, final_home_steps=40)["trigger"] == "execution_failed"


def test_on_the_brain_channel_the_bridge_applies_the_guard(tmp_path):
    """review.teacher.channel brain: the lane asks TeacherBridge to validate, and the guard refuses there as in
    TeacherBrain._decide (the lane hands a refusal back to the model like an invalid answer)."""
    events = []

    class Fake:
        pass

    runtime = Fake()
    runtime.cfg = {"review": {"teacher": {"model": "synthetic-teacher", "api": "codex_app_server"}}}
    runtime.output, runtime.review = tmp_path, ReviewState()
    runtime.emit = lambda kind, payload: events.append((kind, payload))
    runtime.method, runtime.gate = Fake(), Fake()
    runtime.method.limits, runtime.gate.step = dict(DEFAULT_LIMITS), 10
    runtime.guard = guard(handback_failed=1)
    runtime.final_home_steps = runtime.guard.cfg["final_home_steps"]
    runtime.review_guard_refusal = Runtime.review_guard_refusal.__get__(runtime)
    bridge = TeacherBridge(runtime)

    def shown(decision, **changes):
        made = {**packet(decision, **changes), "observation_id": f"o-{decision}", "candidate_id": f"c-{decision}"}
        bridge.packets = {made["request_id"]: made}
        return made

    def answer_(made, mode, steps, judged_as):
        return json.dumps({"request_id": made["request_id"], "mode": mode, "steps": steps, "reason": "scripted",
                           **empty_fields(made), "assessment": assessment(judged_as)})

    takeovers(runtime.guard, ["failed"])  # the guard has seen packet 1: the hand-back is required
    first = shown(1, previous=record(0, "eef", 1))
    refused = bridge._validate("request-1", answer_(first, "eef", 1, "failed"))
    assert refused["valid"] is False and refused["error_type"] == "review_guard"
    assert refused["error"].startswith("review guard (handback)") and not runtime.review.waiting
    assert [kind for kind, _ in events] == ["review_guard"]  # not teacher_invalid
    assert bridge._validate("request-1", answer_(first, "student", 32, "failed"))["valid"] is True
    assert runtime.review.waiting == {"request-1"}
    # In the last final_home_steps a home needs no failed or misaligned assessment, on this channel too.
    last = shown(2, previous=record(1, "student", 32), remaining=30)
    runtime.guard.at_packet(last)
    assert bridge._validate("request-2", answer_(last, "home", 10, "progressing"))["valid"] is True
    assert bridge.decisions["request-2"][1] == "final_return"
    runtime.guard, runtime.final_home_steps = None, 0  # without the guard: as before
    invalid = bridge._validate("request-2", answer_(last, "home", 10, "progressing"))
    assert invalid == {"valid": False, "error": invalid["error"]} and "requires execution_status=failed" in \
        invalid["error"] and events[-1][0] == "teacher_invalid"


# --------------------------------------------------------------------------------------------------------------
# full_chunk and min_student_steps (off in the v2 template).

def test_full_chunk_a_satisfied_teacher_accepts_the_whole_proposal():
    g = guard(full_chunk=True)
    g.at_packet(packet(0))
    status = g.at_packet(packet(1, previous=record(0, "student", 32, status="progressing")))
    assert status["full_chunk_steps"] == 32 and status["gripper_change_row"] is None
    rule_, reason = g.check("request-1", student(12), SATISFIED)
    assert rule_ == "full_chunk" and "steps=32" in reason
    assert g.check("request-1", student(12), {"execution_status": "recovered", "intent_status": "aligned"})
    assert g.check("request-1", student(32), SATISFIED) is None
    assert g.check("request-1", student(12), FAILED) is None  # not satisfied: a shorter prefix is the teacher's call
    assert g.check("request-1", student(12), {"execution_status": "progressing", "intent_status": "uncertain"}) is None
    assert g.summary()["refused"]["full_chunk"] == 2


def test_a_proposal_that_opens_or_closes_a_gripper_allows_a_shorter_prefix():
    # OpenWAM closes from 0.55 to 0.29 at row 10 (escalation.py: its closes land at 0.29-0.54).
    closing = [(0.55, 1.0)] * 10 + [(0.29, 1.0)] * 22
    g = guard(full_chunk=True)
    assert g.at_packet(packet(0, ledger=(0.55, 1.0), openings=closing))["gripper_change_row"] == 10
    assert g.check("request-0", student(11), SATISFIED) is None
    jitter = [(0.45, 1.0), (0.65, 1.0)] * 16  # command jitter around the ledger is not a gripper change
    status = g.at_packet(packet(1, ledger=(0.55, 1.0), openings=jitter, previous=record(0, "student", 11)))
    assert status["gripper_change_row"] is None and g.check("request-1", student(11), SATISFIED)[0] == "full_chunk"


def test_full_chunk_yields_to_a_release_check_stop():
    # review N1: the release (out of the grip band) is no gripper change from the ledger's 0.5, but release_check
    # stops there, and full_chunk lets that stop through.
    g = guard(full_chunk=True)
    status = g.at_packet(packet(0, ledger=(0.5, 1.0), openings=[(0.3, 1.0)] * 3 + [(0.62, 1.0)] * 29))
    assert status["gripper_change_row"] is None and status["release_check_steps"] == 3
    assert g.check("request-0", student(32), SATISFIED)[0] == "release_check"
    assert g.check("request-0", student(3), SATISFIED) is None
    rule_, reason = g.check("request-0", student(2), SATISFIED)
    assert rule_ == "full_chunk" and "steps=3" in reason and "release" in reason


def test_min_student_steps_is_a_floor_that_ends_at_a_gripper_change():
    g = guard(min_student_steps=16)
    assert g.at_packet(packet(0))["min_student_steps"] == 16
    rule_, reason = g.check("request-0", student(8), FAILED)
    assert rule_ == "min_student_steps" and "steps=16" in reason
    assert g.check("request-0", student(16), FAILED) is None and g.check("request-0", eef(), FAILED) is None
    closing = [(0.55, 1.0)] * 4 + [(0.29, 1.0)] * 28
    status = g.at_packet(packet(1, ledger=(0.55, 1.0), openings=closing, previous=record(0, "student", 16)))
    assert status["min_student_steps"] == 5 and status["gripper_change_row"] == 4
    assert g.check("request-1", student(5), FAILED) is None
    rule_, reason = g.check("request-1", student(4), FAILED)
    assert rule_ == "min_student_steps" and "gripper change at row 4" in reason
    # A release_check stop lowers the floor: the two rules never ask for opposite prefixes.
    both = guard(min_student_steps=24)
    status = both.at_packet(packet(0, ledger=(0.55, 1.0), openings=HOLDING))
    assert status["release_check_steps"] == 20 and status["min_student_steps"] == 20
    assert both.check("request-0", student(20), FAILED) is None
    assert both.check("request-0", student(19), FAILED)[0] == "min_student_steps"
    assert both.check("request-0", student(21), FAILED)[0] == "release_check"


# --------------------------------------------------------------------------------------------------------------
# What the status shows; stale packets; shadow mode.

def test_the_status_names_only_the_switches_that_are_on():
    only = ReviewGuard({"enforce": True, "handback_failed": 3}, 32, BOUNDS).at_packet(packet(0))
    assert set(only) == {"takeovers_since_whole_chunk", "failed_run", "still_run", "handback_required",
                         "handback_why", "rules"}
    assert [item.split(":")[0] for item in only["rules"]] == ["handback"]
    every = guard(full_chunk=True, min_student_steps=16, handback_after=24).at_packet(packet(0))
    assert json.loads(json.dumps(every)) == every
    assert [item.split(":")[0] for item in every["rules"]] == [
        "handback", "after_home", "release_check", "wrist_turn", "final_home", "bounds", "grip_note", "reason_note",
        "hold_grip", "even_eef", "home_lift", "full_chunk", "min_student_steps"]


def test_the_rule_sentences_come_first_and_again_when_a_rule_starts_to_bind():
    # review N3: the sentences cost about 4.3k characters; the numbers come with every packet.
    g = guard()
    first = g.at_packet(packet(0, remaining=200))
    assert [item.split(":")[0] for item in first["rules"]] == list(g.sentences)
    later = g.at_packet(packet(1, remaining=190, previous=record(0, "eef", 1)))
    assert "rules" not in later and later["failed_run"] == 1 and "workspace" in later and "gripper" in later
    assert len(json.dumps(first)) - len(json.dumps(later)) > 4000 and len(json.dumps(later)) < 1000
    status = g.at_packet(packet(2, remaining=180, previous=record(1, "eef", 1)))
    status = g.at_packet(packet(3, remaining=170, previous=record(2, "eef", 1)))
    assert status["handback_required"] and [item.split(":")[0] for item in status["rules"]] == ["handback"]
    status = g.at_packet(packet(4, remaining=160, previous=record(3, "eef", 1)))  # refused, then re-asked
    assert status["handback_required"] and "rules" not in status  # still binding: not again
    status = g.at_packet(packet(5, remaining=150, ledger=(0.53, 1.0), openings=HOLDING,
                                previous=record(4, "student", 32)))
    assert [item.split(":")[0] for item in status["rules"]] == ["release_check"]  # a release stop starts to bind
    status = g.at_packet(packet(6, remaining=130, previous=record(5, "student", 20, status="progressing")))
    assert "rules" not in status  # a rule that stops binding sends nothing
    status = g.at_packet(packet(7, remaining=40, previous=record(6, "home", 20, status="progressing")))
    assert [item.split(":")[0] for item in status["rules"]] == ["after_home", "final_home"]
    assert status["final_home_window"] is True
    assert g.summary()["rules_packets"] == 4
    # review R2-1: packet 9 (counting from 1) carries all sentences again, each once, also where a rule starts to
    # bind there (a release stop); then only binding ones again, and all of them in packet 17.
    status = g.at_packet(packet(8, remaining=30, ledger=(0.53, 1.0), openings=HOLDING,
                                previous=record(7, "student", 32, status="progressing")))
    assert status["release_check_steps"] == 20 and status["rules"] == list(g.sentences.values())
    for decision in range(9, 2 * RESEND_EVERY):
        status = g.at_packet(packet(decision, remaining=30,
                                    previous=record(decision - 1, "student", 32, status="progressing")))
        assert "rules" not in status, decision
    status = g.at_packet(packet(16, remaining=30, previous=record(15, "student", 32, status="progressing")))
    assert status["rules"] == list(g.sentences.values()) and RESEND_EVERY == 8
    assert g.summary()["rules_packets"] == 6


def test_a_stale_packet_refuses_nothing():
    g = guard(handback_failed=1)
    takeovers(g, ["failed"])
    assert g.check("request-1", eef(), FAILED)[0] == "handback"
    assert g.check("request-0", eef(), FAILED) is None


def test_in_shadow_the_guard_only_reports():
    g = guard(enforce=False, **ACTING)
    takeovers(g, ["failed"] * 3)
    assert g.check("request-3", eef(), FAILED)[0] == "handback"  # the runtime records it and goes on
    summary = g.summary()
    assert summary["enforce"] is False and summary["would_refuse"]["handback"] == 1 and "refused" not in summary
    assert summary["rules_packets"] == 0  # review R2-4: a shadow guard's status is never shown


# --------------------------------------------------------------------------------------------------------------
# Replay over a finished attempt's packets.

def attempt_packets():
    """Three eef corrections judged failed, a fourth, a whole OpenWAM chunk, a home, and an inspection."""
    packets = [packet(0)]
    for i in range(1, 5):
        packets.append(packet(i, previous=record(i - 1, "eef", 1, status="failed")))
    packets.append(packet(5, previous=record(4, "student", 32)))
    packets.append(packet(6, previous=record(5, "home", 20, status="progressing")))
    packets.append(packet(7, previous={**record(6, "eef", 1), "assessment": INSPECTING}))
    return packets


def test_replay_finds_what_the_guard_would_have_refused():
    result = replay(attempt_packets())
    assert [(f["decision"], f["rule"]) for f in result["findings"]] == [(3, "handback"), (6, "after_home")]
    assert result["summary"]["would_refuse"] == {"handback": 1, "after_home": 1, "wrist_turn": 0, "bounds": 0,
                                                 "release_check": 0, "full_chunk": 0, "min_student_steps": 0}
    assert result["summary"]["handbacks"] == [[30, ["failed"]]]


def test_replay_finds_unchecked_releases():
    ran_through = [packet(0, ledger=(0.53, 1.0), openings=HOLDING),
                   packet(1, previous=record(0, "student", 32, status="progressing"))]
    assert [(f["decision"], f["rule"]) for f in replay(ran_through)["findings"]] == [(0, "release_check")]
    looked = [packet(0, ledger=(0.53, 1.0), openings=HOLDING),
              packet(1, ledger=(0.55, 1.0), openings=HOLDING[15:], previous=record(0, "student", 20)),
              packet(2, previous=record(1, "student", 17, status="progressing"))]
    assert replay(looked)["findings"] == []


def test_replay_reads_an_attempt_directory(tmp_path, capsys):
    directory = tmp_path / "attempt" / "teacher" / "packets"
    directory.mkdir(parents=True)
    for item in attempt_packets():
        (directory / f"{item['decision']:04d}.json").write_text(json.dumps(item))
    (directory / "0000-cam_head.png").write_bytes(b"not a packet")
    assert len(review_guard.load_packets(tmp_path / "attempt")) == 8
    assert review_guard.main([str(tmp_path / "attempt")]) == 0
    line = json.loads(capsys.readouterr().out)
    assert line["summary"]["would_refuse"]["handback"] == 1
    # Deeper (an attempt directory holding the runtime's output) is found when it is the only run below.
    deeper = tmp_path / "case" / "attempts" / "a1" / "run-1" / "review"
    deeper.mkdir(parents=True)
    (tmp_path / "attempt" / "teacher").rename(deeper / "teacher")
    assert len(review_guard.load_packets(tmp_path / "case" / "attempts" / "a1")) == 8
    # Two runs below: the replay names them instead of guessing; the other attempts still print.
    shutil.copytree(deeper, tmp_path / "case" / "attempts" / "a2" / "run-2" / "review")
    with pytest.raises(ValueError, match="2 teacher/packets directories"):
        review_guard.load_packets(tmp_path / "case")
    assert review_guard.main([str(tmp_path / "case"), str(tmp_path / "case" / "attempts" / "a2")]) == 1
    lines = [json.loads(item) for item in capsys.readouterr().out.splitlines()]
    assert "teacher/packets directories" in lines[0]["error"] and lines[1]["summary"]["packets"] == 8
    # A guard file with nothing to replay is named, not traced.
    acting_only = tmp_path / "guard.json"
    acting_only.write_text(json.dumps({"enforce": True, "show_bounds": True, "hold_grip": True}))
    with pytest.raises(SystemExit):
        review_guard.main(["--guard", str(acting_only), str(tmp_path / "case" / "attempts" / "a2")])
    assert "switches nothing on" in capsys.readouterr().err


# --------------------------------------------------------------------------------------------------------------
# On the real kernel.

def answer(mode, steps, judged_as):
    """A scripted teacher decision: `steps` rows (None: the whole proposal), the fields left as they are."""
    def reply(packet, body):
        count = packet["student_proposal"]["rows"] if steps is None else steps
        return {"request_id": packet["request_id"], "mode": mode, "steps": count, "reason": f"scripted {mode}",
                **empty_fields(packet), "assessment": judged_as() if callable(judged_as) else judged_as}
    return reply


def student_answer(steps, status="progressing", first=False):
    return answer("student", steps, lambda: assessment(status, first=first))


def eef_in_place(packet, body):
    fields = empty_fields(packet)
    fields["target"]["left"]["gripper_closed"] = True  # the left closes from the observation's 0.1
    return {"request_id": packet["request_id"], "mode": "eef", "steps": 1, "reason": "nudge the left arm",
            **fields, "assessment": assessment("failed")}


def open_both(packet, body):
    return {"request_id": packet["request_id"], "mode": "eef", "steps": 1, "reason": "open both grippers",
            **empty_fields(packet), "assessment": assessment("progressing", intent="misaligned")}


def raise_left(packet, body):
    fields = empty_fields(packet)
    fields["target"]["left"]["position"] = [p + d for p, d in zip(packet["current_eef"]["left"]["position"],
                                                                  [0, 0, .03])]
    fields["target"]["left"]["gripper_closed"] = True
    return {"request_id": packet["request_id"], "mode": "eef", "steps": 2, "reason": "raise the left arm",
            **fields, "assessment": assessment("failed")}


def full_assessment(words):
    """judged() made complete for the tool's validation."""
    return {**assessment(words["execution_status"], intent=words["intent_status"]), **words}


class ReleasingBackend(ChunkBackend):
    """OpenWAM stand-in whose chunks open the left gripper to 0.9 from row 2 (a release of the 0.1 grip)."""

    def get_action(self):
        chunk = super().get_action()
        for row in chunk[2:]:
            row["left_ee_joint_state"] = np.array([.9], np.float32)
        return chunk


def attempt_record(runtime, config):
    events = runtime.events
    summary = [e["payload"] for e in events if e["kind"] == "teacher_summary"][-1]
    guarded = [e["payload"] for e in events if e["kind"] == "review_guard"]
    identity = json.loads((Path(config["output"]) / "identity.json").read_text())
    return summary, guarded, identity


def stored_status(config, decision):
    path = Path(config["output"]) / "teacher" / "packets" / f"{decision:04d}.json"
    return json.loads(path.read_text())["review_guard"]


async def run_script(config, observation, tmp_path, script, calls, guard_block, backend=None, bounds=None, **review_):
    teacher = FakeTeacher(script)
    cfg = review_config(config, tmp_path, teacher.url, call_seconds=8, guard=guard_block, **review_)
    for arm, limits in (bounds or {}).items():
        cfg["action_limits"][arm + "_xyz_bounds"] = limits
    runtime = Runtime(cfg, backend or ChunkBackend())
    try:
        await runtime.start()
        got = await run_decisions(runtime, observation, calls)
    finally:
        await runtime.close()
        teacher.close()
    return runtime, teacher, got


@kernel
async def test_failed_and_still_takeovers_hand_openwam_a_whole_chunk_first(config, observation, tmp_path):
    script = [student_answer(4, first=True), eef_in_place, eef_in_place, eef_in_place, student_answer(2, "failed"),
              student_answer(None, "failed"), eef_in_place]
    guard_block = {"enforce": True, "handback_failed": 2, "handback_still": 2}
    runtime, teacher, got = await run_script(config, observation, tmp_path, script, 5, guard_block)
    assert [len(rows) for rows in got] == [4, 1, 1, 4, 1] and len(teacher.requests) == 7
    refusal = json.dumps(teacher.requests[4]["input"][-1])
    assert "review guard (handback)" in refusal and "review_guard" in refusal and "no_execution" in refusal
    summary, guarded, identity = attempt_record(runtime, config)
    assert [(g["rule"], g["mode"], g["steps"], g["enforced"]) for g in guarded] == [
        ("handback", "eef", 1, True), ("handback", "student", 2, True)]
    required = stored_status(config, 3)  # two in-place eef, each decided on a failed execution
    assert required["handback_why"] == ["failed", "still"] and required["takeovers_since_whole_chunk"] == 2
    after = stored_status(config, 4)
    assert not after["handback_required"] and after["takeovers_since_whole_chunk"] == 0
    assert summary["guard"]["handbacks"] == [[6, ["failed", "still"]]] and summary["guard"]["refused"]["handback"] == 2
    assert summary["counters"]["eef_steps"] == 3 and summary["invalid_or_refused"] == 2
    assert identity["review"]["guard"] == validate_guard(guard_block)
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


@kernel
async def test_after_its_home_the_teacher_lets_openwam_finish(config, observation, tmp_path):
    script = [student_answer(4, first=True), open_both, answer("home", 2, full_assessment(DONE)),
              answer("eef", 1, full_assessment(INSPECTING)), answer("student", 2, full_assessment(DONE)),
              answer("student", None, full_assessment(DONE)), answer("eef", 1, full_assessment(WORK))]
    runtime, teacher, got = await run_script(config, observation, tmp_path, script, 5,
                                             {"enforce": True, "after_home": True})
    assert [len(rows) for rows in got] == [4, 1, 2, 4, 1] and len(teacher.requests) == 7
    summary, guarded, _ = attempt_record(runtime, config)
    assert [(g["rule"], g["mode"]) for g in guarded] == [("after_home", "eef"), ("after_home", "student")]
    assert stored_status(config, 2)["after_home"] is False and stored_status(config, 3)["after_home"] is True
    assert summary["guard"]["refused"]["after_home"] == 2 and summary["counters"]["home_steps"] == 2
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


@kernel
async def test_release_check_shows_the_teacher_the_moment_before_a_release(config, observation, tmp_path):
    script = [student_answer(4, first=True), student_answer(2, first=True), student_answer(None),
              student_answer(None)]
    runtime, teacher, got = await run_script(config, observation, tmp_path, script, 3,
                                             {"enforce": True, "release_check": 2}, ReleasingBackend())
    assert [len(rows) for rows in got] == [2, 4, 4] and len(teacher.requests) == 4
    assert [float(r["left_ee_joint_state"][0]) for r in got[1]] == pytest.approx([.1, .1, .9, .9])
    assert "review guard (release_check)" in json.dumps(teacher.requests[1]["input"][-1])
    first, look = stored_status(config, 0), stored_status(config, 1)
    assert first["release_rows"] == {"left": 2, "right": None} and first["release_check_steps"] == 2
    assert look["release_looked"] is True and look["release_check_steps"] is None
    summary, guarded, _ = attempt_record(runtime, config)
    assert [(g["rule"], g["steps"]) for g in guarded] == [("release_check", 4)]
    assert summary["guard"]["release_packets"] == 1 and summary["invalid_or_refused"] == 1
    assert validate_attempt(Path(config["output"]))["integrity_ok"]


@kernel
async def test_in_the_last_steps_home_needs_no_failure(config, observation, tmp_path):
    script = [student_answer(4, first=True), open_both, answer("home", 2, lambda: assessment("progressing"))]
    runtime, teacher, got = await run_script(config, observation, tmp_path, script, 3,
                                             {"enforce": True, "final_home_steps": 48})
    assert [len(rows) for rows in got] == [4, 1, 2] and len(teacher.requests) == 3  # native limit 50: 45 left
    decisions = [e["payload"] for e in runtime.events if e["kind"] == "teacher_decision"]
    assert decisions[-1]["trigger"] == "final_return"
    summary, _, _ = attempt_record(runtime, config)
    assert summary["invalid_or_refused"] == 0 and summary["counters"]["home_steps"] == 2


@kernel
async def test_show_bounds_refuses_a_target_outside_before_admission(config, observation, tmp_path):
    runtime, teacher, got = await run_script(
        config, observation, tmp_path, [student_answer(4, first=True), raise_left, student_answer(4, "failed")], 2,
        {"enforce": True, "show_bounds": True, "grip_note": True}, bounds={"left": [[-1, 1], [-1, 1], [-1, .52]]})
    assert [len(rows) for rows in got] == [4, 4] and len(teacher.requests) == 3
    refusal = json.dumps(teacher.requests[2]["input"][-1])
    assert "review guard (bounds)" in refusal and "z 0.530 is above 0.52" in refusal and "review_guard" in refusal
    shown = FakeTeacher.latest_packet(teacher.requests[1])["review_guard"]
    assert shown["workspace"]["left"]["bounds_xyz"][2] == [-1, .52]
    assert shown["workspace"]["left"]["margin_m"] == pytest.approx(.02, abs=1e-4)
    assert shown["gripper"]["left"]["last_command"] == pytest.approx(.1)
    summary, guarded, _ = attempt_record(runtime, config)
    assert [(g["rule"], g["mode"]) for g in guarded] == [("bounds", "eef")]
    assert summary["guard"]["refused"]["bounds"] == 1 and summary["invalid_or_refused"] == 1


@kernel
async def test_hold_grip_and_even_eef_shape_the_teacher_s_rows(config, observation, tmp_path):
    def carry(packet, body):
        fields = empty_fields(packet)
        fields["target"]["left"]["position"] = [p + d for p, d in zip(packet["current_eef"]["left"]["position"],
                                                                      [.04, 0, 0])]
        fields["target"]["left"]["gripper_closed"] = True  # the left holds at 0.1 (the observation's command)
        return {"request_id": packet["request_id"], "mode": "eef", "steps": 4, "reason": "carry it 4 cm",
                **fields, "assessment": assessment("failed")}

    runtime, teacher, got = await run_script(config, observation, tmp_path, [student_answer(4, first=True), carry],
                                             2, {"enforce": True, "hold_grip": True, "grip_note": True,
                                                 "even_eef": True})
    xs = [float(got[0][-1]["left_ee_pose"][0])] + [float(r["left_ee_pose"][0]) for r in got[1]]
    assert np.diff(xs) == pytest.approx([.01] * 4, abs=1e-5)  # 1 cm per row, not 2, 2, 0, 0
    assert [float(r["left_ee_joint_state"][0]) for r in got[1]] == pytest.approx([.1] * 4)  # not 0.0
    first, later = (FakeTeacher.latest_packet(request)["review_guard"] for request in teacher.requests)
    assert "hold_grip" in json.dumps(first["rules"]) and "rules" not in later  # the sentences come once (review N3)
    assert later["gripper"]["left"]["last_command"] == pytest.approx(.1)  # the numbers in every packet


@kernel
async def test_in_shadow_the_teacher_sees_and_meets_nothing_new(config, observation, tmp_path):
    runtime, teacher, got = await run_script(config, observation, tmp_path,
                                             [student_answer(4, first=True), eef_in_place, eef_in_place], 3,
                                             {"enforce": False, "handback_failed": 1})
    assert [len(rows) for rows in got] == [4, 1, 1] and len(teacher.requests) == 3
    assert all("review_guard" not in FakeTeacher.latest_packet(request) for request in teacher.requests)
    summary, guarded, _ = attempt_record(runtime, config)
    assert [(g["rule"], g["enforced"]) for g in guarded] == [("handback", False)]
    assert summary["guard"]["would_refuse"]["handback"] == 1 and summary["invalid_or_refused"] == 0


@kernel
async def test_on_stall_the_full_chunk_rule_makes_a_satisfied_teacher_hand_back(config, observation, tmp_path):
    guard_block = {"enforce": True, "full_chunk": True}
    runtime, teacher, got = await run_script(config, observation, tmp_path,
                                             [student_answer(2), student_answer(None)], 5, guard_block,
                                             StallingBackend(moving=2), schedule="on_stall", on_stall=dict(ON_STALL))
    assert [len(rows) for rows in got] == [4] * 5 and len(teacher.requests) == 2
    shown = FakeTeacher.latest_packet(teacher.requests[0])
    assert shown["takeover"]["reason"] == "stall_no_motion" and shown["review_guard"]["full_chunk_steps"] == 4
    events = runtime.events
    assert [e["payload"]["why"] for e in events if e["kind"] == "teacher_handback"] == ["teacher_accepted_full_chunk"]
    summary, guarded, identity = attempt_record(runtime, config)
    assert [g["rule"] for g in guarded] == ["full_chunk"] and summary["takeover"]["teacher_decisions"] == 1
    assert identity["review"]["schedule"] == "on_stall"
    assert identity["review"]["guard"] == validate_guard(guard_block)


@kernel
async def test_without_a_guard_nothing_of_it_appears(config, observation, tmp_path):
    teacher = FakeTeacher([student_answer(4, first=True)])
    runtime = Runtime(review_config(config, tmp_path, teacher.url, call_seconds=8), ChunkBackend())
    try:
        await runtime.start()
        await run_decisions(runtime, observation, 1)
    finally:
        await runtime.close()
        teacher.close()
    assert runtime.guard is None and runtime.final_home_steps == 0
    method = runtime.method
    assert not (method.hold_grip or method.even_eef or method.home_lift)
    assert "review_guard" not in FakeTeacher.latest_packet(teacher.requests[0])
    summary, guarded, identity = attempt_record(runtime, config)
    assert "guard" not in summary and not guarded and "guard" not in identity["review"]
    assert "guard" not in json.loads((Path(config["output"]) / "configuration.json").read_text())["review"]
