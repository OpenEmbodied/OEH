"""OEH hybrid v4's takeover rule (oeh_policy.takeover): the teacher is consulted only when OpenWAM stalls."""
import copy

import pytest

from oeh_policy.contracts import validate_review
from oeh_policy.review import validate_assessment
from oeh_policy.takeover import GripperSwings, Takeover, validate_on_stall

HZ = 25.0
ON_STALL = {"stall_window_s": 2.0, "stall_min_travel_m": 0.01, "stall_gripper_reversals": 3,
            "gripper_reversal_delta": 0.25, "handback_cooldown_s": 10.0, "max_teacher_decisions": 24,
            "look_after_gripper": True}
CHUNK = 32  # OpenWAM's native chunk; decisions are asked at chunk boundaries


def takeover(**changes):
    return Takeover({**ON_STALL, **changes}, HZ)


def run(t, start, steps, *, velocity=0.0, left=None, right=None):
    """Feed `steps` native steps from step `start`: the left arm moves `velocity` m per step in x; grippers follow
    the given per-step functions (default: held open). Returns the next step."""
    for i in range(steps):
        step = start + i + 1
        x = velocity * step
        grips = [left(step) if left else 1.0, right(step) if right else 1.0]
        t.observe(step, [[x, 0.0, 0.5], [0.3, 0.0, 0.5]], grips)
    return start + steps


def full_student(status="progressing", intent="aligned", steps=CHUNK):
    return {"mode": "student", "requested_steps": steps, "executed_steps": steps, "source": "teacher",
            "assessment": {"execution_status": status, "intent_status": intent}}


def test_openwam_making_progress_is_never_interrupted():
    t = takeover()
    step = 0
    for _ in range(20):  # 640 steps, 25.6 s of steady motion at 5 mm per step
        step = run(t, step, CHUNK, velocity=0.005)
        assert t.decide(step) is None


def test_slow_but_steady_motion_is_progress():
    t = takeover()
    step = run(t, 0, 4 * CHUNK, velocity=0.00025)  # 1.2 cm across the 50-step window: just over the threshold
    assert t.decide(step) is None


def test_arms_at_rest_for_the_stall_window_call_the_teacher():
    t = takeover()
    step = run(t, 0, 2 * CHUNK, velocity=0.005)
    step = run(t, step, 2 * CHUNK)  # still for 64 steps > 50 (2 s at 25 Hz)
    assert t.decide(step) == "stall_no_motion"
    note = t.engage(step, "stall_no_motion")
    assert note["reason"] == "stall_no_motion" and note["native_step"] == step
    assert note["evidence"]["window_travel_m"] < 0.01 and note["teacher_decisions_left"] == 24


def test_a_stall_shorter_than_the_window_is_not_one():
    t = takeover()
    step = run(t, 0, 2 * CHUNK, velocity=0.005)
    step = run(t, step, 40)  # 1.6 s still
    assert t.decide(step) is None


def test_gripper_command_jitter_is_neither_a_grasp_nor_an_oscillation():
    t = takeover()
    jitter = lambda step: 0.5 + (0.1 if step % 2 else -0.1)  # noqa: E731 - OpenWAM's commands hover around 0.5
    step = run(t, 0, 4 * CHUNK, velocity=0.005, left=jitter)
    assert t.decide(step) is None


def test_a_gripper_opening_and_closing_again_and_again_calls_the_teacher():
    t = takeover(look_after_gripper=False)
    swing = lambda step: 1.0 if (step // 8) % 2 == 0 else 0.3  # noqa: E731 - turns back every 8 steps
    step = run(t, 0, 2 * CHUNK, velocity=0.005, left=swing)
    assert t.decide(step) == "stall_gripper_oscillation"


def test_a_grasp_and_a_release_each_get_one_look():
    t = takeover()
    closes = lambda step: 1.0 if step < 40 else 0.35  # noqa: E731 - OpenWAM closes at 0.29-0.54
    step = run(t, 0, CHUNK, velocity=0.005, left=closes)
    assert t.decide(step) is None
    step = run(t, step, CHUNK, velocity=0.005, left=closes)
    assert t.decide(step) == "after_grasp"
    t.engage(step, "after_grasp")
    t.packet()
    assert t.teacher_executed(step, full_student(), CHUNK) == "teacher_accepted_full_chunk"
    assert t.decide(step) is None  # one look per swing
    # The hand-back at step 64 starts a 10 s (250-step) cooldown: a release inside it gets no look.
    step = run(t, step, CHUNK, velocity=0.005, left=lambda step: 1.0)
    assert t.decide(step) is None
    closes_again = lambda step: 0.35 if step < 350 else 1.0  # noqa: E731
    step = run(t, step, 9 * CHUNK, velocity=0.005, left=closes_again)  # closes at 97, opens at 350 (> 314)
    assert t.decide(step) == "after_release"


def test_no_gripper_look_when_switched_off():
    t = takeover(look_after_gripper=False)
    step = run(t, 0, 2 * CHUNK, velocity=0.005, left=lambda step: 1.0 if step < 40 else 0.35)
    assert t.decide(step) is None


def test_a_refused_chunk_calls_the_teacher_even_in_the_cooldown():
    t = takeover()
    step = run(t, 0, CHUNK, velocity=0.005)
    t.engage(step, "stall_no_motion")
    t.packet()
    t.teacher_executed(step, full_student(), CHUNK)
    assert t.decide(step, rejected=True) == "candidate_rejected"


def test_the_teacher_keeps_control_until_it_accepts_a_full_aligned_chunk():
    t = takeover()
    step = run(t, 0, 2 * CHUNK)
    t.engage(step, t.decide(step))
    for record in ({"mode": "eef", "requested_steps": 5, "assessment": {"execution_status": "failed",
                                                                        "intent_status": "aligned"}},
                   full_student(steps=10),  # a short prefix to watch a decisive moment
                   full_student(status="uncertain"),
                   full_student(intent="uncertain"),
                   full_student(status="failed")):
        t.packet()
        assert t.teacher_executed(step, record, CHUNK) is None and t.engaged
    t.packet()
    assert t.teacher_executed(step, full_student(status="recovered"), CHUNK) == "teacher_accepted_full_chunk"
    assert not t.engaged


def test_a_shorter_candidate_accepted_whole_hands_back():
    t = takeover()
    t.engage(0, "candidate_rejected")
    t.packet()
    assert t.teacher_executed(0, full_student(steps=12), 12) == "teacher_accepted_full_chunk"


def test_no_stall_or_look_during_the_cooldown_after_a_hand_back():
    t = takeover()
    step = run(t, 0, 2 * CHUNK)
    t.engage(step, t.decide(step))
    t.packet()
    t.teacher_executed(step, full_student(), CHUNK)
    step = run(t, step, 3 * CHUNK)  # 96 steps still = 3.84 s < 10 s
    assert t.decide(step) is None
    step = run(t, step, 6 * CHUNK)  # 11.5 s after the hand-back
    assert t.decide(step) == "stall_no_motion"


def test_when_the_teacher_decisions_are_spent_openwam_finishes_alone():
    t = takeover(max_teacher_decisions=2)
    step = run(t, 0, 2 * CHUNK)
    t.engage(step, t.decide(step))
    t.packet()
    assert t.teacher_executed(step, full_student(status="failed"), CHUNK) is None
    t.packet()
    assert t.teacher_executed(step, full_student(status="failed"), CHUNK) == "teacher_decisions_spent"
    step = run(t, step, 20 * CHUNK)
    assert t.decide(step) is None and t.decide(step, rejected=True) is None
    assert t.summary()["teacher_decisions"] == 2


def test_engage_rejects_an_unknown_reason_and_a_second_takeover():
    t = takeover()
    with pytest.raises(ValueError, match="unknown takeover trigger"):
        t.engage(0, "periodic_review")
    t.engage(0, "stall_no_motion")
    with pytest.raises(RuntimeError, match="already has control"):
        t.decide(0)


def test_gripper_swings_follow_the_extreme_and_need_the_full_delta():
    swings = GripperSwings(0.25)
    assert swings.update([1.0]) == []
    assert swings.update([0.8]) == []  # 0.2 below the start: not yet a swing
    assert swings.update([0.7]) == ["close"]
    assert swings.update([0.3]) == []  # still closing: the extreme follows
    assert swings.update([0.5]) == []  # 0.2 back up from 0.3
    assert swings.update([0.56]) == ["open"]


@pytest.mark.parametrize("change, message", [
    ({"stall_window_s": 0}, "stall_window_s"),
    ({"stall_gripper_reversals": 2.5}, "an integer"),
    ({"gripper_reversal_delta": 1.5}, "gripper_reversal_delta"),
    ({"max_teacher_decisions": 0}, "max_teacher_decisions"),
    ({"look_after_gripper": 1}, "boolean"),
    ({"review_period_s": 15}, "exactly"),
])
def test_the_on_stall_block_is_checked(change, message):
    with pytest.raises(ValueError, match=message):
        validate_on_stall({**ON_STALL, **change})


def review_block(**changes):
    return {"teacher": {"model": "gpt-6-astra", "reasoning_effort": "xhigh", "api_key_file": "/root/key.env",
                        "prices_usd_per_million": {"input": 10, "cached_input": 1, "output": 50}}, **changes}


def test_the_review_block_keeps_every_chunk_unless_on_stall_is_asked_for():
    assert "schedule" not in validate_review(review_block())  # the 9c5bbac configuration, hash unchanged
    assert validate_review(review_block(schedule="every_chunk"))["schedule"] == "every_chunk"
    v4 = validate_review(review_block(schedule="on_stall", on_stall=dict(ON_STALL)))
    assert v4["on_stall"] == ON_STALL
    with pytest.raises(ValueError, match="exactly when"):
        validate_review(review_block(schedule="on_stall"))
    with pytest.raises(ValueError, match="needs review.schedule"):
        validate_review(review_block(on_stall=dict(ON_STALL)))
    with pytest.raises(ValueError, match="exactly when"):
        validate_review(review_block(schedule="every_chunk", on_stall=dict(ON_STALL)))
    with pytest.raises(ValueError, match="schedule must be one of"):
        validate_review(review_block(schedule="periodic"))


def assessment(status):
    return {"assessment": {"task_progress": {"verified_completed": [], "currently_attempting": "x", "remaining": []},
                           "current_subgoal": "x", "execution_status": status, "execution_evidence": "x",
                           "expected_next_intent": "x", "predicted_next_intent": "x", "intent_status": "aligned",
                           "intent_evidence": "x"}, "mode": "student"}


def test_not_started_follows_the_native_step_under_on_stall():
    # every_chunk: the first decision is the first execution.
    validate_assessment(assessment("not_started"), 0)
    with pytest.raises(ValueError, match="not_started"):
        validate_assessment(assessment("progressing"), 0)
    # on_stall: the teacher's first packet usually comes after OpenWAM has run alone.
    validate_assessment(assessment("progressing"), 0, first=False)
    with pytest.raises(ValueError, match="not_started"):
        validate_assessment(copy.deepcopy(assessment("not_started")), 0, first=False)
    validate_assessment(assessment("not_started"), 0, first=True)
