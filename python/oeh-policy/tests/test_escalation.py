import pytest

from oeh_policy.contracts import validate_config
from oeh_policy.escalation import Escalation, validate_escalation

CFG = {"control_hz": 25, "review_period_s": 15, "cooldown_s": 5, "stall_window_s": 2,
       "stall_min_travel_m": 0.01, "stall_gripper_reversals": 3}


def moving(esc, start, steps, dx=0.001, grip=1.0):
    for step in range(start, start + steps):
        esc.observe(step, [[step * dx, 0, 0], [0, 0, 0]], [grip, 1.0])


def test_periodic_review_every_15_simulated_seconds():
    esc = Escalation(CFG)
    moving(esc, 0, 374)
    assert esc.decide(374) == (None, None)
    assert esc.decide(375) == ("periodic_review", None)
    esc.escalated(375)
    moving(esc, 375, 300)
    assert esc.decide(700) == (None, None)
    assert esc.decide(750) == ("periodic_review", None)


def test_review_inside_cooldown_is_suppressed_not_deferred():
    esc = Escalation(CFG)
    esc.rejected()
    assert esc.decide(350)[0] == "gate_rejection"
    esc.escalated(350)  # 14 s
    moving(esc, 350, 30, dx=0.01)
    assert esc.decide(380) == (None, "periodic_review_in_cooldown")  # 15.2 s, 1.2 s after escalation
    assert esc.decide(500) == (None, None)  # next review is at 30 s
    assert esc.decide(750)[0] == "periodic_review"


def test_stall_needs_a_full_window_without_travel():
    esc = Escalation(CFG)
    moving(esc, 0, 49, dx=0)
    assert esc.decide(49) == (None, None)  # 49 steps < 2 s window
    moving(esc, 49, 1, dx=0)
    assert esc.decide(50) == ("stall_no_motion", None)
    esc.escalated(50)
    assert esc.decide(51) == (None, None)  # history restarts after an escalation


def test_gripper_oscillation_is_a_stall_even_while_moving():
    esc = Escalation(CFG)
    for step in range(50):
        esc.observe(step, [[step * 0.01, 0, 0], [0, 0, 0]], [1.0 if (step // 10) % 2 == 0 else 0.0, 1.0])
    assert esc.decide(50) == ("stall_gripper_oscillation", None)


def test_rejection_has_priority_and_clears_on_escalation():
    esc = Escalation(CFG)
    moving(esc, 0, 50, dx=0)
    esc.rejected()
    assert esc.decide(50)[0] == "gate_rejection"
    esc.escalated(50)
    assert esc.decide(51) == (None, None)


@pytest.mark.parametrize("change", [{"control_hz": 0}, {"cooldown_s": 20}, {"stall_gripper_reversals": 1.5},
                                    {"extra": 1}])
def test_invalid_escalation_config_is_rejected(change):
    with pytest.raises(ValueError):
        validate_escalation({**CFG, **change})


def test_escalation_only_configures_hybrid(config):
    with pytest.raises(ValueError, match="only hybrid"):
        validate_config({**config, "escalation": CFG})
    with pytest.raises(ValueError, match="internal model"):
        validate_config({**config, "mode": "hybrid", "escalation": CFG})


MEMORY = {**CFG, "review_period_s": 4, "cooldown_s": 1, "gripper_reversal_delta": 0.25, "stall_cooldown_s": 3,
          "relative_review": True}


def still(esc, start, steps, grip=(1.0, 1.0)):
    for step in range(start, start + steps):
        esc.observe(step, [[0, 0, 0], [0, 0, 0]], list(grip))


def test_legacy_escalation_rejects_raw_openings():
    with pytest.raises(ValueError, match="binarized"):
        Escalation(CFG).observe(0, [[0, 0, 0], [0, 0, 0]], [0.45, 1.0])


def test_jitter_across_half_is_not_a_reversal_but_a_real_regrasp_is():
    esc = Escalation(MEMORY)
    # 60 steps of OpenWAM-style closed commands jittering inside [0.40, 0.60] (the recorded false alarms)
    for step in range(60):
        esc.observe(step, [[step * 0.01, 0, 0], [0, 0, 0]], [0.40 if step % 2 else 0.60, 1.0])
    assert esc.decide(60) == (None, None)
    esc = Escalation(MEMORY)
    # open 1.0 -> closed 0.45 -> open 0.95 -> closed 0.45: three swings of at least 0.25, two turns back
    values = [1.0] * 10 + [0.45] * 10 + [0.95] * 10 + [0.45] * 10 + [0.95] * 10
    for step, value in enumerate(values):
        esc.observe(step, [[step * 0.01, 0, 0], [0, 0, 0]], [value, 1.0])
    assert esc.decide(50)[0] == "stall_gripper_oscillation"
    assert esc.evidence == {"arm": "left", "window_travel_m": 0.49, "reversals": 3, "window_s": 2.0}


def test_declared_stillness_suppresses_only_the_no_motion_stall():
    esc = Escalation(MEMORY)
    esc.escalated(0)
    esc.quiet(10.0)
    still(esc, 1, 100)
    assert esc.decide(101) == ("periodic_review", None)  # 4.04 s: the review still comes, the stall does not
    esc.escalated(101)
    still(esc, 102, 97)
    assert esc.decide(199) == (None, None)  # 7.96 s: still for 3.9 s, inside the stillness, before the review


def test_declared_stillness_ends_and_stalls_resume():
    esc = Escalation({**MEMORY, "review_period_s": 15, "cooldown_s": 5})
    esc.escalated(0)
    esc.quiet(4.0)
    still(esc, 1, 80)
    assert esc.decide(81) == (None, None)  # 3.24 s, inside the declared stillness
    still(esc, 81, 30)
    assert esc.decide(111)[0] == "stall_no_motion"  # 4.44 s: stillness over, a full still window
    assert esc.evidence["arm"] == "both" and esc.evidence["window_travel_m"] == 0.0


def test_stall_cooldown_after_any_escalation():
    esc = Escalation({**MEMORY, "review_period_s": 15, "cooldown_s": 5})
    esc.escalated(0)
    still(esc, 1, 60)
    assert esc.decide(61) == (None, None)  # 2.44 s < stall_cooldown_s 3 s, although the window is full and still
    still(esc, 61, 20)
    assert esc.decide(81)[0] == "stall_no_motion"


def test_relative_review_and_requested_look():
    esc = Escalation(MEMORY)
    esc.escalated(50)  # 2 s
    moving(esc, 51, 100)
    assert esc.decide(149) == (None, None)  # 5.96 s < 2 + 4
    assert esc.decide(150) == ("periodic_review", None)
    esc.escalated(150)  # 6 s
    esc.request_look(7.0)
    moving(esc, 151, 30)
    assert esc.decide(174) == (None, None)
    assert esc.decide(175) == ("requested_look", None)
    esc.escalated(175)
    moving(esc, 176, 100)
    assert esc.decide(274) == (None, None) and esc.decide(275) == ("periodic_review", None)  # 7 + 4 s


def test_memory_options_are_validated():
    for change in ({"gripper_reversal_delta": 0}, {"gripper_reversal_delta": 1.5}, {"stall_cooldown_s": -1},
                   {"relative_review": 1}):
        with pytest.raises(ValueError):
            validate_escalation({**MEMORY, **change})
    with pytest.raises(ValueError, match="relative_review"):
        Escalation(CFG).request_look(3.0)
