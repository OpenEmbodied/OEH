"""Advisory execution timing; never controls calls, admission or Memory time."""
import math
import time


def enabled(runtime):
    cfg = runtime.cfg
    if cfg.get('mode') not in {'review-stmem', 'planner'}:
        return False
    if getattr(getattr(runtime, 'contract', None), 'benchmark', None) != 'robodojo':
        return False
    review = cfg.get('review', {})
    # Offline/partial fixtures have no invented operational budget.
    if 'call_seconds' not in review or 'hold_reserve_s' not in review:
        return False
    return True


def model_view(runtime, *, now=None):
    if not enabled(runtime):
        return None
    review = runtime.cfg['review']
    now = time.monotonic() if now is None else now

    def remaining(deadline):
        if type(deadline) not in (int, float) or not math.isfinite(deadline):
            return None
        return round(max(0., deadline - now), 2)

    result = {
        'action_reply_target_remaining_s': remaining(getattr(runtime, 'review_response_target', None)),
        'runtime_wall_remaining_s': remaining(getattr(getattr(runtime, 'gate', None), 'deadline', None)),
        'model_turn_timeout_s': review.get('teacher', {}).get('request_timeout_s', 150),
    }
    from ..planner_wait import enabled as wait_enabled
    if wait_enabled(runtime.cfg):
        result.update(native_idle_policy='non_actuating_wait',
                      native_poll_seconds=review['idle_wait']['poll_seconds'])
    return result
