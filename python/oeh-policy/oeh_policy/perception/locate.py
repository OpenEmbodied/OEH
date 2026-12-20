"""Provider of the Service Definition `scene.locate` (oeh_policy.perception.locate_definition), row `perception.locate`.

Function form (docs/plugin-protocol.md R1.8): it exports the definition's vocabulary and shared classes unchanged and `make`, the
constructor of the locator provider behind `api.locate` (`rescue_locate.make`). Light on purpose: `make` imports rescue_locate (and
through it the skills) only when called, and a Consumer that asks the host for the service gets the very classes the direct
imports give. The row is switched by `review.rescue_skills.locate.provider == "perception"`, as before.
"""
from .locate_definition import (Episodes, ImagesOnly, LiveMasks, LOCATOR_METHODS, MASK_SOURCE_METHODS, PROTOCOL, READING_FIELDS,
                                SERVICE, plain, receive, sam3_candidates, send, unpack, validate_request)

__all__ = ["SERVICE", "PROTOCOL", "READING_FIELDS", "LOCATOR_METHODS", "MASK_SOURCE_METHODS", "LiveMasks", "ImagesOnly",
           "sam3_candidates", "Episodes", "plain", "validate_request", "send", "receive", "unpack", "make", "enabled",
           "validate_config"]


def enabled(cfg) -> bool:
    """review.rescue_skills.locate names the perception provider (the switch the row lowers to, plugins.bundles.SWITCHES).
    A composition that also names a per-task row (`perception.locate.<task>`) hands the service to that row: a service takes
    one active Provider (R3.2), and the generic row then only carries the config (the socket) the task row's locator serves at."""
    spec = cfg.get("plugins")
    if isinstance(spec, dict) and any(str(name).startswith("perception.locate.") for name in spec.get("composed", ())):
        return False
    review = cfg.get("review") or {}
    skills = review.get("rescue_skills") if isinstance(review, dict) else None
    locate = skills.get("locate") if isinstance(skills, dict) else None
    return isinstance(locate, dict) and locate.get("provider") == "perception"


def validate_config(cfg):
    """Nothing to add: the locate block is validated by `rescue_skills` (its provider, socket, prime_label and exclude_text keys)."""


def make(spec):
    """The locator provider `review.rescue_skills.locate` names (begin / finish), one per attempt."""
    from ..rescue_locate import make as build
    return build(spec)
