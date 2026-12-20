"""Memory-owned purpose descriptions, without interactive action protocols."""
from .module_desc import ModuleDesc
from .task_tree import policy_name


def policy_for(cfg):
    if cfg.get("mode") not in {"review-stmem", "planner"}:
        return "zero-policy"
    return policy_name(cfg.get("semmem")) or "stmem"


def fixed_description(policy="zero-policy"):
    if policy == "zero-policy":
        return "The conversation is your only memory: keep `task_progress` accurate in every assessment."
    if policy not in {"stmem", "base-policy", "hierarchical-policy"}:
        raise ValueError("unknown memory prompt policy")
    return ModuleDesc().get(task_tree=policy == "hierarchical-policy")
