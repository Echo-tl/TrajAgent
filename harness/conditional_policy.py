"""Resolve one PO decision once, before prompt construction and tool execution."""
from .schemas import ChangeLimits, OptimizerPolicy

NEUTRAL = OptimizerPolicy(policy_version="neutral")
GUIDANCE = {
    "explore": "Explore an untested direction supported by task evidence.",
    "experience_guided": "Use relevant retrieved examples when available. Otherwise explore from the parent.",
    "conservative": "Prefer a small, low-risk adjustment to the parent.",
    "continue_direction": "Continue the most recent successful parameter direction from the best trial.",
    "local_refine": "Refine the best trial locally, preserving unrelated settings.",
    "adjust_direction": "Change direction after the unsuccessful attempt.",
    "switch_parameter": "Try a different parameter from the last unsuccessful move.",
    "exploit_best": "Use the remaining turn for a local improvement to the best trial.",
    "verify_best": "Probe a nearby distinct configuration to check the best trial's sensitivity.",
    "revert_best": "Resume from the best configuration and make a fresh change.",
    "reduce_step": "Try a smaller adjustment from the best configuration.",
}
BEST_ACTIONS = {"local_refine", "continue_direction", "exploit_best", "verify_best", "revert_best", "reduce_step"}


def signals(memory):
    if memory.last_error_type:
        progress = "tool_error"
    elif memory.turn == 1:
        progress = "initial"
    elif memory.gain_from_parent is not None and memory.gain_from_parent < 0:
        progress = "regressing"
    elif memory.gain_from_best is not None and memory.gain_from_best > 0:
        progress = "improving"
    else:
        progress = "non_improving"
    return dict(progress=progress, final=memory.turn > 1 and memory.turns_remaining == 1,
                streak=memory.consecutive_non_improvements)


def memory_trigger(triggers, state, error, repeated):
    if error:
        return "repeat" if "repeat" in triggers and error in ("po_duplicate", "po_no_change") else None
    progress = state["progress"]
    if progress == "regressing" and progress in triggers:
        return "regression"
    if "repeat" in triggers and repeated:
        return "repeat"
    if "stagnating" in triggers and state["streak"] >= 2:
        return "stagnation"
    return progress if progress in triggers else None


def resolve(policy, progress, final, streak):
    policy = policy or NEUTRAL
    recovery = policy.failure_recovery
    stage = "non_improving" if progress == "regressing" else progress
    action, source = "llm_decide", None
    if progress != "tool_error":
        if recovery.trigger_after and streak >= recovery.trigger_after:
            action, source = recovery.action, "failure_recovery"
        elif final and policy.search_strategy.final != "llm_decide":
            action, source = policy.search_strategy.final, "search_strategy.final"
        else:
            action, source = getattr(policy.search_strategy, stage), "search_strategy." + stage
            if action == "llm_decide":
                source = None
    limits = policy.max_effective_changes
    limit, limit_key = limits, "default"
    if isinstance(limits, ChangeLimits):
        keys = []
        if final and source != "failure_recovery" and progress != "tool_error":
            keys.append("final")
        keys.extend([progress, "default"])
        limit_key = next((k for k in keys if getattr(limits, k, None) is not None), "default")
        limit = getattr(limits, limit_key)
    priority = policy.parameter_priority
    priority_keys = []
    if final and source != "failure_recovery" and progress != "tool_error":
        priority_keys.append("final")
    priority_keys.extend([progress, "default"])
    priority_key = next((key for key in priority_keys if getattr(priority, key, ())), "default")
    return dict(action=action, source=source, limit=limit, limit_key=limit_key,
                parameter_priority=list(getattr(priority, priority_key)), priority_key=priority_key,
                parent_mode="best_overall" if action in BEST_ACTIONS else policy.po_parent_mode)

