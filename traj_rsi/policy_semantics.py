"""Outer policy vocabulary. Legal values, defaults and inner action effects come from runtime definitions."""
import json
from typing import get_args

from harness.conditional_policy import BEST_ACTIONS, GUIDANCE, NEUTRAL
from harness.schemas import FailureRecovery, SearchStrategy, Trigger, ParameterCategory

PHASE = {
    "initial": "First PO decision, including a one-turn budget.",
    "improving": "Last successful trial beat the previous validation best.",
    "non_improving": "Missed the best, including a regression when no recovery overrides it.",
    "regressing": "The newest edit lost against the configuration it edits. llm_decide inherits non_improving.",
    "tool_error": "Last tool call failed. Overrides recovery and final rules.",
    "final": "Last turn after entry. llm_decide falls through to the progress rule.",
}
ACTIONS = {
    "llm_decide": "Leave the action unspecified. Keep the configured parent unless another rule applies.",
    **GUIDANCE,
}
FIELDS = {
    "rules": ("hard", "Replace the complete ordered PO rule list (0..8); [] removes all rules. "
              "Highest priority matching feasible rule wins. Empty domain skips to next rule, then legacy policy. "
              "Rules select parent and constrain effective edits; the stricter change cap wins. "
              "Absent observations never match. gain_from_parent and the last_* fields describe the newest edit alone: "
              "each trial is compared with the closest earlier configuration of the search, also under fixed_baseline. "
              "remaining_budget includes this turn. last_category requires "
              "a single category, boundary requires one discrete numeric change, successful_parameters uses "
              "single edits that gained. continue/reverse use last edit direction; adjacent requires discrete choices."),
    "parameter_priority": ("soft", "Ordered unique category lists for default, initial, improving, non_improving, regressing, tool_error and final. Empty child inherits default; empty default leaves selection autonomous. Explicit final takes precedence unless recovering; tool errors use tool_error then default. Categories absent from the model are ignored. The list is advice, never a parameter whitelist. Use model_parameter_groups in task_context."),
    "search_strategy": ("mixed", "Choose a phase action. Direction and magnitude are advice, parent choice is enforced."),
    "failure_recovery": ("mixed", "Set trigger_after=1..3 consecutive successful trials missing the historical best and action together. Threshold must be lower than stage_turns. Disable with null and llm_decide."),
    "max_effective_changes": ("hard", "Limit effective differences from the selected parent. Use null (uncapped), integer 1..5 or partial map default/initial/improving/non_improving/regressing/tool_error/final. Null child inherits default. A final cap overrides progress unless recovering. Errors use tool_error then default."),
    "parent_overrides": ("hard", "Per-phase parent mode best_overall or fixed_baseline for improving, regressing, non_improving, tool_error and final. Null inherits po_parent_mode. Final takes precedence over progress except during errors or recovery. Actions enforcing best_overall win."),
    "po_parent_mode": ("hard", "best_overall (default) accumulates changes on the validation winner. fixed_baseline resets to the best baseline/DA parent, so every call must repeat all edits to keep. Certain actions override this setting."),
    "retrieval_triggers": ("hard", "Unique list of PO events for gated memory. Requires enabled retrieval, positive experience_top_k and matching gated examples. Independent of action guidance."),
    "experience_selection_mode": ("hard", "legacy preserves catalog order. best_config_first (default) keeps only edits that apply to the best configuration of the current search, alternating the largest measured improvement and the largest measured loss, one per joint direction, without already trained results. similarity_first prefers the fraction of matching before-values in the selected parent. reliability_first prefers no counterexamples, then more supporting partitions, distinct seeds and evidence. Requires two or more eligible memories. Only gated examples are ranked."),
    "experience_top_k": ("hard", "0..5 injected examples per turn, 0 disables retrieval. Gated entries precede online ones."),
    "system_guidance": ("soft", "Reusable inner search instructions up to 1200 characters. Do not prescribe fixed model parameters."),
    "tool_description_hint": ("soft", "Extra try_parameters guidance up to 400 characters. Cannot override a cap."),
    "da_enabled": ("hard", "Toggle alone only in joint mode when da_toggle_allowed. Never adds PO turns."),
    "da_guidance": ("soft", "DA operator and parameter guidance up to 600 characters."),
    "allowed_da_operators": ("hard", "Nonempty subset of active_da_operators. Null restores the full pool."),
    "skip_repeated_da": ("hard", "Block already evaluated identical DA operator and argument combinations."),
    "include_previous_overrides": ("hard", "Show earlier DA actions. Already visible when skip_repeated_da is active. PO always shows previous overrides."),
}
EVOLVABLE_FIELDS = tuple(FIELDS)


def semantics():
    defaults = NEUTRAL.model_dump(mode="json")
    return {
        "fields": {k: dict(default=defaults[k], enforcement=kind, meaning=meaning)
                   for k, (kind, meaning) in FIELDS.items()},
        "search_strategy": {k: dict(trigger=PHASE[k], choices=get_args(field.annotation))
                            for k, field in SearchStrategy.model_fields.items()},
        "failure_recovery.action": get_args(FailureRecovery.model_fields["action"].annotation),
        "actions": {k: dict(advice_only=v, enforced_parent="best_overall" if k in BEST_ACTIONS else "configured")
                    for k, v in ACTIONS.items()},
        "parameter_categories": get_args(ParameterCategory),
        "trigger_events": get_args(Trigger),
        "events": "initial and improving as above. regressing means the newest edit lost against the configuration it edits. non_improving trigger means missed best without regression. stagnating means at least two consecutive misses. repeat covers a repeated proposal or duplicate/no-change tool feedback.",
        "precedence": "Tool error, recovery, explicit final action, progress. Recovery actions do not rerun a known configuration. experience_guided never enables retrieval by itself.",
        "execution_boundary": "Only parent selection is enforced by an action. switch_parameter, conservative, adjust_direction and explore do not reject any legal proposal. reduce_step selects the best parent but never enforces a numeric step size. llm_decide does not select another action by itself. Caps independently constrain the count of actual changes.",
        "distinctions": "continue_direction extends the successful direction; local_refine permits either direction nearby. adjust_direction can keep the parameter; switch_parameter asks for another. exploit_best aims for score; verify_best probes sensitivity.",
    }


def prompt_table():
    return json.dumps(semantics(), ensure_ascii=False, separators=(",", ":"))
