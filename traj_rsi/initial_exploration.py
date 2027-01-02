"""Choose two distinct first moves once, then replay each across the reference seeds."""
import json

from harness.conditional_policy import resolve
from harness.llm_provider import append_llm_call, pop_edit_reason, require_edit_reason
from harness.profile import load_catalog, parameter_schema
from harness.selection import validate_parameters


def first_edit(case):
    trials = case["po_trials"]
    if not trials or trials[0]["step_id"] != "optimize_po:1" or trials[0]["status"] != "success":
        return None
    return {c["parameter"]: c["after"] for c in trials[0]["effective_changes"]}


def first_results(cases, higher_is_better):
    """Group identical first edits and report how each one changed the inner validation score."""
    sign = 1 if higher_is_better else -1
    results = []
    for case in cases:
        edit = first_edit(case)
        if edit is None:
            continue
        gain = sign * (case["po_trials"][0]["validation"] - case["po_trials"][0]["parent_validation"])
        row = next((r for r in results if r["edit"] == edit), None)
        if row is None:
            results.append(row := dict(edit=edit, gains=[]))
        row["gains"].append(gain)
    return results


def propose_start(provider, suite, policy, cases, log, branch, *, prior_edits=(), legal=None):
    from harness.training_actions import extend
    entry = extend(load_catalog()["models"][suite.model], suite)
    schema = parameter_schema(entry)
    tool = dict(name="try_parameters", description="Propose the first hyperparameter edit.",
                parameters={"type": "object", "properties": {"overrides": schema.model_json_schema()},
                            "required": ["overrides"], "additionalProperties": False})
    require_edit_reason(tool)
    cases = [case for case in cases if first_edit(case)]
    if not cases:
        raise ValueError("No successful initial edit to use for exploration.")
    excluded = [first_edit(case) for case in cases] + list(prior_edits)
    baseline = cases[0]["po_trials"][0]["parent_config"]
    limit = resolve(policy, "initial", False, 0)["limit"]
    context = dict(task=suite.task, model=suite.model, dataset=suite.dataset, city=suite.city,
                   metric=suite.metric_name, maximize=suite.higher_is_better, baseline=baseline,
                   inner_scores=[c["po_trials"][0]["parent_validation"] for c in cases],
                   excluded_edits=excluded, max_changes=limit, turns=suite.budget.stage_turns)
    context["branch"] = branch
    context["first_edit_results"] = first_results(cases, suite.higher_is_better)
    for attempt in range(1, 5):
        messages = [
            {"role": "system", "content": "Call try_parameters once. Choose a promising alternative "
             "first move for all seeds. first_edit_results gives signed inner validation gains by seed in case order; positive means better. Prefer a different parameter or reverse a losing direction. "
             "Do not repeat an effective configuration. Only propose tunable overrides."},
            {"role": "user", "content": json.dumps(context)},
        ]
        call = provider.complete(messages, [tool], 1, None)
        if call.exchange:
            append_llm_call(log, dict(kind="initial_exploration", branch=branch,
                                      attempt=attempt, **call.exchange))
        try:
            if call.name != "try_parameters" or not isinstance(call.arguments, dict):
                raise ValueError("Use try_parameters with overrides.")
            values = schema.model_validate(call.arguments.get("overrides")).model_dump(exclude_unset=True)
            validate_parameters(entry, values)
            edit = {k: v for k, v in values.items() if baseline.get(k) != v}
            if not edit or edit in excluded or (limit and len(edit) > limit):
                raise ValueError("Choose a distinct nonempty edit within max_changes.")
            if legal and not legal({**baseline, **edit}):
                raise ValueError("Choose an edit compatible with the model constraints.")
        except ValueError as error:
            context["retry"] = dict(attempt=attempt, previous=call.arguments, reason=str(error)[:400])
            continue
        return dict(overrides=edit, reason=pop_edit_reason(call.name, dict(call.arguments)))
    raise ValueError(f"No valid distinct LLM first move for {branch} after four attempts.")


def alternative_start(provider, suite, policy, cases, log, branch, prior_edits, legal):
    """Keep exploring if the model keeps repeating an already observed opening."""
    try:
        return dict(propose_start(provider, suite, policy, cases, log, branch,
                                  prior_edits=prior_edits, legal=legal), source="llm")
    except (ValueError, RuntimeError, TimeoutError) as error:
        failure = type(error).__name__
    from harness.training_actions import extend
    entry = extend(load_catalog()["models"][suite.model], suite)
    base = next((c["po_trials"][0]["parent_config"] for c in cases if first_edit(c)), None)
    if not base:
        return None
    excluded = [first_edit(c) for c in cases if first_edit(c)] + list(prior_edits)
    used = {key for edit in excluded for key in edit}
    for key in sorted(entry["parameters"], key=lambda k: k in used):
        spec = entry["parameters"][key]
        if not spec.get("tunable", True) or spec.get("derived_from") or key not in base:
            continue
        value = base[key]
        values = spec.get("choices", [])
        if not values and type(value) in (int, float):
            values = [value * 2, value // 2 if type(value) is int else value / 2,
                      value + (1 if type(value) is int else .01)]
        for v in values:
            edit = {key:v}
            if v == value or edit in excluded or not legal({**base, **edit}):
                continue
            try:
                validate_parameters(entry, edit)
            except ValueError:
                continue
            return dict(overrides=edit, source="fallback", failure=failure,
                        reason="Try an untested first edit on the same seeds.")
    return None
