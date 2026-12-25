"""Choose two distinct first moves once, then replay each across the reference seeds."""
import json

from harness.conditional_policy import resolve
from harness.llm_provider import append_llm_call, pop_edit_reason, require_edit_reason
from harness.profile import load_catalog, parameter_schema
from harness.selection import validate_parameters


def first_edit(case):
    """The first effective edit, or None when that decision was rejected or its training failed."""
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


def propose_starts(provider, suite, policy, cases, log):
    entry = load_catalog()["models"][suite.model]
    schema = parameter_schema(entry)
    tool = dict(name="try_parameters", description="Propose the first hyperparameter edit.",
                parameters={"type": "object", "properties": {"overrides": schema.model_json_schema()},
                            "required": ["overrides"], "additionalProperties": False})
    require_edit_reason(tool)
    tried = first_results(cases, suite.higher_is_better)
    if not tried:
        raise ValueError("No reference search completed its first edit.")
    excluded = [row["edit"] for row in tried]
    trials = next(c["po_trials"] for c in cases if first_edit(c) is not None)
    baseline = trials[0]["parent_config"]
    limit = resolve(policy, "initial", False, 0)["limit"]
    context = dict(task=suite.task, model=suite.model, dataset=suite.dataset, city=suite.city,
                   metric=suite.metric_name, maximize=suite.higher_is_better, baseline=baseline,
                   baseline_inner_scores=[c["po_trials"][0]["parent_validation"] for c in cases if c["po_trials"]],
                   first_edit_results=tried,
                   excluded_edits=excluded, max_changes=limit, turns=suite.budget.stage_turns)
    starts = {}
    for branch in ("explore_a", "explore_b"):
        context["branch"] = branch
        for attempt in range(1, 5):
            messages = [
                {"role": "system", "content": "Call try_parameters once. Choose a promising alternative "
                 "first move for all seeds. first_edit_results lists the first edits already tried and their inner "
                 "validation gain per seed, where positive always means better. Prefer a different parameter, or "
                 "the opposite direction of an edit that lost. "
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
            except ValueError as error:
                context["retry"] = dict(attempt=attempt, previous=call.arguments, reason=str(error)[:400])
                continue
            starts[branch] = dict(overrides=edit, reason=pop_edit_reason(call.name, dict(call.arguments)))
            excluded.append(edit)
            context.pop("retry", None)
            break
        else:
            raise ValueError(f"No valid distinct LLM first move for {branch} after four attempts.")
    return starts
