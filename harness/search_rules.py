"""Resolve PO rules against the inner-validation prefix only."""
import operator
from math import ceil, floor, inf, nextafter

from .backend import read_model_config
from .schemas import RuleAction, Stage
from .search_space import attach_constraints, covers, feasible_domain, in_range, joint_requirements


OPS = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge,
       "<": operator.lt, "<=": operator.le, "contains": operator.contains,
       "not_contains": lambda a, b: b not in a, "contains_all": lambda a, b: set(b) <= set(a),
       "intersects": lambda a, b: bool(set(a).intersection(b))}


def matches(rule, facts):
    mode, conditions = next(iter(rule.condition.items()))
    def test(condition):
        actual = facts.get(condition.field)
        return actual is not None and OPS[condition.operator](actual, condition.value)
    return (all if mode == "all" else any)(test(c) for c in conditions)


def closest(config, trained, sign):
    """The earlier configuration a trial edits: fewest differing parameters, then the better score.

    With a fixed baseline parent every trial repeats the edits that already worked. Compared with the baseline
    a harmful new edit looks like a large joint improvement, so rules about the last move would never see it.
    """
    return min(trained, key=lambda t: (sum(config.get(k) != v for k, v in t[1].items()), -sign * t[2]))


def snapshot(state, memory):
    space = getattr(state, "po_space", {})
    categories = {key: group for group, keys in getattr(state, "parameter_groups", {}).items()
                  for key in keys}
    configs, touched, successful = {}, set(), set()
    last, previous, category, streak = {}, None, None, 0
    sign = 1 if memory.higher_is_better else -1
    baseline = gain = None
    trained = []
    moves, scores = [], {}
    for record in state.records:
        if record.status != "success":
            continue
        config = read_model_config(state.root, record) or {}
        configs[record.exp_id] = {k: config[k] for k in space if k in config}
        score = record.validation.get(memory.metric)
        scores[record.exp_id] = score
        if record.stage == Stage.BASELINE:
            baseline = score
        row = (record.artifacts.get("sessions"), configs[record.exp_id], score)
        earlier = [t for t in trained if t[0] == row[0]]
        best_before = max((sign * t[2] for t in trained), default=None)
        if score is not None:
            trained.append(row)
        if record.stage != Stage.OPTIMIZE_PO:
            continue
        previous = record.exp_id
        gain = None
        if score is None or not earlier:
            last, category, streak = {}, None, 0
            moves.append(({}, None, None, None))
            continue
        _, parent, parent_score = closest(configs[record.exp_id], earlier, sign)
        gain = sign * (score - parent_score)
        last = {k: (parent[k], config[k]) for k in parent if k in config and parent[k] != config[k]}
        touched.update(last)
        actual = scores.get(record.parent_exp_id)
        moves.append((last, gain, sign * score - best_before,
                      sign * (score - actual) if actual is not None else None))
        groups = {categories.get(k) for k in last}
        current = next(iter(groups)) if len(groups) == 1 else None
        streak = (streak + 1 if category == current else 1) if current else 0
        category = current
        if len(last) == 1 and gain > 0:
            successful.update(last)
    boundary = None
    if len(last) == 1:
        key, (_, value) = next(iter(last.items()))
        choices = space[key].get("choices")
        if choices and isinstance(value, (int, float)):
            boundary = value in (min(choices), max(choices))
    facts = dict(turn=memory.turn, remaining_budget=memory.turns_remaining,
                 gain_from_parent=gain, gain_from_best=memory.gain_from_best,
                 stagnation_count=memory.consecutive_non_improvements, last_category=category,
                 last_parameter_at_boundary=boundary, same_category_streak=streak,
                 last_change_count=len(last), untried_count=len(set(space) - touched),
                 best_gain_over_baseline=sign * (memory.best_validation - baseline)
                 if baseline is not None and memory.best_validation is not None else None,
                 capacity_level=memory.capacity_level, capacity_width=memory.capacity_width,
                 best_epoch=memory.best_epoch, best_optimizer_step=memory.best_optimizer_step,
                 training_progress=memory.training_progress,
                 training_steps=memory.training_steps,
                 training_steps_budgeted=memory.training_steps_budgeted)
    data = dict(facts=facts, configs=configs, previous=previous, last=last, space=space,
                categories=categories, touched=sorted(touched), successful=sorted(successful))
    attach_constraints(data, state.task.model, getattr(state, "po_profile", {"parameters": {}}))
    enrich(data, moves, memory.best_exp_id)
    return data


def enrich(data, moves, best_id, complete=True):
    """Only preceding measured PO moves. A compound observation never credits an individual."""
    facts, groups = data["facts"], data["categories"]
    names = set(data["space"])
    last = data["last"]
    single = next(iter(last)) if len(last) == 1 else None
    categories = lambda keys: sorted({groups[k] for k in keys if groups.get(k)})
    untried = names.difference(data["touched"])
    facts.update(last_parameters=sorted(last), last_categories=categories(last),
                 last_parameter=single, last_direction=None,
                 last_edit_type="joint" if len(last)>1 else "single" if single else "none",
                 untried_parameters=sorted(untried),
                 untried_categories=sorted(set(categories(names)) - set(categories(data["touched"]))))
    failed, pending, joint, best, losses = set(), set(), set(), set(), {}
    repeat = directional = loss = 0
    prior_key = prior_dir = direction = None
    for edits, local, improvement, actual in moves:
        key = next(iter(edits)) if len(edits) == 1 else None
        direction = None
        if key:
            a, b = edits[key]
            if type(a) in (int, float) and type(b) in (int, float):
                direction = "increase" if b > a else "decrease"
            pending.discard(key)
            if local is not None:
                if local < 0:
                    failed.add(key)
                losses[key] = losses.get(key, 0) + 1 if local < 0 else 0
        if len(edits) > 1:
            joint = set(edits)
            if improvement is not None and improvement > 0:
                pending = set(edits)
        if improvement is not None and improvement > 0:
            best = set(edits)
        same = key is not None and key == prior_key
        repeat = repeat + 1 if same else int(bool(key))
        directional = (directional + 1 if same and direction == prior_dir else 1) if direction else 0
        loss = (loss + 1 if same else 1) if key and local is not None and local < 0 else 0
        prior_key, prior_dir = key, direction
    if complete:
        data["loss_counts"] = losses
        facts.update(last_direction=direction, same_parameter_streak=repeat, same_direction_streak=directional,
                     same_parameter_loss_streak=loss, last_joint_parameters=sorted(joint),
                     failed_parameters=sorted(failed), best_update_parameters=sorted(best),
                     best_update_change_count=len(best), best_update_categories=categories(best),
                     untested_joint_members=sorted(pending),
                     gain_from_executed_parent=moves[-1][3] if moves else None)
    parent = data["configs"].get(best_id)
    if parent:
        for name, action in (("available_parameters", RuleAction()), ("increase_available", RuleAction(direction="increase")),
                             ("decrease_available", RuleAction(direction="decrease")),
                             ("adjacent_available", RuleAction(step_size="adjacent"))):
            facts[name] = sorted(domain(action, data, parent, 1))
        facts["available_categories"] = categories(facts["available_parameters"])


def domain(action, data, parent, cap):
    groups, last, space = data["categories"], data["last"], data["space"]
    seen_groups = {groups.get(k) for k in data["touched"]}
    names = set(parent)
    facts = data["facts"]
    selected = {
        "any": names, "untried_parameters": names.difference(data["touched"]),
        "available_parameters": names,
        "failed_parameters": set(facts.get("failed_parameters", ())),
        "exclude_last_category": {k for k in names if groups.get(k) not in facts.get("last_categories", ())},
        "last_joint_members": set(facts.get("last_joint_parameters", ())),
        "best_update_members": set(facts.get("best_update_parameters", ())),
        "untested_joint_members": set(facts.get("untested_joint_members", ())),
        "exclude_repeated_failures": {k for k in names if "loss_counts" in data and
                                      data["loss_counts"].get(k, 0) < (action.loss_threshold or 1)},
        "last_changed": set(last), "exclude_last_changed": names.difference(last),
        "successful_parameters": set(data["successful"]),
        "untried_categories": {k for k in names if groups.get(k) not in seen_groups},
    }[action.parameter_selection]
    allowed = {}
    selected = {k for k in selected & names if (not action.category or groups.get(k) == action.category)
                and k not in action.excluded_parameters and groups.get(k) not in action.excluded_categories}
    for key in sorted(selected):
        direction = action.direction
        if direction in ("continue", "reverse"):
            if key not in last or not all(isinstance(v, (int, float)) for v in last[key]):
                continue
            before, after = last[key]
            direction = "increase" if (after > before) == (direction == "continue") else "decrease"
        value = parent[key]
        spec = space[key]
        choices = spec.get("choices")
        numeric = spec["type"] in ("int", "float", "number")
        batch_step = (key in ("batch_size", "train_batch_size") and spec["type"] == "int"
                      and choices is None and action.step_size in ("adjacent", "medium", "large"))
        if batch_step:
            # Batch changes scale with the parent, independently of the absolute domain endpoints.
            ratios = {"adjacent": (0.75, 0.875, 1.125, 1.25), "medium": (0.5, 2), "large": (0.25, 4)}
            choices = sorted({round(value * ratio) for ratio in ratios[action.step_size]})
            choices = [v for v in choices if v != value and in_range(spec, v)]
        elif action.step_size in ("medium", "large") and key not in ("lr", "learning_rate", "learning-rate"):
            if not numeric:
                continue
            sign = 1 if direction == "increase" else -1
            if choices is not None:
                ranked = sorted({v for v in choices if sign * (v - value) > 0}, reverse=sign < 0)
                # Reserve the nearest option for adjacent, and the furthest for large.
                cut = (len(ranked) + 1) // 2
                choices = ranked[1:cut] if action.step_size == "medium" else ranked[cut:]
            else:
                end = spec.get("le", spec.get("lt")) if sign > 0 else spec.get("ge", spec.get("gt"))
                if end is None or sign * (end - value) <= 0:
                    continue
                # Keep the shared boundary in the large band only, in either direction.
                boundary = value + (end - value) * 2 / 3
                if action.step_size == "medium":
                    lo, hi = sorted((value + (end - value) / 3, nextafter(boundary, value)))
                else:
                    if ("lt" if sign > 0 else "gt") in spec:
                        end = nextafter(end, value)
                    lo, hi = sorted((boundary, end))
                if spec["type"] == "int":
                    lo, hi = ceil(lo), floor(hi)
                if lo <= hi:
                    allowed[key] = dict(direction=direction, ge=lo, le=hi)
                continue
        elif action.step_size in ("medium", "large"):
            if key not in ("lr", "learning_rate", "learning-rate") or not numeric or value <= 0:
                continue
            low, high = (2, 4) if action.step_size == "medium" else (5, 10)
            lo, hi = ((value * low, value * high) if direction == "increase"
                      else (value / high, value / low))
            if choices is None:
                lo = max(lo, spec.get("ge", lo))
                hi = min(hi, spec.get("le", hi))
                if lo > hi:
                    continue
                allowed[key] = dict(direction=direction, ge=lo, le=hi)
                continue
            choices = [v for v in choices if lo <= v <= hi]
        if action.step_size == "adjacent" and not batch_step:
            if not choices or not numeric:
                continue
            choices = sorted(v for v in choices if v < value)[-1:] + sorted(v for v in choices if v > value)[:1]
        if direction != "llm_decide" and not numeric:
            continue
        if choices is not None:
            options = [v for v in choices if permitted(value, v, direction)]
            if cap == 1 or len(selected) == 1:
                options = [v for v in options if {**parent, key: v} not in data["configs"].values()]
            if not options:
                continue
            allowed[key] = dict(choices=options)
        elif direction == "increase" and value >= spec.get("le", float("inf")):
            continue
        elif direction == "decrease" and value <= spec.get("ge", -float("inf")):
            continue
        else:
            allowed[key] = dict(direction=direction)
    if action.parameter_selection == "available_parameters" and cap != 1:
        # Independently legal probes at the selected parent, even for a joint action.
        allowed = feasible_domain(data, parent, allowed, 1, {})
    return feasible_domain(data, parent, allowed, cap, joint_requirements(action, groups))


def permitted(before, after, direction):
    if direction == "increase":
        return after > before
    if direction == "decrease":
        return after < before
    return after != before


def valid_edit(allowed, changes, requirements=None):
    if not covers(requirements or {}, [c["parameter"] for c in changes]):
        return False
    for edit in changes:
        spec = allowed.get(edit["parameter"])
        if not spec:
            return False
        if "choices" in spec:
            if edit["after"] not in spec["choices"]:
                return False
        elif (not permitted(edit["before"], edit["after"], spec["direction"])
              or ("ge" in spec and not spec["ge"] <= edit["after"] <= spec["le"])):
            return False
    return True


def apply_rules(policy, decision, data, fixed_id, best_id, trace=None):
    if data.get("assigned"):
        return decision
    skipped = []
    for rule in sorted(policy.rules, key=lambda r: -r.priority):
        if not matches(rule, data["facts"]):
            continue
        for index, action in enumerate((rule.action, *rule.fallback)):
            parent_id = {"fixed_baseline": fixed_id, "best_config": best_id,
                         "previous_config": data["previous"]}[action.parent]
            limits = [v for v in (decision["limit"], action.max_changes) if v is not None]
            limit = min(limits, default=None)
            allowed = domain(action, data, data["configs"].get(parent_id, {}), limit)
            if trace is not None:
                trace.append(dict(rule=rule.id, branch=index, parent=parent_id,
                                  status="selected" if allowed else "empty_domain" if parent_id else "missing_parent"))
            if not allowed:
                continue
            result = dict(decision, rule_id=rule.id, skipped_rules=skipped, allowed=allowed,
                          parent_mode="fixed_baseline" if action.parent == "fixed_baseline" else "best_overall",
                          rule_parent_id=parent_id, limit=limit, action="llm_decide", source="rules")
            if action.step_size != "llm_decide":
                result["step_size"] = action.step_size
            if index:
                result["fallback_index"] = index
            if req := joint_requirements(action, data["categories"]):
                result["requirements"] = req
            return result
        skipped.append(rule.id)
    return dict(decision, skipped_rules=skipped) if skipped else decision
